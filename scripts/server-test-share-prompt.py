#!/usr/bin/env python3
"""Replay chat sessions on a dedicated llama-server with one slot per client.

    LLAMA_KV_CACHE_DEBUG=1 llama-server -m MODEL -np 4 -c 65536 --kv-unified --no-context-shift --cache-ram 0 -lv 5 >server.log 2>&1
    python scripts/server-test-share-prompt.py chats.jsonl --slots 4 --log server.log --check

Each JSONL row contains a messages array. A JSON file with a sessions array also works.
Use distinct conversations with the same system prompt and several user turns.
Output is one JSON row per case. TTFT starts at submission and ends at the first assistant delta.
Run both builds with the same arguments. Omit --log for timing without debug logging.
"""

import argparse
import json
import re
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import requests


CASES = ("concurrent", "staggered", "fork", "session-id", "unrelated", "long")


def load_sessions(path, slots, turns):
    with path.open() as f:
        rows = json.load(f)["sessions"] if path.suffix == ".json" else (json.loads(line) for line in f if line.strip())
        sessions = []
        for row in rows:
            messages = row["messages"]
            ends = [i + 1 for i, msg in enumerate(messages) if msg["role"] == "user"]
            if len(ends) >= turns and messages[0]["role"] == "system":
                sessions.append([messages[:end] for end in ends[:turns]])
                if len(sessions) == slots:
                    return sessions
    raise ValueError(f"need {slots} conversations starting with a system message and at least {turns} user turns")


def prompts(sessions, case, turn):
    for i, session in enumerate(sessions):
        messages = session[turn]
        if case == "fork":
            messages = sessions[0][1][:-1] + [session[1][-1]]
        elif case == "session-id":
            system = messages[0]["content"] + f"\nSession ID: {i}"
            messages = [{"role": "system", "content": system}] + messages[1:]
        elif case == "unrelated":
            messages = messages[1:]
        yield messages


def complete(args, slot, messages, cache, ready=None, limit=None):
    body = {
        "id_slot": slot, "messages": messages, "cache_prompt": cache, "stream": True,
        "temperature": 0, "max_tokens": limit or args.predict, "ignore_eos": True,
        "reasoning_format": "none",
    }
    start = perf_counter()
    first = None
    text = []
    timings = None
    with requests.post(args.url + "/v1/chat/completions", json=body, stream=True, timeout=120) as response:
        if not response.ok:
            raise RuntimeError(response.text)
        for line in response.iter_lines(chunk_size=None):
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                break
            data = json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(data["error"])
            if "timings" in data:
                timings = data["timings"]
            for choice in data["choices"]:
                delta = choice["delta"]
                content = delta.get("content")
                if first is None and (delta.get("role") == "assistant" or content):
                    first = perf_counter() - start
                    if ready:
                        ready.set()
                if content:
                    text.append(content)
    if first is None or timings is None:
        raise RuntimeError("missing output or timings")
    return first, timings, "".join(text)


def run(args, sessions, case, pool):
    warmup = [{"role": "user", "content": "Hello"}]
    for slot in range(args.slots):
        complete(args, slot, warmup, False, limit=1)

    offset = args.log.stat().st_size if args.log else 0
    results = []
    start = perf_counter()
    for turn in range(args.turns if case == "long" else 1):
        ready = threading.Event() if case == "staggered" else None
        batch = list(prompts(sessions, case, turn))
        jobs = []
        for slot, messages in enumerate(batch):
            if slot == 1 and ready and not ready.wait(120):
                jobs[0].result()
                raise TimeoutError("donor did not start generating")
            jobs.append(pool.submit(complete, args, slot, messages, True, ready if slot == 0 else None))
        results.extend((i, batch[i], *job.result()) for i, job in enumerate(jobs))

    report = {
        "case": case, "slots": args.slots, "requests": len(results),
        "wall_s": round(perf_counter() - start, 3),
        "median_ttft_ms": round(statistics.median(r[2] for r in results) * 1000, 1),
        "ttft_ms": [round(r[2] * 1000, 1) for r in results],
        "cache_n": [r[3]["cache_n"] for r in results],
        "prompt_n": sum(r[3]["prompt_n"] for r in results),
        "predicted_n": sum(r[3]["predicted_n"] for r in results),
    }
    if args.log:
        with args.log.open("rb") as f:
            f.seek(offset)
            log = f.read()
        cells = re.findall(rb"find_slot: stream\[0\].*?used =\s*(\d+)", log)
        report["peak_kv_cells"] = max(map(int, cells), default=None)
        report["copies"] = log.count(b"__TEST_TAG_SHARE_PROMPT__")
    if args.check:
        report["mismatches"] = [
            i for i, (slot, messages, _, _, output) in enumerate(results)
            if complete(args, slot, messages, False)[2] != output
        ]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--turns", type=int, default=4, help="user turns to replay in the long case")
    parser.add_argument("--predict", type=int, default=16)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--log", type=Path, help="local server log for KV cell counts and copies")
    parser.add_argument("--check", action="store_true", help="compare generated text with serial uncached requests")
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    if args.slots < 2 or args.turns < 1 or args.predict < 1:
        parser.error("need at least two slots, one turn and one generated token")
    turns = max(args.turns if "long" in args.cases else 1, 2 if "fork" in args.cases else 1)
    sessions = load_sessions(args.dataset, args.slots, turns)
    props = requests.get(args.url + "/props", timeout=10)
    props.raise_for_status()
    if props.json()["total_slots"] < args.slots:
        parser.error("server has fewer slots than requested")
    complete(args, 0, sessions[0][0], False)
    failed = False
    with ThreadPoolExecutor(args.slots) as pool:
        for case in args.cases:
            report = run(args, sessions, case, pool)
            sys.stdout.write(json.dumps(report) + "\n")
            sys.stdout.flush()
            failed |= bool(report.get("mismatches"))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
