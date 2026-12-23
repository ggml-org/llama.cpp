#!/usr/bin/env python3
"""stress test for the /v1/systemone (decision) endpoint of llama-server

start one server per config, send many request shapes (prompt length, number of questions and options,
images, audio, concurrent requests), report crashes, 5xx answers and compute buffer sizes
GGML_SCHED_DEBUG_REALLOC=1 is set by default, so any graph realloc aborts the server

usage:

    python3 scripts/server-test-decision.py -- -hf ggml-org-dev/tiny-clef-for-testing-GGUF:Q4_0
    python3 scripts/server-test-decision.py --configs 4096:1024:1024:2:on -- -m model.gguf --mmproj mmproj.gguf
"""

import argparse
import base64
import collections
import io
import json
import math
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import wave
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests

SENT = "I was charged twice for my order last week and nobody has replied, this is the third time I write to you. "

# n_ctx:n_batch:n_ubatch:n_parallel:flash_attn
DEFAULT_CONFIGS = "4096:512:512:1:auto,4096:1024:1024:2:on,8192:2048:2048:4:off"


def _print(text: str):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def make_png(w: int = 64, h: int = 64) -> str:
    # small RGB gradient, no PIL needed
    rows = b"".join(b"\x00" + bytes(v for x in range(w) for v in (x * 4 % 256, y * 4 % 256, (x + y) * 2 % 256)) for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def make_wav(seconds: float, rate: int = 16000) -> str:
    # 440 Hz sine tone, mono PCM16
    n = int(seconds * rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{n}h", *(int(0.3 * 32767 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(n))))
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()


def q_noul():
    return {"type": "noul", "instructions": "Is the customer angry?"}


def q_choice(k: int):
    return {"type": "choice", "instructions": "Which option fits best?", "criteria": {f"option {i}": None for i in range(k)}}


def q_score(k: int):
    return {"type": "score", "instructions": "How urgent is this?", "criteria": [f"level {i}" for i in range(k)]}


def question_sets():
    yield "1noul",      {"a": q_noul()}
    yield "1choice2",   {"a": q_choice(2)}
    yield "1choice8",   {"a": q_choice(8)}
    yield "1choice30",  {"a": q_choice(30)}
    yield "1choice100", {"a": q_choice(100)}
    yield "1score4",    {"a": q_score(4)}
    yield "1score11",   {"a": q_score(11)}
    yield "mix3",       {"a": q_choice(3), "b": q_score(4), "c": q_noul()}
    yield "10noul",     {f"q{i}": q_noul() for i in range(10)}
    yield "30mixed",    {f"q{i}": [q_noul(), q_choice(5), q_score(6)][i % 3] for i in range(30)}
    yield "100noul",    {f"q{i}": q_noul() for i in range(100)}
    yield "342noul",    {f"q{i}": q_noul() for i in range(342)}  # over LLAMA_MAX_DECISION_SPANS


def states(n_ubatch: int, n_ctx: int):
    # ~25 tokens per sentence
    yield "short",    SENT
    yield "mid",      SENT * 8
    yield "near_ub",  SENT * max(1, n_ubatch * 8 // 10 // 25)
    yield "over_ub",  SENT * max(1, n_ubatch * 15 // 10 // 25)
    yield "near_ctx", SENT * max(1, n_ctx * 8 // 10 // 25)
    yield "json",     {"order": 123, "notes": [SENT, SENT]}
    yield "null",     None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, args, cfg: dict, log_path: str):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.log_path = log_path
        cmd = [args.server_bin, "--host", "127.0.0.1", "--port", str(self.port), "--no-webui", "-lv", "4",
               "-c", str(cfg["n_ctx"]), "-b", str(cfg["n_batch"]), "-ub", str(cfg["n_ubatch"]),
               "-np", str(cfg["n_parallel"]), "-fa", cfg["fa"], *args.server_args]
        env = dict(os.environ)
        if not args.allow_realloc:
            env["GGML_SCHED_DEBUG_REALLOC"] = "1"
        self.log = open(log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def wait_ready(self, timeout: float) -> bool:
        t_end = time.time() + timeout
        while time.time() < t_end and self.alive():
            try:
                if requests.get(self.url + "/health", timeout=2).status_code == 200:
                    return True
            except requests.RequestException:
                pass
            time.sleep(0.5)
        return False

    def stop(self):
        if self.alive():
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()

    def log_text(self) -> str:
        with open(self.log_path, errors="ignore") as f:
            return f.read()


def parse_buffers(text: str) -> dict:
    # last reserve wins, e.g. "sched_reserve:      CUDA0 compute buffer size =   123.45 MiB"
    res = {}
    for m in re.finditer(r"sched_reserve: +(\S+) compute buffer size = +([\d.]+) MiB", text):
        res[m.group(1)] = float(m.group(2))
    return res


def run_config(args, cfg: dict, cfg_name: str, image: str, audio: dict) -> dict:
    log_path = os.path.join(args.log_dir, f"server_{cfg_name}.log")
    srv = Server(args, cfg, log_path)
    out: dict[str, Any] = {"cfg": cfg_name, "results": [], "died": None, "buffers": {}, "log": log_path}
    try:
        if not srv.wait_ready(args.start_timeout):
            out["died"] = "server did not start"
            return out

        def send(case: str, body: dict):
            if not srv.alive():
                return
            try:
                r = requests.post(srv.url + "/v1/systemone", json=body, timeout=args.timeout)
                msg = "" if r.status_code == 200 else r.text[:300]
                out["results"].append((case, r.status_code, msg))
            except requests.RequestException as e:
                out["results"].append((case, "DIED" if not srv.alive() else "EXC", str(e)[:300]))

        for sn, st in states(cfg["n_ubatch"], cfg["n_ctx"]):
            for qn, qs in question_sets():
                send(f"{sn}/{qn}", {"state": st, "questions": qs})
        if not args.no_image:
            send("image1", {"state": SENT, "questions": {"a": q_noul(), "b": q_choice(4)}, "images": [image]})
            send("image2", {"state": SENT, "questions": {"a": q_noul()}, "images": [image, image]})
            send("image_null_state", {"state": None, "questions": {"a": q_noul()}, "images": [image]})
        if not args.no_audio:
            send("audio_1s",  {"state": SENT, "questions": {"a": q_noul(), "b": q_choice(4)}, "audio": [audio["short"]]})
            send("audio_10s", {"state": SENT, "questions": {"a": q_noul()}, "audio": [audio["long"]]})
            send("audio_null_state", {"state": None, "questions": {"a": q_noul()}, "audio": [audio["short"]]})

        # mixed shapes, some with images or audio, all sent at the same time
        bodies = []
        for i in range(cfg["n_parallel"] * 4):
            body: dict[str, Any] = {
                "state": SENT * (1 + (i * 7) % 20),
                "questions": [{"a": q_noul()}, {"a": q_choice(2 + i)}, {f"q{j}": q_noul() for j in range(1 + i)}][i % 3],
            }
            if not args.no_image and i % 4 == 3:
                body["images"] = [image]
            if not args.no_audio and i % 4 == 1:
                body["audio"] = [audio["short"] if i % 8 == 1 else audio["long"]]
            bodies.append((f"concurrent{i}", body))
        with ThreadPoolExecutor(max_workers=cfg["n_parallel"] * 2) as ex:
            list(ex.map(lambda b: send(*b), bodies))

        if not srv.alive():
            out["died"] = f"exit code {srv.proc.poll()}"
    finally:
        srv.stop()
        text = srv.log_text()
        out["buffers"] = parse_buffers(text)
        if out["died"] or not srv.alive():
            m = re.search(r".*(unexpected graph reallocation|GGML_ASSERT|GGML_ABORT|terminate called|Segmentation).*", text)
            if m:
                out["died"] = (out["died"] or "died") + ": " + m.group(0).strip()[:300]
    return out


def main():
    parser = argparse.ArgumentParser(description="stress test of the llama-server decision endpoint",
                                     epilog="arguments after -- are passed to llama-server (model, mmproj, ...)")
    parser.add_argument("--server-bin", default="build/bin/llama-server", help="path to llama-server")
    parser.add_argument("--configs", default=DEFAULT_CONFIGS, help="comma separated n_ctx:n_batch:n_ubatch:n_parallel:flash_attn")
    parser.add_argument("--log-dir", default=None, help="where to keep the server logs (default: a temp dir)")
    parser.add_argument("--timeout", type=float, default=120, help="timeout of one request, in seconds")
    parser.add_argument("--start-timeout", type=float, default=300, help="timeout of the server start, in seconds")
    parser.add_argument("--no-image", action="store_true", help="skip the requests with images")
    parser.add_argument("--no-audio", action="store_true", help="skip the requests with audio")
    parser.add_argument("--allow-realloc", action="store_true", help="do not set GGML_SCHED_DEBUG_REALLOC=1")
    parser.add_argument("--json", default=None, help="write all results to this file")
    parser.add_argument("server_args", nargs=argparse.REMAINDER, help="-- <llama-server args>")
    args = parser.parse_args()
    args.server_args = [a for a in args.server_args if a != "--"]
    if not args.server_args:
        parser.error("missing model arguments after --")
    args.log_dir = args.log_dir or tempfile.mkdtemp(prefix="server-test-decision-")
    os.makedirs(args.log_dir, exist_ok=True)

    image = make_png()
    audio = {"short": make_wav(1.0), "long": make_wav(10.0)}
    all_out = []
    n_bad = 0
    for spec in args.configs.split(","):
        n_ctx, n_batch, n_ubatch, n_parallel, fa = spec.split(":")
        cfg = {"n_ctx": int(n_ctx), "n_batch": int(n_batch), "n_ubatch": int(n_ubatch), "n_parallel": int(n_parallel), "fa": fa}
        name = f"c{n_ctx}_ub{n_ubatch}_np{n_parallel}_fa{fa}"
        t0 = time.time()
        out = run_config(args, cfg, name, image, audio)
        all_out.append(out)

        counts = collections.Counter(str(s) for _, s, _ in out["results"])
        bad = [(c, s, m) for c, s, m in out["results"] if not (isinstance(s, int) and s < 500)]
        n_bad += len(bad) + (1 if out["died"] else 0)
        bufs = ", ".join(f"{k}={v:.1f} MiB" for k, v in out["buffers"].items()) or "?"
        _print(f"== {name}: {dict(counts)} in {time.time() - t0:.0f}s")
        _print(f"   compute buffers: {bufs}")
        if out["died"]:
            _print(f"   SERVER DIED: {out['died']}")
            _print(f"   log: {out['log']}")
        errs = collections.Counter(re.sub(r"\d+", "N", m)[:150] for _, s, m in bad)
        for msg, n in errs.most_common(5):
            _print(f"   {n}x {msg}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(all_out, f, indent=1)
    _print(f"logs: {args.log_dir}")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
