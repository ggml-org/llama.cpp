"""Measure llama-server throughput under concurrency.

Sends N parallel /completion requests (greedy, fixed prompt) for several
concurrency levels and records latency and aggregate tokens/s.
"""

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPT = (
    "Explain in detail how a CPU cache hierarchy works, including L1, L2, L3, "
    "and how the memory subsystem handles a cache miss."
)


def one_request(base, n_predict, timeout):
    body = json.dumps({
        "prompt": PROMPT,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "stream": False,
    }).encode()
    req = urllib.request.Request(base + "/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    dt = time.perf_counter() - t0
    timings = data.get("timings", {})
    return {
        "seconds": dt,
        "predicted": data.get("tokens_predicted", 0),
        "tps": timings.get("predicted_per_second", 0.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = f"http://{args.host}:{args.port}"
    levels = [int(x) for x in args.concurrency.split(",")]
    results = []

    for c in levels:
        wall_times, tps_list, lat_list = [], [], []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=c) as ex:
                outs = list(ex.map(lambda _: one_request(base, args.n, 300), range(c)))
            wall = time.perf_counter() - t0
            wall_times.append(wall)
            tps_list.append(sum(o["predicted"] for o in outs) / wall)
            lat_list.append(statistics.mean(o["seconds"] for o in outs))
        results.append({
            "concurrency": c,
            "aggregate_tps": round(statistics.mean(tps_list), 2),
            "latency_s": round(statistics.mean(lat_list), 4),
            "wall_s": round(statistics.mean(wall_times), 4),
            "n_predict": args.n,
        })
        print(f"[server] c={c:2d}  aggregate={results[-1]['aggregate_tps']:.2f} t/s  "
              f"latency={results[-1]['latency_s']:.2f}s")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("[server] ->", args.out)


if __name__ == "__main__":
    main()
