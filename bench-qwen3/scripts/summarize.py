"""Summarize llama-bench CSV outputs into one table.

Reads results/raw/*.csv (llama-bench -o csv), keeps the measurement columns,
computes model bytes and achieved bandwidth, writes:
    results/summary.csv
    results/summary.md
"""

import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
OUT_CSV = os.path.join(ROOT, "results", "summary.csv")
OUT_MD = os.path.join(ROOT, "results", "summary.md")

FIELDS = ["tag", "model", "threads", "n_prompt", "n_gen", "type_k", "type_v",
          "n_batch", "n_ubatch", "avg_ts", "stddev_ts", "model_mib",
          "gb_per_s", "test_time_s"]


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(RAW, "*.csv"))):
        tag = os.path.splitext(os.path.basename(path))[0]
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                size_b = int(r["model_size"])
                ts = float(r["avg_ts"])
                rows.append({
                    "tag": tag,
                    "model": r["model_type"],
                    "threads": int(r["n_threads"]),
                    "n_prompt": int(r["n_prompt"]),
                    "n_gen": int(r["n_gen"]),
                    "type_k": r["type_k"],
                    "type_v": r["type_v"],
                    "n_batch": int(r["n_batch"]),
                    "n_ubatch": int(r["n_ubatch"]),
                    "avg_ts": round(ts, 2),
                    "stddev_ts": round(float(r["stddev_ts"]), 2),
                    "model_mib": round(size_b / 2**20, 1),
                    "gb_per_s": round(ts * size_b / 1e9, 2),
                    "test_time_s": round(float(r["test_time"]), 2),
                })
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("| tag | model | threads | test | t/s | model MiB | GB/s |\n")
        f.write("| --- | --- | ---: | --- | ---: | ---: | ---: |\n")
        for r in rows:
            test = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
            f.write(f"| {r['tag']} | {r['model']} | {r['threads']} | {test} | "
                    f"{r['avg_ts']:.2f} +/- {r['stddev_ts']:.2f} | {r['model_mib']} | {r['gb_per_s']} |\n")

    print(f"[summary] {len(rows)} rows -> {OUT_CSV}")
    print(f"[summary] markdown -> {OUT_MD}")


if __name__ == "__main__":
    main()
