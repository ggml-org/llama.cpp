"""D4 analysis: KV cache type, context depth, batch size, memory growth.

Reads results/raw/d4-all.csv and results/raw/mem-d4-*.json, writes:
    results/d4-kv.md       KV type x depth
    results/d4-batch.md    batch size effect on prefill
    results/d4-mem.md      memory vs context and KV type
    results/fig-d4.png
"""

import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
RAW = os.path.join(RES, "raw")


def load_rows():
    return list(csv.DictReader(open(os.path.join(RAW, "d4-all.csv"), newline="", encoding="utf-8")))


def main():
    rows = load_rows()

    kv = {}
    for r in rows:
        tag = r["tag"]
        if not tag.startswith("d4-kv-"):
            continue
        _, _, kvtype, depth = tag.split("-")
        d = int(depth[1:])
        key = (kvtype, d)
        v = kv.setdefault(key, {})
        if int(r["n_prompt"]) > 0:
            v["pp"] = float(r["avg_ts"])
        else:
            v["tg"] = float(r["avg_ts"])

    with open(os.path.join(RES, "d4-kv.md"), "w", encoding="utf-8") as f:
        f.write("| KV 类型 | 深度 | pp512 t/s | tg128 t/s |\n| --- | ---: | ---: | ---: |\n")
        for kvtype in ("f16", "q8"):
            for d in (0, 2048, 8192):
                v = kv.get((kvtype, d), {})
                f.write(f"| {kvtype} | {d} | {v.get('pp', 0):.1f} | {v.get('tg', 0):.1f} |\n")

    batch = []
    for r in rows:
        tag = r["tag"]
        if not tag.startswith("d4-b"):
            continue
        if int(r["n_prompt"]) > 0:
            batch.append((tag, int(r["n_batch"]), int(r["n_ubatch"]), float(r["avg_ts"])))
    with open(os.path.join(RES, "d4-batch.md"), "w", encoding="utf-8") as f:
        f.write("| -b | -ub | pp512 t/s |\n| ---: | ---: | ---: |\n")
        for tag, b, ub, ts in sorted(batch, key=lambda x: (x[1], x[2])):
            f.write(f"| {b} | {ub} | {ts:.1f} |\n")

    mem = {}
    for path in glob.glob(os.path.join(RAW, "mem-d4-*.json")):
        j = json.load(open(path, encoding="utf-8"))
        mem[(j["type_k"], j["ctx"])] = j["peak_working_set_mib"]
    with open(os.path.join(RES, "d4-mem.md"), "w", encoding="utf-8") as f:
        f.write("| KV | 上下文 | 峰值内存 MiB |\n| --- | ---: | ---: |\n")
        for kvtype, label in (("f16", "f16"), ("q8_0", "q8_0")):
            for c in (512, 2048, 8192):
                if (kvtype, c) in mem:
                    f.write(f"| {label} | {c} | {mem[(kvtype, c)]} |\n")

    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2))
    depths = [0, 2048, 8192]
    for kvtype, label, color in (("f16", "KV f16", "tab:blue"), ("q8", "KV q8_0", "tab:green")):
        ys = [kv.get((kvtype, d), {}).get("tg", 0) for d in depths]
        ax[0].plot(depths, ys, "o-", color=color, label=label)
    ax[0].set_xlabel("context depth (tokens)")
    ax[0].set_ylabel("decode tokens/s (tg128)")
    ax[0].set_title("decode vs context depth (8 threads)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    for kvtype, label, color in (("f16", "KV f16", "tab:blue"), ("q8", "KV q8_0", "tab:green")):
        ys = [kv.get((kvtype, d), {}).get("pp", 0) for d in depths]
        ax[1].plot(depths, ys, "s-", color=color, label=label)
    ax[1].set_xlabel("context depth (tokens)")
    ax[1].set_ylabel("prefill tokens/s (pp512)")
    ax[1].set_title("prefill vs context depth")
    ax[1].set_yscale("log")
    ax[1].legend()
    ax[1].grid(alpha=0.3)

    for kvtype, label, color in (("f16", "KV f16", "tab:blue"), ("q8_0", "KV q8_0", "tab:green")):
        xs = [c for c in (512, 2048, 8192) if (kvtype, c) in mem]
        ys = [mem[(kvtype, c)] for c in xs]
        ax[2].plot(xs, ys, "s-", color=color, label=label)
    ax[2].set_xlabel("context size (tokens)")
    ax[2].set_ylabel("peak RSS (MiB)")
    ax[2].set_title("memory vs context size")
    ax[2].legend()
    ax[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig-d4.png"), dpi=140)
    print("[d4] tables/fig written")


if __name__ == "__main__":
    main()
