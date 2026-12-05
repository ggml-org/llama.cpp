"""Merge D2 measurements into one table and two plots.

Inputs (produced by the other scripts):
    results/raw/d2-*.csv      llama-bench CSV
    results/raw/mem-*.json    peak RSS with --load-mode none
    results/raw/ppl-*.json    perplexity
    results/bandwidth.json    STREAM peak

Outputs:
    results/d2-table.csv
    results/d2-table.md
    results/fig-d2.png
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

ORDER = ["Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]


def load_bench():
    out = {}
    for path in glob.glob(os.path.join(RAW, "d2-*.csv")):
        quant = os.path.splitext(os.path.basename(path))[0].replace("d2-", "")
        for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
            size = int(r["model_size"])
            ts = float(r["avg_ts"])
            sd = float(r["stddev_ts"])
            if int(r["n_prompt"]) > 0:
                out.setdefault(quant, {})["pp"] = ts
                out[quant]["pp_sd"] = sd
            else:
                out.setdefault(quant, {})["tg"] = ts
                out[quant]["tg_sd"] = sd
                out[quant]["size"] = size
    return out


def load_json(pattern):
    out = {}
    for path in glob.glob(os.path.join(RAW, pattern)):
        name = os.path.basename(path).replace("mem-", "").replace("ppl-", "").replace(".json", "")
        out[name] = json.load(open(path, encoding="utf-8"))
    return out


def main():
    bench = load_bench()
    mem = load_json("mem-*.json")
    ppl = load_json("ppl-*.json")
    bw = json.load(open(os.path.join(RES, "bandwidth.json"), encoding="utf-8"))
    peak = bw["best_triad_gbs"]

    rows = []
    for q in ORDER:
        b = bench[q]
        key = f"Qwen3-0.6B-{q}"
        m = mem.get(key, {})
        p = ppl.get(key, {})
        mib = b["size"] / 2**20
        gbs = b["tg"] * b["size"] / 1e9
        rows.append({
            "quant": q,
            "model_mib": round(mib, 1),
            "pp512": round(b["pp"], 1),
            "tg128": round(b["tg"], 1),
            "tg_sd": round(b["tg_sd"], 2),
            "tg_gbs": round(gbs, 2),
            "peak_pct": round(gbs / peak * 100, 1),
            "mem_mib": m.get("peak_working_set_mib"),
            "ppl": round(p["ppl"], 4) if p else None,
        })

    with open(os.path.join(RES, "d2-table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(RES, "d2-table.md"), "w", encoding="utf-8") as f:
        f.write("| 量化 | 模型 MiB | pp512 t/s | tg128 t/s | tg GB/s | 峰值带宽占比 | 峰值内存 MiB | PPL |\n")
        f.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for r in rows:
            f.write(f"| {r['quant']} | {r['model_mib']} | {r['pp512']} | {r['tg128']} | "
                    f"{r['tg_gbs']} | {r['peak_pct']}% | {r['mem_mib']} | {r['ppl']} |\n")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = [r["model_mib"] for r in rows]
    axp = ax[0].twinx()
    l1, = ax[0].plot(xs, [r["tg128"] for r in rows], "o-", color="tab:blue", label="tg128 decode (left)")
    l2, = axp.plot(xs, [r["pp512"] for r in rows], "s--", color="tab:orange", label="pp512 prefill (right)")
    ax[0].set_xlabel("model size (MiB)")
    ax[0].set_ylabel("decode tokens/s")
    axp.set_ylabel("prefill tokens/s")
    ax[0].set_title("throughput vs model size (28 threads)")
    ax[0].legend(handles=[l1, l2], loc="upper right", fontsize=8)
    ax[0].grid(alpha=0.3)
    for i, r in enumerate(rows):
        ax[0].annotate(r["quant"], (xs[i], r["tg128"]), textcoords="offset points", xytext=(0, -14), fontsize=8)

    ax[1].plot(xs, [r["ppl"] for r in rows], "o-", color="tab:red")
    ax[1].set_xlabel("model size (MiB)")
    ax[1].set_ylabel("perplexity (fixed corpus)")
    ax[1].set_title("quality vs model size")
    ax[1].grid(alpha=0.3)
    for i, r in enumerate(rows):
        ax[1].annotate(r["quant"], (xs[i], r["ppl"]), textcoords="offset points", xytext=(0, 6), fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig-d2.png"), dpi=140)
    print("[analyze] ->", os.path.join(RES, "d2-table.md"))


if __name__ == "__main__":
    main()
