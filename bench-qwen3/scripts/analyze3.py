"""D3 analysis: thread scaling and P/E core affinity.

Reads results/raw/d3-*.csv, writes:
    results/d3-table.md / d3-table.csv   thread scaling
    results/d3-affinity.md               affinity comparison
    results/fig-d3.png                   scaling curve + affinity bars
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

AFFINITY = [
    ("d3-p8", "P core x8 (0x5555)"),
    ("d3-p8-strict", "P core x8 strict"),
    ("d3-p16", "P core x16 (0xFFFF)"),
    ("d3-e12", "E core x12"),
    ("d3-e8", "E core x8"),
]


def read_csv(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    out = {"size": int(rows[0]["model_size"]), "pp": None, "tg": None,
           "pp_sd": None, "tg_sd": None, "threads": int(rows[0]["n_threads"])}
    for r in rows:
        if int(r["n_prompt"]) > 0:
            out["pp"] = float(r["avg_ts"])
            out["pp_sd"] = float(r["stddev_ts"])
        else:
            out["tg"] = float(r["avg_ts"])
            out["tg_sd"] = float(r["stddev_ts"])
    return out


def main():
    sweep = {}
    rows_all = list(csv.DictReader(open(os.path.join(RAW, "d3-all.csv"), newline="", encoding="utf-8")))
    for t in sorted({int(r["tag"].replace("d3-t", "")) for r in rows_all if r["tag"].startswith("d3-t")}):
        rows = [r for r in rows_all if r["tag"] == f"d3-t{t}"]
        sweep[t] = {"size": int(rows[0]["model_size"]), "threads": t}
        for r in rows:
            key = "pp" if int(r["n_prompt"]) > 0 else "tg"
            sweep[t][key] = float(r["avg_ts"])
            sweep[t][key + "_sd"] = float(r["stddev_ts"])

    bw = json.load(open(os.path.join(RES, "bandwidth.json"), encoding="utf-8"))
    peak = bw["best_triad_gbs"]

    ts = sorted(sweep)
    rows = []
    base = sweep[ts[0]]["tg"]
    for t in ts:
        r = sweep[t]
        rows.append({
            "threads": t,
            "tg": round(r["tg"], 1),
            "tg_sd": round(r["tg_sd"], 2),
            "tg_speedup": round(r["tg"] / base, 2),
            "tg_gbs": round(r["tg"] * r["size"] / 1e9, 2),
            "tg_peak_pct": round(r["tg"] * r["size"] / 1e9 / peak * 100, 1),
            "pp": round(r["pp"], 1),
            "pp_speedup": round(r["pp"] / sweep[ts[0]]["pp"], 2),
        })

    with open(os.path.join(RES, "d3-table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(RES, "d3-table.md"), "w", encoding="utf-8") as f:
        f.write("| 线程 | tg128 t/s | 相对 1 线程 | tg GB/s | 占峰值 | pp512 t/s | 相对 1 线程 |\n")
        f.write("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for r in rows:
            f.write(f"| {r['threads']} | {r['tg']} | {r['tg_speedup']}x | {r['tg_gbs']} | "
                    f"{r['tg_peak_pct']}% | {r['pp']} | {r['pp_speedup']}x |\n")

    aff = []
    for tag, label in AFFINITY:
        aff_rows = [r for r in rows_all if r["tag"] == tag]
        if not aff_rows:
            continue
        tg = [float(r["avg_ts"]) for r in aff_rows if int(r["n_prompt"]) == 0][0]
        pp = [float(r["avg_ts"]) for r in aff_rows if int(r["n_prompt"]) > 0][0]
        aff.append((label, tg, pp, tg * int(aff_rows[0]["model_size"]) / 1e9))
    with open(os.path.join(RES, "d3-affinity.md"), "w", encoding="utf-8") as f:
        f.write("| 配置 | tg128 t/s | pp512 t/s | tg GB/s |\n| --- | ---: | ---: | ---: |\n")
        for label, tg, pp, gbs in aff:
            f.write(f"| {label} | {tg:.1f} | {pp:.1f} | {gbs:.2f} |\n")

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    axp = ax[0].twinx()
    l1, = ax[0].plot(ts, [r["tg"] for r in rows], "o-", color="tab:blue", label="tg128 decode (left)")
    l2, = axp.plot(ts, [r["pp"] for r in rows], "s--", color="tab:orange", label="pp512 prefill (right)")
    for t in (8, 28):
        ax[0].axvline(t, color="gray", ls=":", lw=1)
        ax[0].annotate(f"{t}T", (t, min(r["tg"] for r in rows) + 1), fontsize=8, color="gray")
    ax[0].set_xlabel("threads")
    ax[0].set_ylabel("decode tokens/s")
    axp.set_ylabel("prefill tokens/s")
    ax[0].set_title("thread scaling (Q4_K_M)")
    ax[0].legend(handles=[l1, l2], loc="center right", fontsize=8)
    ax[0].grid(alpha=0.3)

    labels = [a[0] for a in aff]
    vals = [a[1] for a in aff]
    colors = ["tab:green" if "P core" in x else "tab:purple" for x in labels]
    ax[1].barh(range(len(vals)), vals, color=colors)
    ax[1].set_yticks(range(len(vals)))
    ax[1].set_yticklabels(labels, fontsize=8)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("decode tokens/s")
    ax[1].set_title("P/E core affinity (fixed thread count)")
    for i, v in enumerate(vals):
        ax[1].text(v, i, f" {v:.1f}", va="center", fontsize=8)
    ax[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig-d3.png"), dpi=140)
    print("[d3] table/fig written")


if __name__ == "__main__":
    main()
