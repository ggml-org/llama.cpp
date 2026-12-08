"""D5 analysis: build variants and llama-server concurrency.

Reads results/raw/d5-all.csv and results/raw/d5-server.json, writes:
    results/d5-builds.md
    results/d5-server.md
    results/fig-d5.png
"""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
RAW = os.path.join(RES, "raw")

VARIANTS = [
    ("d5-native-t8", "native + OpenMP"),
    ("d5-generic-t8", "generic + OpenMP"),
    ("d5-noomp-t8", "native, no OpenMP"),
]


def main():
    rows = list(csv.DictReader(open(os.path.join(RAW, "d5-all.csv"), newline="", encoding="utf-8")))
    table = []
    for tag, label in VARIANTS:
        pp = [float(r["avg_ts"]) for r in rows if r["tag"] == tag and int(r["n_prompt"]) > 0][0]
        tg = [float(r["avg_ts"]) for r in rows if r["tag"] == tag and int(r["n_prompt"]) == 0][0]
        table.append({"label": label, "pp": pp, "tg": tg})

    base = table[0]
    with open(os.path.join(RES, "d5-builds.md"), "w", encoding="utf-8") as f:
        f.write("| 构建 | pp512 t/s | 相对 | tg128 t/s | 相对 |\n| --- | ---: | ---: | ---: | ---: |\n")
        for r in table:
            f.write(f"| {r['label']} | {r['pp']:.1f} | {r['pp']/base['pp']*100:.0f}% | "
                    f"{r['tg']:.1f} | {r['tg']/base['tg']*100:.0f}% |\n")

    srv = json.load(open(os.path.join(RAW, "d5-server.json"), encoding="utf-8"))
    with open(os.path.join(RES, "d5-server.md"), "w", encoding="utf-8") as f:
        f.write("| 并发 | 聚合吞吐 t/s | 单请求延迟 s |\n| ---: | ---: | ---: |\n")
        for s in srv:
            f.write(f"| {s['concurrency']} | {s['aggregate_tps']} | {s['latency_s']} |\n")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = range(len(table))
    ax[0].bar([x - 0.2 for x in xs], [r["pp"] for r in table], width=0.4, label="pp512")
    ax[0].bar([x + 0.2 for x in xs], [r["tg"] for r in table], width=0.4, label="tg128")
    ax[0].set_xticks(list(xs))
    ax[0].set_xticklabels([r["label"] for r in table], fontsize=8)
    ax[0].set_ylabel("tokens/s")
    ax[0].set_title("build variants (8 threads, Q4_K_M)")
    ax[0].legend()
    ax[0].grid(axis="y", alpha=0.3)
    for i, r in enumerate(table):
        ax[0].text(i - 0.2, r["pp"], f"{r['pp']:.0f}", ha="center", va="bottom", fontsize=7)
        ax[0].text(i + 0.2, r["tg"], f"{r['tg']:.0f}", ha="center", va="bottom", fontsize=7)

    cs = [s["concurrency"] for s in srv]
    ax[1].plot(cs, [s["aggregate_tps"] for s in srv], "o-", color="tab:green", label="aggregate t/s")
    ax2 = ax[1].twinx()
    ax2.plot(cs, [s["latency_s"] for s in srv], "s--", color="tab:red", label="latency (right)")
    ax[1].set_xlabel("concurrent requests")
    ax[1].set_ylabel("aggregate tokens/s")
    ax2.set_ylabel("mean latency (s)")
    ax[1].set_title("llama-server throughput vs concurrency")
    ax[1].grid(alpha=0.3)
    lines1, labels1 = ax[1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax[1].legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig-d5.png"), dpi=140)
    print("[d5] tables/fig written")


if __name__ == "__main__":
    main()
