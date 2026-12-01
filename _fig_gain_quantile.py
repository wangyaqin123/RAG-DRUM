"""论文招牌图：增益-分位曲线。
RAG 相对 DRUM 的 CRPS 改善(%) 随流量分位（越靠右越极端）单调加深。
数据：531 流域逐流域配对；两条线 = 未校准(k=1.0) / 方差校准(k=1.4)。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RAG = Path("rag_results_b2_v2ep400_531")
CAL = Path("rag_results_b2_v2ep400_531_calib14")
DRUM = Path("rag_results_b2_drum_531")
OUT = Path("figs")
OUT.mkdir(exist_ok=True)

PERCENTS = [10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1]


def q_pivot(d, prefix):
    df = pd.read_csv(d / f"{prefix}_fig5_quantile_crps.csv")
    df["Basin"] = df["Basin"].astype(str).str.zfill(8)
    return df.pivot_table(index="Basin", columns="Percent", values="crps", aggfunc="mean")


def overall(d, prefix):
    df = pd.read_csv(d / f"{prefix}_lead_crps.csv")
    df["Basin"] = df["Basin"].astype(str).str.zfill(8)
    return pd.Series(df.drop(columns=["Basin"]).mean(axis=1).values,
                     index=df["Basin"].values)


def stats(rag, drum):
    """逐流域配对：返回 gain%(均值/中位/IQR/win/p)。"""
    idx = rag.dropna().index.intersection(drum.dropna().index)
    a, b = rag[idx], drum[idx]
    gain = (b - a) / b * 100.0
    try:
        _, p = wilcoxon(a.values, b.values)
    except Exception:
        p = float("nan")
    return dict(mean=float(gain.mean()), med=float(gain.median()),
                q25=float(gain.quantile(0.25)), q75=float(gain.quantile(0.75)),
                win=int((gain > 0).sum()), n=len(idx), p=float(p))


rq, cq, dq = q_pivot(RAG, "RAG-DRUM-B2"), q_pivot(CAL, "RAG-DRUM-B2"), q_pivot(DRUM, "DRUM-B2")
ro, co_, do_ = overall(RAG, "RAG-DRUM-B2"), overall(CAL, "RAG-DRUM-B2"), overall(DRUM, "DRUM-B2")

xs = [100.0] + PERCENTS            # 100 = 全部样本（All days）
raw = [stats(ro, do_)] + [stats(rq[p], dq[p]) for p in PERCENTS]
cal = [stats(co_, do_)] + [stats(cq[p], dq[p]) for p in PERCENTS]

print(f"{'分位':>6} | {'raw gain%':>9} {'p':>9} {'win':>8} | {'cal gain%':>9} {'p':>9} {'win':>8}")
for x, r, c in zip(xs, raw, cal):
    print(f"{x:>6} | {r['mean']:>9.2f} {r['p']:>9.1e} {r['win']:>4}/{r['n']:<4} | "
          f"{c['mean']:>9.2f} {c['p']:>9.1e} {c['win']:>4}/{c['n']:<4}")

fig, ax = plt.subplots(figsize=(7.2, 4.6))
for data, label, color, marker in ((raw, "RAG (uncalibrated)", "#1f77b4", "o"),
                                    (cal, "RAG + spread calibration", "#d62728", "s")):
    m = [d["mean"] for d in data]
    lo = [d["q25"] for d in data]
    hi = [d["q75"] for d in data]
    ax.plot(xs, m, marker=marker, ms=5.5, lw=1.8, color=color, label=label, zorder=3)
    ax.fill_between(xs, lo, hi, color=color, alpha=0.13, lw=0, zorder=2)
    for x, d in zip(xs, data):     # 显著性标记
        star = "***" if d["p"] < 1e-3 else ("**" if d["p"] < 1e-2 else
              ("*" if d["p"] < 5e-2 else ""))
        if star:
            ax.annotate(star, (x, d["mean"]), textcoords="offset points",
                        xytext=(0, -18 if data is raw else 14),
                        ha="center", fontsize=9, color=color)

ax.axhline(0, color="gray", lw=0.8, ls="--")
ax.set_xscale("log")
ax.set_xlim(200, 0.07)             # 左=All(100%)，右=最极端(0.1%)
ax.set_xticks(xs)
ax.set_xticklabels(["All"] + [f"{p:g}%" for p in PERCENTS])
ax.set_xlabel("Flow exceedance percentile (more extreme →)", fontsize=11)
ax.set_ylabel("CRPS improvement over DRUM (%)", fontsize=11)
ax.set_title("Paired across 531 CAMELS basins "
             "(band: 25th–75th pct; *** p<0.001, Wilcoxon)", fontsize=10)
ax.legend(loc="upper left", fontsize=9, frameon=False)
ax.grid(alpha=0.25, which="both", lw=0.5)
fig.tight_layout()
fig.savefig(OUT / "fig_gain_vs_quantile.png", dpi=300)
fig.savefig(OUT / "fig_gain_vs_quantile.pdf")
print(f"\n保存 -> {OUT/'fig_gain_vs_quantile.png'} / .pdf")
