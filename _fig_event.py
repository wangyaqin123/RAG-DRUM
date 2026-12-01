"""典型极端事件集合预报对比：RAG vs DRUM（流域 02178400）。
两面板：lead-1 / lead-7；观测黑线 + 中位数线 + 90% 集合带。
obs_series[k] 的日期 = 测试期首日(1995-10-01) + time_step(365) + k 天。
"""
from datetime import date, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASIN, W = "02178400", 12                     # 窗口：峰值 ±12 天
RAG = Path("rag_results_b2_v2ep400_531/preds") / BASIN
DRUM = Path("rag_results_b2_drum_531/preds") / BASIN
OUT = Path("figs")
TEST_START, TS = date(1995, 10, 1), 365

pr = np.load(RAG / "preds.npy")                # [N,7,S]
pdd = np.load(DRUM / "preds.npy")
obs = np.load(DRUM / "obs_series.npy")
pk = int(np.argmax(obs))
d0 = TEST_START + timedelta(days=TS + (pk - W))
days = [TEST_START + timedelta(days=TS + k) for k in range(pk - W, pk + W + 1)]
ks = list(range(pk - W, pk + W + 1))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
for ax, j, tag in ((axes[0], 0, "1-day lead"), (axes[1], 6, "7-day lead")):
    idx = [k - j for k in ks]                          # preds 行索引 i = k - j
    rag_e = np.stack([pr[i, j] for i in idx])          # [W,S]
    drm_e = np.stack([pdd[i, j] for i in idx])
    y = obs[pk - W:pk + W + 1]
    ax.plot(days, y, color="black", lw=1.6, label="Observation", zorder=4)
    ax.fill_between(days, np.percentile(drm_e, 5, axis=1), np.percentile(drm_e, 95, axis=1),
                    color="#ff9f43", alpha=0.28, lw=0)
    ax.plot(days, np.median(drm_e, axis=1), color="#e07000", lw=1.5, label="DRUM median")
    ax.fill_between(days, np.percentile(rag_e, 5, axis=1), np.percentile(rag_e, 95, axis=1),
                    color="#3b7dd8", alpha=0.30, lw=0)
    ax.plot(days, np.median(rag_e, axis=1), color="#1f5fd0", lw=1.6, label="RAG-DRUM median")
    # 峰值日误差标注
    e_r = abs(np.median(rag_e[W]) - y[W]) / y[W] * 100
    e_d = abs(np.median(drm_e[W]) - y[W]) / y[W] * 100
    ax.set_title(f"{tag} — peak error: RAG {e_r:.0f}% vs DRUM {e_d:.0f}%", fontsize=10.5)
    ax.set_ylabel("Streamflow (mm/day)", fontsize=10)
    ax.tick_params(labelsize=8.5)
    ax.grid(alpha=0.25, lw=0.5)

axes[0].legend(loc="upper left", fontsize=8.5, frameon=False)
fig.suptitle(f"Basin {BASIN}: ensemble flood forecast at an extreme event "
             f"(median + 90% interval, 100 members)", fontsize=11.5, y=1.0)
fig.autofmt_xdate(rotation=20)
fig.tight_layout()
fig.savefig(OUT / "fig_event_ensemble.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "fig_event_ensemble.pdf", bbox_inches="tight")
print(f"峰值日={d0} 峰值={obs[pk]:.1f} mm/day")
print(f"保存 -> {OUT/'fig_event_ensemble.png'} / .pdf")
