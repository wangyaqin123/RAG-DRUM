"""逐流域增益地图：RAG(v2ep400) vs DRUM，531 流域。
(a) 全期 CRPS 增益  (b) top1% 尾部 CRPS 增益（未校准口径）
底图：US 边界 + 671 流域边界（plot_data/shp，WGS84）
"""
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAG = Path("rag_results_b2_v2ep400_531")
DRUM = Path("rag_results_b2_drum_531")
OUT = Path("figs")
OUT.mkdir(exist_ok=True)

# ---- 1. 流域坐标 ----
topo = pd.read_csv("CAMELS/camels_attributes/camels_topo.txt", sep=";")
topo["gauge_id"] = topo["gauge_id"].astype(str).str.zfill(8)
xy = topo.set_index("gauge_id")[["gauge_lon", "gauge_lat"]]

# ---- 2. 逐流域增益 ----
def gain_overall(d, prefix):
    df = pd.read_csv(d / f"{prefix}_lead_crps.csv")
    df["Basin"] = df["Basin"].astype(str).str.zfill(8)
    return df.drop(columns=["Basin"]).mean(axis=1).rename("v").set_axis(df["Basin"])

def gain_top1(d, prefix):
    df = pd.read_csv(d / f"{prefix}_fig5_quantile_crps.csv")
    df["Basin"] = df["Basin"].astype(str).str.zfill(8)
    q = df[df["Percent"] == 1.0].pivot_table(index="Basin", values="crps", aggfunc="mean")["crps"]
    return q

ro, do = gain_overall(RAG, "RAG-DRUM-B2"), gain_overall(DRUM, "DRUM-B2")
rq, dq = gain_top1(RAG, "RAG-DRUM-B2"), gain_top1(DRUM, "DRUM-B2")
g_all = ((do - ro) / do * 100).dropna()
g_top = ((dq - rq) / dq * 100).dropna()
print(f"全期: n={len(g_all)} 均值={g_all.mean():+.2f}% 中位={g_all.median():+.2f}% "
      f"胜出={(g_all > 0).sum()}/{len(g_all)}")
print(f"top1%: n={len(g_top)} 均值={g_top.mean():+.2f}% 中位={g_top.median():+.2f}% "
      f"胜出={(g_top > 0).sum()}/{len(g_top)}")

# ---- 3. 底图 ----
us = gpd.read_file("plot_data/shp/US.shp")
bsn = gpd.read_file("plot_data/shp/basin_671_1984.shp")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
VMAX = 5.0
for ax, g, title in ((axes[0], g_all, "(a) All days"),
                     (axes[1], g_top, "(b) Top 1% exceedance")):
    us.plot(ax=ax, facecolor="#f2f2f2", edgecolor="#909090", lw=0.5, zorder=0)
    bsn.plot(ax=ax, facecolor="#dcdcdc", edgecolor="none", zorder=1)
    sub = xy.loc[xy.index.intersection(g.index)]
    v = g.loc[sub.index].clip(-VMAX, VMAX)
    sc = ax.scatter(sub["gauge_lon"], sub["gauge_lat"], c=v, cmap="RdBu_r",
                    vmin=-VMAX, vmax=VMAX, s=9, lw=0.2, edgecolors="#333333", zorder=2)
    ax.set_xlim(-126, -66)
    ax.set_ylim(24, 50)
    ax.set_title(f"{title}  (mean {g.mean():+.2f}%, {(g > 0).sum()}/{len(g)} improved)",
                 fontsize=10.5)
    ax.set_xlabel("Longitude", fontsize=9)
    ax.set_ylabel("Latitude", fontsize=9)
    ax.tick_params(labelsize=8)

cbar = fig.colorbar(sc, ax=axes, orientation="vertical", fraction=0.025,
                    pad=0.015, extend="both")
cbar.set_label("CRPS improvement over DRUM (%)", fontsize=10)
fig.suptitle("Per-basin CRPS gain of retrieval-guided RAG-DRUM (uncalibrated), 531 CAMELS basins",
             fontsize=11.5, y=0.99)
fig.savefig(OUT / "fig_basin_gain_map.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "fig_basin_gain_map.pdf", bbox_inches="tight")
print(f"保存 -> {OUT/'fig_basin_gain_map.png'} / .pdf")
