"""生成论文图2实验一对比：DRUM / LSTM-p / LSTM-d / RAG-B v4。

图2a：各 top 百分位下的 CRPS 箱线图（4 模型对比）
图2b：531 流域空间 ΔCRPS 地图 + 直方图
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import geopandas as gpd

LEVELS = ["10", "5", "2", "1", "0.5", "0.2", "0.1"]
MODELS = {
    "DRUM":   "DRUM_results_full531/crps_top/DRUM_DDIM_top{}.csv",
    "LSTM-p": "plot_data/CRPS/LSTM_p_top{}.csv",
    "LSTM-d": "plot_data/CRPS/LSTM_d_top{}.csv",
    "RAG-B":  "rag_results_experiment1_b/RAG-DRUM-B_top{}.csv",
}
COLORS = {"DRUM": "#1f77b4", "LSTM-p": "#2ca02c", "LSTM-d": "#d62728", "RAG-B": "#ff7f0e"}
PERCENT_LABELS = ["10%", "5%", "2%", "1%", "0.5%", "0.2%", "0.1%"]


def load_all():
    """返回 {model: {level: DataFrame[Basin,CRPS]}}"""
    data = {}
    for m, pat in MODELS.items():
        data[m] = {l: pd.read_csv(pat.format(l)) for l in LEVELS}
    return data


def fig2a(data, save_path="fig2a_crps_boxplot.png"):
    """图2a：各 top 百分位 CRPS 箱线图（4 模型）。"""
    fig, ax = plt.subplots(figsize=(14, 7))
    n = len(LEVELS)
    box_w = 0.18
    positions = np.arange(n)
    for i, (m, _) in enumerate(MODELS.items()):
        vals = [data[m][l]["CRPS"].values for l in LEVELS]
        bp = ax.boxplot(vals, positions=positions + (i - 1.5) * box_w,
                        widths=box_w * 0.8, patch_artist=True,
                        showfliers=False,
                        medianprops=dict(color="black", linewidth=1.2))
        for patch in bp["boxes"]:
            patch.set_facecolor(COLORS[m])
            patch.set_alpha(0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels(PERCENT_LABELS, fontsize=12)
    ax.set_xlabel("Top peak-flow percentile", fontsize=13)
    ax.set_ylabel("CRPS", fontsize=13)
    ax.set_title("CRPS across extreme peak-flow percentiles", fontsize=14)
    ax.set_yscale("log")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[m], alpha=0.7) for m in MODELS]
    ax.legend(handles, list(MODELS.keys()), loc="upper left", fontsize=11)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {save_path}")


def fig2b_map(data, save_path="fig2b_deltaCRPS_map.png"):
    """图2b：ΔCRPS 空间地图（RAG-B − DRUM）+ 直方图。"""
    us = gpd.read_file("plot_data/shp/US.shp")
    basins = gpd.read_file("plot_data/shp/basin_671_1984.shp")
    bl = pd.read_csv("plot_data/basin_list.txt", header=None)[0].astype(int).tolist()
    basins_531 = basins[basins["hru_id"].isin(bl)].copy()

    # 取 top1% 做空间图（与论文一致）
    drum = data["DRUM"]["1"].set_index("Basin")["CRPS"]
    rag = data["RAG-B"]["1"].set_index("Basin")["CRPS"]
    lstm = data["LSTM-p"]["1"].set_index("Basin")["CRPS"]

    basins_531["delta_rag"] = basins_531["hru_id"].map(
        lambda b: (rag.get(b, np.nan) - drum.get(b, np.nan)))
    basins_531["delta_lstm"] = basins_531["hru_id"].map(
        lambda b: (lstm.get(b, np.nan) - drum.get(b, np.nan)))

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for ax, col, title in [
        (axes[0], "delta_lstm", "ΔCRPS (LSTM-p − DRUM) at top 1%"),
        (axes[1], "delta_rag",  "ΔCRPS (RAG-B − DRUM) at top 1%"),
    ]:
        vmax = basins_531[["delta_lstm", "delta_rag"]].abs().max().max()
        basins_531.plot(column=col, ax=ax, cmap="coolwarm_r",
                        vmin=-vmax, vmax=vmax, legend=True,
                        legend_kwds={"label": "ΔCRPS"},
                        missing_kwds={"color": "lightgrey"})
        us.boundary.plot(ax=ax, color="black", linewidth=0.4)
        ax.set_title(title, fontsize=13)
        ax.set_axis_off()

    # 直方图
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.hist(basins_531["delta_rag"].dropna(), bins=40, color=COLORS["RAG-B"],
             alpha=0.6, label="RAG-B − DRUM")
    ax2.hist(basins_531["delta_lstm"].dropna(), bins=40, color=COLORS["LSTM-p"],
             alpha=0.4, label="LSTM-p − DRUM")
    ax2.axvline(0, color="black", linewidth=1)
    ax2.set_xlabel("ΔCRPS (top 1%)", fontsize=12)
    ax2.set_ylabel("# basins", fontsize=12)
    ax2.set_title("Per-basin ΔCRPS distribution", fontsize=13)
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig2b_deltaCRPS_hist.png", dpi=200, bbox_inches="tight")
    plt.close(fig2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {save_path}")
    print(f"Saved -> fig2b_deltaCRPS_hist.png")

    # 统计正值比例
    n = basins_531["delta_rag"].dropna()
    print(f"RAG-B<DRUM 流域占比: {(n < 0).mean()*100:.1f}%  "
          f"(median ΔCRPS={n.median():+.3f})")
    n2 = basins_531["delta_lstm"].dropna()
    print(f"LSTM-p<DRUM 流域占比: {(n2 < 0).mean()*100:.1f}%  "
          f"(median ΔCRPS={n2.median():+.3f})")


if __name__ == "__main__":
    data = load_all()
    fig2a(data)
    fig2b_map(data)
