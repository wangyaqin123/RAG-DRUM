"""tau 扫描结果对比：DRUM 基线 vs tau=1.0/0.3/0.1（42 极端流域）。"""
import sys
import numpy as np
import pandas as pd

DIRS = {
    "tau1.0": ("rag_results_b2_extreme42", "RAG-DRUM-B2"),
    "tau0.3": ("rag_results_b2_extreme42_tau03", "RAG-DRUM-B2"),
    "tau0.1": ("rag_results_b2_extreme42_tau01", "RAG-DRUM-B2"),
    "G10": ("rag_results_b2_extreme42_sg10", "RAG-DRUM-B2"),
    "G100": ("rag_results_b2_extreme42_sg100", "RAG-DRUM-B2"),
    "ablate_off": ("rag_results_b2_ablation_noret", "DRUM-B2"),
}
BASE = "rag_results_b2_extreme42"


def rag(tag, suffix):
    d, pre = DIRS[tag]
    return pd.read_csv(f"{d}/{pre}_{suffix}.csv")


def drum(suffix):
    return pd.read_csv(f"{BASE}/DRUM-B2_{suffix}.csv")


ls = [f"crps_l{i}" for i in range(1, 8)]

print("=" * 84)
print("[1] 全期 CRPS（42 流域均值，逐预见期）")
print("=" * 84)
dd = drum("lead_crps")[ls].mean(axis=1)
rr = {t: rag(t, "lead_crps")[ls].mean(axis=1) for t in DIRS}
print(f"{'Lead':>5}{'DRUM':>10}" + "".join(f"{t:>10}" for t in DIRS))
for i in range(7):
    print(f"{i+1:>5}{dd.iloc[i]:>10.4f}" + "".join(f"{rr[t].iloc[i]:>10.4f}" for t in DIRS))
print(f"{'mean':>5}{dd.mean():>10.4f}" + "".join(f"{rr[t].mean():>10.4f}" for t in DIRS))
print("\n相对 DRUM 变化：")
for t in DIRS:
    r = rr[t]
    print(f"  {t:>6}: 均值 {(r.mean()-dd.mean())/dd.mean()*100:+.2f}%   胜流域 {int((r<dd).sum())}/42")

print()
print("=" * 84)
print("[2] 分位尾部 CRPS（42 流域均值，跨 lead 平均）")
print("=" * 84)
ddf = drum("fig5_quantile_crps")
print(f"{'分位':>8}" + "".join(f"{t:>10}" for t in ["DRUM", *DIRS]))
for p in [10, 5, 2, 1, 0.5, 0.2, 0.1]:
    dv = ddf[np.isclose(ddf.Percent.astype(float), p)].groupby("Basin").crps.mean().mean()
    line = f"{str(p)+'%':>8}{dv:>10.4f}"
    for t in DIRS:
        df = rag(t, "fig5_quantile_crps")
        v = df[np.isclose(df.Percent.astype(float), p)].groupby("Basin").crps.mean().mean()
        line += f"{v:>10.4f}"
    print(line)

print()
print("=" * 84)
print("[3] 洪水事件指标（pooled 汇总，跨流域跨 lead 合并）")
print("=" * 84)
print(f"{'T':>4}{'n_obs':>8}{'配置':>10}{'Recall':>9}{'Prec':>9}{'F1':>9}{'|峰值误差|':>12}{'提前天数':>10}")
for T in [2, 5, 10, 20, 50]:
    tmps = {"DRUM": drum("fig5_lead_metrics")}
    for t in DIRS:
        tmps[t] = rag(t, "fig5_lead_metrics")
    lts = {"DRUM": drum("fig5_mean_lead_time")}
    for t in DIRS:
        lts[t] = rag(t, "fig5_mean_lead_time")
    for name, df in tmps.items():
        g = df[df.ReturnPeriod == T]
        tp, nob, npr = g.tp.sum(), g.n_obs.sum(), g.n_pred.sum()
        rec = tp / max(nob, 1)
        pre = tp / max(npr, 1)
        f1 = 2 * rec * pre / max(rec + pre, 1e-9)
        pk = np.average(g.peak_rel_err_mae, weights=g.n_obs.clip(lower=1))
        lt = lts[name]
        ltv = np.average(lt[lt.ReturnPeriod == T].mean_lead_time,
                         weights=lt[lt.ReturnPeriod == T].n_events.clip(lower=1))
        print(f"{T if name=='DRUM' else '':>4}{int(nob) if name=='DRUM' else '':>8}{name:>10}"
              f"{rec:>9.3f}{pre:>9.3f}{f1:>9.3f}{pk:>12.3f}{ltv:>10.2f}")
    print("-" * 84)

print()
print("=" * 84)
print("[4] 事件窗口条件 CRPS（按 n_days 加权，跨 lead 与流域合并）")
print("=" * 84)
print(f"{'T':>4}{'n_days':>9}" + "".join(f"{t:>10}" for t in ["DRUM", *DIRS]))
for T in [2, 5, 10, 20, 50]:
    dv = drum("fig5_event_crps")
    g = dv[dv.ReturnPeriod == T]
    nd = g.n_days.sum()
    line = f"{T:>4}{int(nd):>9}{np.average(g.crps, weights=g.n_days.clip(lower=1)):>10.2f}"
    for t in DIRS:
        df = rag(t, "fig5_event_crps")
        gg = df[df.ReturnPeriod == T]
        line += f"{np.average(gg.crps, weights=gg.n_days.clip(lower=1)):>10.2f}"
    print(line)

print()
print("=" * 84)
print("[5] 集合 spread / 90% 覆盖率")
print("=" * 84)
print(f"{'Slice':>10}{'配置':>10}{'spread':>10}{'coverage90':>12}")
for sl in ["all", "event_T2", "event_T5", "event_T10", "event_T20", "event_T50"]:
    for name, df in [("DRUM", drum("fig5_spread_coverage"))] + [(t, rag(t, "fig5_spread_coverage")) for t in DIRS]:
        g = df[df.Slice == sl]
        print(f"{sl if name=='DRUM' else '':>10}{name:>10}{g.spread_mean.mean():>10.2f}{g.coverage90.mean():>12.3f}")
    print("-" * 84)
