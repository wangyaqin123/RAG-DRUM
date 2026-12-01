"""RAG-DRUM-B2 vs DRUM-B2 全指标对比汇总（epoch 400）。

用法：python _compare_b2.py <result_dir>
默认目录 rag_results_b2_final_8basins。
"""
import pandas as pd, numpy as np, os, sys

DIR = sys.argv[1] if len(sys.argv) > 1 else "rag_results_b2_final_8basins"

def load(tag):
    return {
        "lead":      pd.read_csv(f"{DIR}/{tag}_lead_crps.csv"),
        "qcrps":     pd.read_csv(f"{DIR}/{tag}_fig5_quantile_crps.csv"),
        "lm":        pd.read_csv(f"{DIR}/{tag}_fig5_lead_metrics.csv"),
        "lt":        pd.read_csv(f"{DIR}/{tag}_fig5_mean_lead_time.csv"),
        "ecrps":     pd.read_csv(f"{DIR}/{tag}_fig5_event_crps.csv"),
        "sc":        pd.read_csv(f"{DIR}/{tag}_fig5_spread_coverage.csv"),
    }

S = load("RAG-DRUM-B2"); D = load("DRUM-B2")
NB = len(S["lead"])

def fmt(d, s, rel=True):
    if rel:
        return f"{d:.4f} ({(d-s)/s*100:+.2f}%)"
    return f"{d:.4f}"

print("=" * 78)
print("【1】分预见期逐流域 CRPS（全期均值）")
print("=" * 78)
ls = [f"crps_l{i}" for i in range(1, 8)]
means_S = S["lead"][ls].mean().mean()
means_D = D["lead"][ls].mean().mean()
print(f"RAG-B2  全预见期均值: {means_S:.4f}")
print(f"DRUM-B2 全预见期均值: {means_D:.4f}")
print(f"相对变化: {(means_S-means_D)/means_D*100:+.2f}%")
print()
print(f"{'Lead':>4}  {'RAG':>8}  {'DRUM':>8}  {'Δ%':>8}  {'RAG basin wins':>14}")
for l in ls:
    s, d = S["lead"][l].mean(), D["lead"][l].mean()
    wins = (S["lead"][l] < D["lead"][l]).sum()
    print(f"{l[-1]:>4}  {s:>8.4f}  {d:>8.4f}  {(s-d)/d*100:>+7.2f}%  {wins}/{NB}")
print()

# 分流域
print("  分流域 7 天平均 CRPS：")
for _, r in S["lead"].iterrows():
    d_r = D["lead"][D["lead"].Basin == r.Basin].iloc[0]
    sv = r[ls].mean(); dv = d_r[ls].mean()
    tag = "✓" if sv < dv else "✗"
    print(f"    {r.Basin}: RAG={sv:.4f}  DRUM={dv:.4f}  {(sv-dv)/dv*100:+.2f}% {tag}")

print("\n" + "=" * 78)
print("【2】分位（尾部）CRPS（跨流域 × 各分位 × 各预见期均值）")
print("=" * 78)
for p in [10, 5, 2, 1, 0.5, 0.2, 0.1]:
    s = S["qcrps"][S["qcrps"].Percent == p]["crps"].mean()
    d = D["qcrps"][D["qcrps"].Percent == p]["crps"].mean()
    print(f"  top {p:>5}%  RAG={s:>8.3f}  DRUM={d:>8.3f}  Δ={(s-d)/d*100:>+6.2f}%")
print()
print("  关键分位（top 0.1%）× 各预见期：")
for lead in range(1, 8):
    s = S["qcrps"][(S["qcrps"].Percent == 0.1) & (S["qcrps"].Lead == lead)]["crps"].mean()
    d = D["qcrps"][(D["qcrps"].Percent == 0.1) & (D["qcrps"].Lead == lead)]["crps"].mean()
    n = S["qcrps"][(S["qcrps"].Percent == 0.1) & (S["qcrps"].Lead == lead)]["n"].mean()
    print(f"    Lead {lead}: RAG={s:>8.2f}  DRUM={d:>8.2f}  Δ={(s-d)/d*100:>+6.2f}%  (n≈{n:.0f})")

print("\n" + "=" * 78)
print("【3】洪水事件指标（仅统计 n_obs>0 的流域，跨流域均值）")
print("=" * 78)
# 合并 lead_metrics 按 ReturnPeriod 聚合（跨流域+跨 lead 取 mean 再对流域取 mean）
# 先算每个流域每个 T 的 per-lead mean，再对流域 mean
def basin_period_mean(df, col):
    # 只保留 n_obs > 0 的
    df = df[df.n_obs > 0]
    if df.empty: return np.nan
    # 每个流域 × T 先跨 lead 取 mean
    g = df.groupby(["Basin", "ReturnPeriod"])[col].mean().reset_index()
    # 再跨流域取 mean（注意每流域 T 只统计一次）
    return g[col].mean()

for rp in [2, 5, 10, 20, 50]:
    sm = S["lm"][S["lm"].ReturnPeriod == rp]
    dm = D["lm"][D["lm"].ReturnPeriod == rp]
    valid_S = sm.groupby("Basin").n_obs.max() > 0
    valid_D = dm.groupby("Basin").n_obs.max() > 0
    n_basins = min(valid_S.sum(), valid_D.sum())
    n_obs_S = sm.n_obs.sum(); n_obs_D = dm.n_obs.sum()
    if n_basins == 0:
        continue
    for col, label in [("f1", "F1"), ("recall", "Recall"), ("precision", "Precision"),
                       ("peak_rel_err_mae", "|峰值相对误差|"),
                       ("peak_timing_mae", "|峰时偏差|(天)")]:
        sv = basin_period_mean(sm, col)
        dv = basin_period_mean(dm, col)
        if np.isnan(sv) or np.isnan(dv):
            continue
        delta = (sv - dv) / dv * 100 if dv != 0 else 0
        print(f"  T={rp:>2}  n_basin={n_basins}  n_obs≈{n_obs_S:.0f}  {label:>16}: RAG={sv:>7.4f}  DRUM={dv:>7.4f}  Δ={delta:>+6.2f}%")

print("\n  平均提前预见天数（仅统计 n_events>0 流域）：")
for rp in [2, 5, 10, 20, 50]:
    sl = S["lt"][(S["lt"].ReturnPeriod == rp) & (S["lt"].n_events > 0)]
    dl = D["lt"][(D["lt"].ReturnPeriod == rp) & (D["lt"].n_events > 0)]
    if sl.empty or dl.empty: continue
    sv = sl.mean_lead_time.mean(); dv = dl.mean_lead_time.mean()
    print(f"  T={rp:>2}  n_basin={len(sl)}  RAG={sv:>6.2f}天  DRUM={dv:>6.2f}天  Δ={sv-dv:>+6.2f}天")

print("\n" + "=" * 78)
print("【4】事件窗口条件 CRPS（跨流域 × 重现期 × 预见期均值，仅统计 n_days>0）")
print("=" * 78)
for rp in [2, 5, 10, 20, 50]:
    se = S["ecrps"][(S["ecrps"].ReturnPeriod == rp) & (S["ecrps"].n_days > 0)]
    de = D["ecrps"][(D["ecrps"].ReturnPeriod == rp) & (D["ecrps"].n_days > 0)]
    if se.empty or de.empty: continue
    sv = se.crps.mean(); dv = de.crps.mean()
    n = se.n_days.sum()
    print(f"  T={rp:>2}  n_days_total={n:>5}  RAG={sv:>8.3f}  DRUM={dv:>8.3f}  Δ={(sv-dv)/dv*100:>+6.2f}%")

print("\n" + "=" * 78)
print("【5】spread / 90% 覆盖率（全样本 all slice × 各预见期跨流域均值）")
print("=" * 78)
print("  全样本（all）：")
for lead in range(1, 8):
    ss = S["sc"][(S["sc"].Slice == "all") & (S["sc"].Lead == lead)]
    ds = D["sc"][(D["sc"].Slice == "all") & (D["sc"].Lead == lead)]
    sv_s, sv_c = ss.spread_mean.mean(), ss.coverage90.mean()
    dv_s, dv_c = ds.spread_mean.mean(), ds.coverage90.mean()
    print(f"    Lead {lead}: RAG spread={sv_s:>6.3f} cov={sv_c:.3f}  |  DRUM spread={dv_s:>6.3f} cov={dv_c:.3f}  Δcov={sv_c-dv_c:+.3f}")
print("  事件区间（汇总各 slice）：")
for sl in ["event_T2", "event_T5", "event_T10", "event_T20", "event_T50"]:
    ss, ds = S["sc"][S["sc"].Slice == sl], D["sc"][D["sc"].Slice == sl]
    sv_s, sv_c = ss.spread_mean.mean(), ss.coverage90.mean()
    dv_s, dv_c = ds.spread_mean.mean(), ds.coverage90.mean()
    print(f"    {sl:>10}: RAG spread={sv_s:>7.2f} cov={sv_c:.3f}  |  DRUM spread={dv_s:>7.2f} cov={dv_c:.3f}  Δcov={sv_c-dv_c:+.3f}")

print("\n" + "=" * 78)
print("【6】逐流域 CRPS 胜出/落败统计")
print("=" * 78)
ls = [f"crps_l{i}" for i in range(1, 8)]
win = 0; lose = 0; tie = 0
for _, r in S["lead"].iterrows():
    d_r = D["lead"][D["lead"].Basin == r.Basin].iloc[0]
    sv = r[ls].mean(); dv = d_r[ls].mean()
    if sv < dv: win += 1
    elif sv > dv: lose += 1
    else: tie += 1
print(f"  RAG-B2 胜出 {win}/{NB} 流域，落败 {lose}/{NB}，持平 {tie}")
