"""B2 检索内容诊断：验证"极端事件上检索参考锚定预测"假设。

背景：8 流域评估显示 RAG-B2 在 T>=5 事件窗口条件 CRPS 越极端退化越重
（+8~11%），且事件区间 spread 更小、coverage 低 7pp（过度自信）。怀疑根因：
极端事件时 softmax 加权混合出的历史洪峰参考形态量级远低于当前事件真值，
把集合"锚定"在历史量级上。

本脚本对指定流域复现评估时的 soft 检索（q_dis_proj 前向 + 全库 softmax，
与 retrieval_b2.soft_retrieve 完全同口径，不做扩散采样，CPU 即可），
对每个 T>=min_rp 洪水事件对比：
  - 检索参考形态峰值（反标准化, mm/day） vs 观测事件峰值 → ref/obs 比值
  - softmax 权重集中度（top1 / top3 占比）
  - query-key 余弦相似度
并统计普通日（非 T2 事件窗口目标日）的 ref/obs 比值作对照。

用法（工作目录 = repo 根目录）：
  python -m codes.diagnose_retrieval_b2 --config config/rag_config_b2_drum.yaml \
      --ckpt epsmodel/rag_b2_soft/eps_rag_b2_epoch_400.pt \
      --basin_ids 02064000,02112360,03237500,10336660,14138800,14182500,14400000,11473900
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from pathlib import Path

from codes.rag_config import load_config
from codes.extreme_events import load_basin_daily
from codes.epsilon_conditional_rag_b2 import EpsModel_RAG_B2
from codes.precompute_library_b2 import load_library_b2
from codes.evaluate_experiment2 import prepare_test_basins_b2
from codes.evaluate_fig5 import compute_lp3_thresholds, extract_flood_events_windows, event_day_mask
from codes.retrieval_b import l2_normalize


@torch.no_grad()
def basin_query_and_refs(model, library, rec, cfg, device, tau):
    """复现评估时 soft 检索：返回每个发布日的参考形态 [N,7]（标准化空间）、
    softmax 权重矩阵 [N,n] 与 query-key 余弦相似度 [N,n]。"""
    q_all = []
    for X, Xf, Y in rec["loader"]:
        X = X.to(device)
        Xf = Xf.to(device)
        B = X.shape[0]
        xs = rec["static"].to(device).unsqueeze(0).expand(B, -1)
        q_ctx = model.forecast_ctx(X[:, -31:, :], xs, Xf)
        q_dis = model.q_dis_proj(q_ctx)
        q_all.append(q_dis.cpu())
    q_dis = torch.cat(q_all, dim=0)                                  # [N,4]

    basin = rec["basin"]
    n_lib = len(library.meta.get(basin, []))
    if basin not in library.dis or n_lib == 0:
        N = q_dis.shape[0]
        return (torch.zeros(N, 7), torch.zeros(N, 0), torch.zeros(N, 0),
                n_lib, q_dis)

    dis = library.dis[basin].float()                                  # [n,7]
    dk = library.dis_key[basin].float()                              # [n,4]
    qn = l2_normalize(q_dis, dim=-1)
    key = l2_normalize(dk, dim=-1)
    sims = qn @ key.T                                                # [N,n]
    w = torch.softmax(sims / tau, dim=-1)                           # [N,n]
    refs = torch.einsum("bn,nt->bt", w, dis)                         # [N,7]
    return refs, w, sims, n_lib, q_dis


def main():
    ap = argparse.ArgumentParser(description="B2 极端事件检索内容诊断")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--library_path", type=str, default=None)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--basin_ids", type=str,
                    default="02064000,02112360,03237500,10336660,14138800,14182500,14400000,11473900")
    ap.add_argument("--min_rp", type=int, default=5, help="诊断的事件最低重现期")
    ap.add_argument("--result_csv", type=str,
                    default="rag_results_b2_final_8basins/retrieval_diagnosis.csv")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = load_config(args.config)
    cfg.data.out_dir = args.out_dir
    device = torch.device(args.device)
    time_step = int(cfg.data.time_step)
    forecast_step = int(cfg.data.forecast_step)
    tau = float(cfg.retrieval.tau)

    model = EpsModel_RAG_B2(input_size=cfg.model_b2.input_size,
                            static_attr_len=cfg.model_b2.static_attr_len,
                            hidden_size=cfg.model_b2.hidden_size,
                            emb_dim=cfg.model_b2.emb_dim,
                            future_step=cfg.model_b2.future_step,
                            forecast_step=cfg.model_b2.forecast_step,
                            forecast_emb_dim=cfg.model_b2.forecast_emb_dim,
                            n_heads=cfg.model_b2.n_heads).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    lib_path = args.library_path or os.path.join(args.out_dir, "retrieval_library_b2.pt")
    library = load_library_b2(lib_path)

    camels_path = Path(cfg.data.camels_path)
    dr = dict(cfg.data.date_ranges)
    test_start = pd.Timestamp(dr["test_start"][:10])
    test_end = pd.Timestamp(dr["test_end"][:10])
    train_start, train_end = dr["train_start"][:10], dr["train_end"][:10]

    records = prepare_test_basins_b2(cfg, time_step, forecast_step, int(cfg.train.batch_size))
    want = set(int(b) for b in args.basin_ids.split(",") if b.strip())
    records = [r for r in records if int(r["basin"]) in want]

    rows, ctrl_rows = [], []
    for rec in records:
        basin = rec["basin"]
        df = load_basin_daily(camels_path, basin)
        annual_max = df["runoff"].groupby(df.index.year).max().values
        thresholds = compute_lp3_thresholds(annual_max)
        if thresholds is None:
            print(f"[skip] {basin}: LP3 失败")
            continue
        obs_series = df.loc[test_start:test_end, "runoff"].values[time_step:]

        # 与 precompute_library_b2 相同口径的训练期标准化参数（反标准化用）
        runoff_train = df.loc[train_start:train_end, "runoff"].values
        r_mean, r_std = float(np.mean(runoff_train)), float(np.std(runoff_train)) + 1e-8

        refs, w, sims, n_lib, _ = basin_query_and_refs(model, library, rec, cfg, device, tau)
        N = refs.shape[0]
        ref_peak = refs.max(dim=1).values.numpy() * r_std + r_mean   # [N] mm/day
        if n_lib > 0 and w.shape[1] > 0:
            top1_w, top1_sim = w.max(dim=1).values.numpy(), sims.max(dim=1).values.numpy()
            wsorted = np.sort(w.numpy(), axis=1)[:, ::-1]
            top3_w = wsorted[:, :3].sum(axis=1)
        else:
            top1_w = top3_w = top1_sim = np.full(N, np.nan)

        mask_T2 = event_day_mask(obs_series, thresholds[2])
        # 普通日对照：lead=1 目标日（=发布日索引 i）不在 T2 事件窗口
        normal_idx = np.array([i for i in range(N)
                               if i < len(mask_T2) and not mask_T2[i]], dtype=int)
        if len(normal_idx) and n_lib > 0:
            o = obs_series[normal_idx]
            r_ = ref_peak[normal_idx]
            ok = o > 0
            if ok.any():
                ctrl_rows.append({"Basin": basin, "n_days": int(ok.sum()),
                                  "normal_ref_obs_ratio_median": float(np.median(r_[ok] / o[ok])),
                                  "normal_top1_w_mean": float(np.nanmean(top1_w[normal_idx]))})

        for T in sorted(thresholds):
            if T < args.min_rp:
                continue
            for s, e, d in extract_flood_events_windows(obs_series, thresholds[T]):
                obs_peak = float(obs_series[d])
                # 覆盖峰值日的发布日：i + j = d, j = 0..6
                leads_idx = [(j, d - j) for j in range(forecast_step) if 0 <= d - j < N]
                if not leads_idx:
                    continue
                i_list = [i for _, i in leads_idx]
                ratio = float(np.mean(ref_peak[i_list])) / obs_peak if obs_peak > 0 else np.nan
                j0, i0 = leads_idx[0]                                  # lead=1 的发布日
                rows.append({
                    "Basin": basin, "T": T, "peak_idx": int(d), "obs_peak": obs_peak,
                    "ref_peak_mean": float(np.mean(ref_peak[i_list])),
                    "ref_obs_ratio": ratio,
                    "top1_w": float(top1_w[i0]) if n_lib > 0 else np.nan,
                    "top3_w": float(top3_w[i0]) if n_lib > 0 else np.nan,
                    "cos_sim_top1": float(top1_sim[i0]) if n_lib > 0 else np.nan,
                    "n_lib_events": int(n_lib),
                })

    df_ev = pd.DataFrame(rows)
    df_ctrl = pd.DataFrame(ctrl_rows)
    os.makedirs(os.path.dirname(args.result_csv), exist_ok=True)
    df_ev.to_csv(args.result_csv, index=False)
    ctrl_csv = args.result_csv.replace(".csv", "_normal_days.csv")
    df_ctrl.to_csv(ctrl_csv, index=False)

    print(f"\n===== 极端事件检索参考 vs 观测（T>={args.min_rp}）=====")
    if not df_ev.empty:
        print(df_ev.to_string(index=False))
        print("\n--- 汇总（中位数）---")
        for T, g in df_ev.groupby("T"):
            print(f"T={T:>2}  n_events={len(g):>3}  ref/obs 中位数={g.ref_obs_ratio.median():.3f}"
                  f"  top1_w={g.top1_w.median():.3f}  top3_w={g.top3_w.median():.3f}"
                  f"  cos_sim={g.cos_sim_top1.median():.3f}")
        all_ratio = df_ev.ref_obs_ratio.median()
        print(f"\n全部极端事件 ref/obs 中位数 = {all_ratio:.3f}")
    if not df_ctrl.empty:
        print(f"普通日对照 ref/obs 中位数（跨流域中位数）= "
              f"{df_ctrl.normal_ref_obs_ratio_median.median():.3f}")
        print("\n普通日对照明细：")
        print(df_ctrl.to_string(index=False))
    print(f"\nSaved -> {args.result_csv} / {ctrl_csv}")


if __name__ == "__main__":
    main()
