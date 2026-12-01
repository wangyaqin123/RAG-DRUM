"""实验二：1~7 天预见期逐流域分预见期 CRPS 评估（真实降雨）。

对每个流域在测试期逐日做 1~7 天预见期径流预报，得到 obs[N,7] 与 preds[N,7,S]，
对 7 个预见期分别计算逐流域平均 CRPS，输出 {MODEL}_lead_crps.csv（列：Basin,crps_l1..crps_l7）。

用于对比：
  DRUM 实验二基线（no_retrieval） vs RAG-DRUM-B2（软检索），
  检验检索在 7 天任务上的真实增量（相对实验一单日任务，参考与目标时间尺度对齐）。

用法（工作目录 = repo 根，逐行执行）：
  python -m codes.evaluate_experiment2 --ckpt <ckpt.pt> --retrieval_mode soft --limit 8
  python -m codes.evaluate_experiment2 --ckpt <ckpt.pt> --retrieval_mode no_retrieval --limit 8
"""
import argparse
import json
import os
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm

from codes.rag_config import load_config
from codes.create_data import create_X
from codes.create_data_exp2 import create_X_forecast, create_Y_seq, ForecastDataset
from codes.load_forcing import load_forcing
from codes.load_discharge import load_discharge
from codes.load_attribute import load_attribute
from codes.get_normal_attribute import get_normal_attribute
from codes.predefined_stats import get_mean_std_values
from codes.epsilon_conditional_rag_b2 import EpsModel_RAG_B2
from codes.precompute_library_b2 import load_library_b2
from codes.evaluate_rag import ddim_sample, empirical_crps

_FORCING_SOURCES = {
    "daymet": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "nldas": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "maurer": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
}

LEAD_TIMES = [1, 2, 3, 4, 5, 6, 7]


def prepare_test_basins_b2(cfg, time_step, forecast_step, batch_size):
    """实验二测试数据：每条样本 (X[365,15], X_f[7], Y[7])。"""
    camels_path = Path(cfg.data.camels_path)
    basin_list = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    path_attribute = camels_path / "camels_attributes"
    normal_attribute = get_normal_attribute(basin_list, path_attribute)
    mean_std_values = get_mean_std_values(dict(cfg.data.date_ranges))

    records = []
    for basin in basin_list:
        try:
            forcing, area = load_forcing(camels_path, basin, is_train=False, is_valid=False,
                                         date_ranges=dict(cfg.data.date_ranges),
                                         forcing_sources=_FORCING_SOURCES,
                                         mean_std_values=mean_std_values)
            discharge = load_discharge(camels_path, basin, area, is_train=False, is_valid=False,
                                       date_ranges=dict(cfg.data.date_ranges))
        except (RuntimeError, FileNotFoundError) as e:
            print(f"[skip test] {basin}: {e}")
            continue

        Y = np.array(create_Y_seq(discharge, time_step, forecast_step))
        n = len(Y)
        if n == 0:
            continue
        X = np.array(create_X(forcing, time_step))[:n]
        Xf = np.array(create_X_forecast(forcing, time_step, forecast_step, prcp_col=0))[:n]
        if len(X) != n or len(Xf) != n:
            raise ValueError(f"basin {basin}: forcing/discharge 长度不一致 X={len(X)} Xf={len(Xf)} Y={n}")

        bad = (Y < 0).any(axis=1) | np.isnan(Y).any(axis=1)
        if bad.any():
            X = np.delete(X, np.where(bad)[0], axis=0)
            Xf = np.delete(Xf, np.where(bad)[0], axis=0)
            Y = np.delete(Y, np.where(bad)[0], axis=0)
        if len(Y) == 0:
            continue

        loader = torch.utils.data.DataLoader(
            ForecastDataset(X, Xf, Y), batch_size=batch_size, shuffle=False, drop_last=False)
        static = torch.tensor(load_attribute(basin, normal_attribute), dtype=torch.float32)

        records.append({"basin": basin, "loader": loader, "static": static})
    return records


def prepare_test_basins_v2(cfg, time_step, forecast_step, batch_size, basin_ids=None):
    """v2 测试数据：v1 样本 + 每流域 qkeys [N,38]（全量库检索 key）。

    basin_ids: 提前过滤（set[int]），None=全部流域——531 流域逐个 load
    全期序列较慢，只评子集时传入可跳过无关流域的加载。

    qkey = concat(runoff_z[t-30:t+1] (31), Xf[i] (7))，t = 测试期发布时刻。
    径流窗口从全期 df 取（跨训练/测试边界样本也有完整 31 天），
    标准化用训练期 r_mean/r_std（与建库口径一致）。
    测试 loader shuffle=False → qkeys 按样本序存 rec dict，评估端按偏移切片。
    """
    from codes.check_basin_start_date import check_basin_start_date
    from codes.extreme_events import load_basin_daily
    from codes.retrieval_full import make_qkey

    camels_path = Path(cfg.data.camels_path)
    basin_list = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    path_attribute = camels_path / "camels_attributes"
    normal_attribute = get_normal_attribute(basin_list, path_attribute)
    mean_std_values = get_mean_std_values(dict(cfg.data.date_ranges))
    data_dir = camels_path / "usgs_streamflow"
    train_start = pd.Timestamp(cfg.data.date_ranges["train_start"][:10])
    train_end = pd.Timestamp(cfg.data.date_ranges["train_end"][:10])

    records = []
    for basin in basin_list:
        if basin_ids is not None and int(basin) not in basin_ids:
            continue
        try:
            forcing, area = load_forcing(camels_path, basin, is_train=False, is_valid=False,
                                         date_ranges=dict(cfg.data.date_ranges),
                                         forcing_sources=_FORCING_SOURCES,
                                         mean_std_values=mean_std_values)
            discharge = load_discharge(camels_path, basin, area, is_train=False, is_valid=False,
                                       date_ranges=dict(cfg.data.date_ranges))
        except (RuntimeError, FileNotFoundError) as e:
            print(f"[skip test] {basin}: {e}")
            continue

        Y = np.array(create_Y_seq(discharge, time_step, forecast_step))
        n = len(Y)
        if n == 0:
            continue
        X = np.array(create_X(forcing, time_step))[:n]
        Xf = np.array(create_X_forecast(forcing, time_step, forecast_step, prcp_col=0))[:n]
        if len(X) != n or len(Xf) != n:
            raise ValueError(f"basin {basin}: forcing/discharge 长度不一致 X={len(X)} Xf={len(Xf)} Y={n}")

        bad = (Y < 0).any(axis=1) | np.isnan(Y).any(axis=1)
        keep = ~bad   # 延迟到 qkeys 算完后一起过滤（qkey 的降雨段需要原始 Xf 对齐）

        # ---- qkeys：过去31天标准化径流 + 未来7天标准化降雨 ----
        try:
            df = load_basin_daily(camels_path, basin)
        except (FileNotFoundError, KeyError) as e:
            print(f"[skip test-v2] {basin}: {e}")
            continue
        start_date = check_basin_start_date(basin, data_dir)
        adj_train_start = train_start
        if start_date is not None and start_date != pd.Timestamp("1980-01-01"):
            adj_train_start = start_date
        runoff_train = df.loc[adj_train_start:train_end, "runoff"].values.astype(np.float64)
        r_mean, r_std = float(np.mean(runoff_train)), float(np.std(runoff_train)) + 1e-8
        test_start = pd.Timestamp(cfg.data.date_ranges["test_start"][:10])
        runoff_full = df["runoff"].values.astype(np.float64)
        runoff_z = (runoff_full - r_mean) / r_std

        # 发布时刻日期 → df 全序列位置（一次向量化），滑窗取过去 31 天径流
        dates = pd.date_range(test_start + pd.Timedelta(days=time_step - 1),
                              periods=n, freq="D")
        pos = df.index.get_indexer(dates)
        if (pos < 0).any() or (pos < 30).any():
            print(f"[skip test-v2] {basin}: 发布时刻未对齐全期序列")
            continue
        idx = pos[:, None] + np.arange(-30, 1)[None, :]          # [n,31]
        qkeys = make_qkey(runoff_z[idx], np.asarray(Xf, dtype=np.float64))

        if bad.any():
            X, Xf, Y, qkeys = X[keep], Xf[keep], Y[keep], qkeys[keep]
        if len(Y) == 0:
            continue

        loader = torch.utils.data.DataLoader(
            ForecastDataset(X, Xf, Y), batch_size=batch_size, shuffle=False, drop_last=False)
        static = torch.tensor(load_attribute(basin, normal_attribute), dtype=torch.float32)

        records.append({"basin": basin, "loader": loader, "static": static,
                        "qkeys": torch.tensor(qkeys, dtype=torch.float32)})
    return records


@torch.no_grad()
def evaluate_basin_b2(model, library, rec, cfg, device, retrieval_mode, tau,
                      sample_groups=1, group_k=3, ref_rescale="none",
                      runoff_mean_std=None, rescale_first_samples=20,
                      return_trace=False, random_retrieval=False):
    """单流域实验二评估，返回 obs [N,7], preds [N,7,S]。

    return_trace=True 时额外返回 trace dict（采样过程记录）：
      ref   [N,7] 当天实际注入 cross-attn 的混合参考曲线（标准化空间，缩放前）
      scale [N]   两遍法幅度缩放系数 s_i（原始空间峰值比，ref_rescale=none 时为 None）
    用于事后追溯"某流域某天检索到了什么参考"，不影响采样本身。

    ref_rescale="pred_peak"：推理期幅度重标定（两遍法，不重训）。
      背景：检索参考是历史洪峰（原始空间 mm/day），普通日 ref/obs 高估 ~23x、
      极端事件日低估至 ~0.21x，注入内容量级与目标错配，导致预测分布收缩
      （CRPS 好、recall/coverage 差）。
      做法：第一遍用 rescale_first_samples 个成员快速估计每个样本的预测峰值
      p0[i]（mm/day，集合均值最大预见期值）；按 s_i = p0_peak / ref_peak_raw
      把参考峰值对齐到模型自身预测量级（仿射映射回标准化空间），第二遍
      全量采样。s_i 限幅 [0.05, 5] 防数值爆炸；参考峰值近零的样本不缩放。
      runoff_mean_std = (r_mean, r_std)：训练期径流标准化参数（与建库口径一致）。
      注：ref_rescale 与 sample_groups>1 互斥（组合口径另议）。
    """
    sampling_steps = int(cfg.evaluate.sampling_steps)
    n_steps = int(cfg.train.n_steps)
    forecast_step = int(cfg.data.forecast_step)
    full_samples = int(cfg.evaluate.num_samples)
    assert not (ref_rescale != "none" and sample_groups > 1), \
        "ref_rescale 与 sample_groups 暂不组合使用"
    if ref_rescale != "none":
        assert retrieval_mode == "soft" and library is not None, \
            "ref_rescale 仅作用于检索参考（soft 模式）"
        assert runoff_mean_std is not None, "ref_rescale 需要 runoff_mean_std"
        r_mean, r_std = float(runoff_mean_std[0]), float(runoff_mean_std[1])

    sample_offsets = None    # 两遍法使用；闭包捕获（none 路径不触达）
    refs = []                # return_trace=True 时收集每 batch 的注入参考

    def _run_pass(n_samples, scale_factors=None, hd_cache=None, collect_ref=False):
        """跑一遍完整采样。
        scale_factors: [N] tensor 或 None（原始空间峰值比值 s_i）。
        hd_cache: list of per-batch history_dis tensor；None 时每遍现检索。
        collect_ref: 收集未缩放的注入参考到 refs（采样过程记录）。"""
        obs_list, pred_blocks = [], []
        off0 = 0                                  # 样本全局偏移（qkeys 切片用）
        for b_idx, (X, Xf, Y) in enumerate(rec["loader"]):
            X = X.to(device)
            Xf = Xf.to(device)
            B = X.shape[0]
            xs = rec["static"].to(device).unsqueeze(0).expand(B, -1)

            xd_emb, xs_emb = model.encode(X, xs)

            history_dis = None
            group_dis = None
            if retrieval_mode == "soft" and library is not None:
                if hd_cache is not None:
                    history_dis = hd_cache[b_idx].to(device)
                elif "qkeys" in rec:               # v2 全量库：qkey 数据直算
                    qk = rec["qkeys"][off0: off0 + B].to(device)
                    history_dis, _ = library.soft_retrieve_full(rec["basin"], qk, tau=tau,
                                                                random=random_retrieval)
                else:
                    q_ctx = model.forecast_ctx(X[:, -31:, :], xs, Xf)  # [B,384]
                    q_dis = model.q_dis_proj(q_ctx)                     # [B,4]
                    history_dis, _ = library.soft_retrieve(rec["basin"], q_dis, tau=tau)
                    if sample_groups > 1:
                        group_dis, _ = library.sample_retrieve(rec["basin"], q_dis,
                                                               n_groups=sample_groups,
                                                               group_k=group_k, tau=tau)
                if collect_ref:
                    refs.append(history_dis.detach().cpu().numpy().copy())
                if scale_factors is not None:
                    off = sample_offsets[b_idx]
                    s = scale_factors[off:off + B].to(device)          # [B] 原始空间比值
                    # 原始空间 h_raw*s  ↔  标准化空间 s*h_std + (s-1)*r_mean/r_std
                    shift = ((s - 1.0) * r_mean / r_std).unsqueeze(1)
                    history_dis = s.unsqueeze(1) * history_dis + shift
                    history_dis = history_dis.clamp(-5.0, 30.0)        # z 值防爆

            per_batch = []
            for s_idx in range(n_samples):
                if group_dis is not None:
                    g = min(s_idx * sample_groups // n_samples, sample_groups - 1)
                    cur_hd = group_dis[:, g, :]
                else:
                    cur_hd = history_dis

                def predict_fn(x, t_norm, _xd_emb=xd_emb, _xs_emb=xs_emb,
                               _history_dis=cur_hd):
                    t_emb = model.time_embedding(torch.full((x.shape[0],), t_norm, device=device))
                    # decode 内部自行计算 forecast 嵌入，这里直接传原始 Xf
                    return model.decode(x, t_emb, _xd_emb, _xs_emb, Xf, history_dis=_history_dis)

                x = ddim_sample(predict_fn, B, n_steps, sampling_steps, device, out_dim=forecast_step)
                per_batch.append(x.cpu().numpy())                      # [B,7]
            pred_blocks.append(np.stack(per_batch, axis=-1))           # [B,7,S]
            obs_list.append(Y.numpy())                                 # [B,7]
            off0 += B

        obs = np.concatenate(obs_list, axis=0)                         # [N,7]
        preds = np.concatenate(pred_blocks, axis=0)                    # [N,7,S]
        return obs, preds

    if ref_rescale == "none":
        out = _run_pass(full_samples, collect_ref=return_trace)
        if not return_trace:
            return out
        ref = np.concatenate(refs, axis=0) if refs else None
        return (*out, {"ref": ref, "scale": None})

    # ---------- 两遍法幅度重标定 ----------
    # 第一遍：少成员快速估计预测峰值 + 缓存各 batch 参考序列（检索确定性，两遍一致）
    sample_offsets, hd_cache, off = [], [], 0
    for X, Xf, Y in rec["loader"]:
        B = X.shape[0]
        sample_offsets.append(off)
        off += B
        Xc, Xfc = X.to(device), Xf.to(device)
        xs = rec["static"].to(device).unsqueeze(0).expand(B, -1)
        if "qkeys" in rec:                          # v2 全量库
            qk = rec["qkeys"][off: off + B].to(device)
            hd, _ = library.soft_retrieve_full(rec["basin"], qk, tau=tau,
                                               random=random_retrieval)
        else:                                       # v1 洪峰库
            q_ctx = model.forecast_ctx(Xc[:, -31:, :], xs, Xfc)
            q_dis = model.q_dis_proj(q_ctx)
        if "qkeys" not in rec:
            hd, _ = library.soft_retrieve(rec["basin"], q_dis, tau=tau)
        hd_cache.append(hd.detach().cpu())
    if off == 0:
        return np.zeros((0, forecast_step)), np.zeros((0, forecast_step, full_samples))

    obs0, preds0 = _run_pass(rescale_first_samples, hd_cache=hd_cache)  # 第一遍：不缩放
    # 预测峰值（原始空间 mm/day）：集合均值 → max over 预见期
    p0_peak = preds0.mean(axis=-1).max(axis=1)                          # [N]
    # 参考峰值反标准化（与建库口径一致）
    ref_peak_raw = np.concatenate([hd.max(dim=1).values.numpy() for hd in hd_cache])
    ref_peak_raw = ref_peak_raw * r_std + r_mean                        # [N] mm/day
    s = p0_peak / np.maximum(ref_peak_raw, 1e-3)
    s[ref_peak_raw < 1e-3] = 1.0                                        # 近零参考不缩放
    s = np.clip(s, 0.05, 5.0)
    print(f"    [ref_rescale] s_i: median={np.median(s):.3f} "
          f"p10={np.percentile(s,10):.3f} p90={np.percentile(s,90):.3f}")
    scale_factors = torch.tensor(s, dtype=torch.float32)

    obs1, preds1 = _run_pass(full_samples, scale_factors=scale_factors,
                             hd_cache=hd_cache)                        # 第二遍：全量采样
    if not return_trace:
        return obs1, preds1
    ref = np.concatenate([hd.numpy() for hd in hd_cache], axis=0) if hd_cache else None
    return obs1, preds1, {"ref": ref, "scale": s}


def lead_crps(obs, preds):
    """obs [N,7], preds [N,7,S] -> {l1: crps, ..., l7: crps}（逐流域内平均）。"""
    out = {}
    for j, l in enumerate(LEAD_TIMES):
        crps_vals = np.array([empirical_crps(preds[i, j], obs[i, j]) for i in range(len(obs))])
        out[l] = float(crps_vals.mean())
    return out


def main():
    ap = argparse.ArgumentParser(description="实验二：分预见期 CRPS 评估")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--library_path", type=str, default=None)
    ap.add_argument("--ckpt", type=str, required=True, help="RAG-B2 checkpoint（.pt）")
    ap.add_argument("--retrieval_mode", type=str, default="soft",
                    choices=["soft", "no_retrieval"])
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--basin_ids", type=str, default=None,
                    help="只评指定流域，逗号分隔 ID（如前导零可省略）")
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--num_samples", type=int, default=None)
    ap.add_argument("--sampling_steps", type=int, default=None)
    ap.add_argument("--result_dir", type=str, default="rag_results_experiment2")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = load_config(args.config)
    cfg.data.out_dir = args.out_dir
    device = torch.device(args.device)
    time_step = int(cfg.data.time_step)
    forecast_step = int(cfg.data.forecast_step)
    batch_size = args.batch_size or int(cfg.train.batch_size)
    tau = args.tau if args.tau is not None else float(cfg.retrieval.tau)
    if args.num_samples:
        cfg.evaluate.num_samples = args.num_samples
    if args.sampling_steps:
        cfg.evaluate.sampling_steps = args.sampling_steps
    os.makedirs(args.result_dir, exist_ok=True)

    records = prepare_test_basins_b2(cfg, time_step, forecast_step, batch_size)
    if args.basin_ids:
        want = set(int(b) for b in args.basin_ids.split(",") if b.strip())
        records = [r for r in records if int(r["basin"]) in want]
    if args.limit:
        records = records[: args.limit]
    print(f"Prepared {len(records)} test basins")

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

    library = None
    if args.retrieval_mode == "soft":
        lib_path = args.library_path or os.path.join(args.out_dir, "retrieval_library_b2.pt")
        library = load_library_b2(lib_path)

    rows = []
    for rec in tqdm(records, desc=f"mode={args.retrieval_mode}"):
        obs, preds = evaluate_basin_b2(model, library, rec, cfg, device,
                                       args.retrieval_mode, tau)
        row = {"Basin": rec["basin"]}
        row.update({f"crps_l{l}": v for l, v in lead_crps(obs, preds).items()})
        rows.append(row)

    df = pd.DataFrame(rows)
    prefix = "DRUM-B2" if args.retrieval_mode == "no_retrieval" else "RAG-DRUM-B2"
    out_csv = os.path.join(args.result_dir, f"{prefix}_lead_crps.csv")
    df.to_csv(out_csv, index=False)

    lead_cols = [f"crps_l{l}" for l in LEAD_TIMES]
    summary = {"model": prefix, "mode": args.retrieval_mode, "seed": args.seed,
               "n_basins": int(len(df))}
    for c in lead_cols:
        summary[f"{c}_mean"] = float(df[c].mean())
    with open(os.path.join(args.result_dir, f"summary_{prefix}.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print("\n跨流域 CRPS 均值（分预见期）：")
    print(df[lead_cols].describe().to_string())
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()
