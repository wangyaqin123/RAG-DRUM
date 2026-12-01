"""图五评估：降水预报质量对洪水预报技能与预警能力的影响。

对应 DRUM 论文 Figure 5（并复用其 Text S3 的指标定义，正文已提取确认）：

  指标（一次采样全部产出，无需再单独跑 evaluate_experiment2）：
    - 分预见期逐流域 CRPS（{prefix}_lead_crps.csv，与实验二脚本完全同口径）
    - 分位（尾部）CRPS：分预见期按观测 top 10/5/2/1/0.5/0.2/0.1% 切片，
      与实验一 percentile_crps 完全同口径（{prefix}_fig5_quantile_crps.csv）
    - return period 阈值：Log-Pearson Type III 拟合每流域"年最大日径流序列"
      （USGS Bulletin 17B），得到 2/5/10/20/50 年重现期对应的径流阈值。
    - 洪水事件正确预报：observed 与 predicted 的 peak flow 发生在"同一天"，
      且都超过重现期阈值。
    - precision = 预报事件中真实洪水的比例；recall = 实际洪水事件中被识别比例；
      F1 = 两者调和平均。三者均分 return period、分 lead time 统计。
    - mean lead time：对每个洪水事件，记录"预报最早检测到它的 lead time"，
      未检测到记 0；流域内对所有事件取平均，分 return period 输出。
    - 峰值量级误差 peak_rel_err（并入 fig5_lead_metrics.csv）：事件窗口(±1天)
      内预报集合均值最大值 vs 观测峰值的相对误差，含符号均值与 MAE。
    - 峰现时间偏差 peak_timing_err（并入 fig5_lead_metrics.csv）：窗口内
      预报 argmax 日 - 观测峰日（天），含符号均值与 MAE。
    - 事件窗口条件 CRPS（{prefix}_fig5_event_crps.csv）：只统计目标日落在
      洪水事件窗口内的样本，分重现期 × 预见期。
    - spread / 90% 区间覆盖率（{prefix}_fig5_spread_coverage.csv）：全样本
      + 事件窗口切片，检验 CRPS 改善是否来自 spread 缩小的虚假自信。

  说明：
    - 当前仅支持"实测降水（Daymet）"驱动（= 实验二真实降雨阶段）。
      ECMWF-IFS reforecast 阶段接入后，用同一脚本对两种降水各跑一次即可得到图五对比。
    - predicted peak 用预报集合"均值"作为确定性代表（论文 Text S3 精确定义在补充材料，
      此处采用最常用口径，后续可替换为集合中位数/超阈值概率）。
    - 本文件为实验二新增，不修改 evaluate_experiment2.py / 实验一代码。

  用法（工作目录 = repo 根目录，逐行执行）：
    python -m codes.evaluate_fig5 --config config/rag_config_b2_drum.yaml \
        --ckpt <ckpt.pt> --retrieval_mode soft --limit 8 \
        --num_samples 4 --sampling_steps 20 --result_dir rag_results_fig5_smoke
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
from scipy.stats import pearson3

from codes.rag_config import load_config
from codes.extreme_events import load_basin_daily
from codes.epsilon_conditional_rag_b2 import EpsModel_RAG_B2
from codes.precompute_library_b2 import load_library_b2
from codes.evaluate_experiment2 import prepare_test_basins_b2, evaluate_basin_b2
from codes.evaluate_rag import empirical_crps

RETURN_PERIODS = (2, 5, 10, 20, 50)
LEAD_TIMES = (1, 2, 3, 4, 5, 6, 7)
PERCENTS = [10, 5, 2, 1, 0.5, 0.2, 0.1]  # 与实验一 percentile_crps 口径一致


# --------------------------------------------------------------------------- #
# return period 阈值（Log-Pearson Type III）
# --------------------------------------------------------------------------- #
def compute_lp3_thresholds(annual_max, return_periods=RETURN_PERIODS):
    """对年最大日径流序列拟合 LP3，返回 {T: 阈值(mm/day)}；失败返回 None。"""
    annual_max = np.asarray(annual_max, dtype=np.float64)
    annual_max = annual_max[np.isfinite(annual_max) & (annual_max > 0)]
    if len(annual_max) < 5:
        return None
    x = np.log10(annual_max)
    try:
        a, loc, scale = pearson3.fit(x, method="MM")  # 矩法，样本少时比 MLE 稳
    except Exception:
        return None
    out = {}
    for T in return_periods:
        q = pearson3.ppf(1.0 - 1.0 / float(T), a, loc=loc, scale=scale)
        v = float(10 ** q)
        if not np.isfinite(v) or v <= 0:
            return None
        out[int(T)] = v
    return out


# --------------------------------------------------------------------------- #
# 超阈值洪水事件提取（去聚类）
# --------------------------------------------------------------------------- #
def extract_flood_events_windows(series, thr):
    """连续超阈值日合并为一个事件，返回 [(s, e, peak_day)]，[s, e) 半开区间。"""
    series = np.asarray(series, dtype=np.float64)
    exceed = series > thr
    events = []
    i, n = 0, len(series)
    while i < n:
        if exceed[i]:
            j = i
            while j < n and exceed[j]:
                j += 1
            events.append((i, j, i + int(np.argmax(series[i:j]))))
            i = j
        else:
            i += 1
    return events


def event_day_mask(series, thr):
    """洪水事件窗口内为 True 的逐日 mask（事件条件 CRPS / spread 切片用）。"""
    series = np.asarray(series, dtype=np.float64)
    mask = np.zeros(len(series), dtype=bool)
    for s, e, _ in extract_flood_events_windows(series, thr):
        mask[s:e] = True
    return mask


# --------------------------------------------------------------------------- #
# 图五指标
# --------------------------------------------------------------------------- #
TRIGGER_STATS = ("mean", "p50", "p75", "p90")   # 多口径触发：集合均值 / 50/75/90 分位


def _trigger_series(preds, lead, stat):
    """由预报集合构造用于事件触发的确定性序列 [N]。
    stat='mean' 与原口径完全一致；'pXX' 取集合分位（同一阈值下改变操作点）。"""
    j = lead - 1
    if stat == "mean":
        return preds[:, j, :].mean(axis=1)
    q = float(stat[1:])
    return np.percentile(preds[:, j, :], q, axis=1)


def flood_metrics(obs_series, preds, thresholds, forecast_step=7,
                  trigger_stat="mean"):
    """分 return period、分 lead time 的 recall/precision/F1 + mean lead time
    + 峰值量级误差 + 峰现时间偏差。

    obs_series : [L] 测试期观测径流（已去掉前 time_step 天，与 preds 目标日对齐）
    preds      : [N, forecast_step, S] 预报集合，preds[i, j] 目标日索引 = i + j
    thresholds : {T: 阈值}
    trigger_stat : 触发口径，'mean'（原口径）或 'p50'/'p75'/'p90'
    """
    N = preds.shape[0]
    L = len(obs_series)
    results = {}

    for T in sorted(thresholds):
        thr = thresholds[T]
        obs_events = extract_flood_events_windows(obs_series, thr)   # [(s, e, peak)]
        obs_peaks = [d for _, _, d in obs_events]

        # 每个事件的最大 lead time（最早检测），未检测记 0
        lead_per_event = []
        for d in obs_peaks:
            max_lead = 0
            for lead in range(1, forecast_step + 1):
                i = d - (lead - 1)                     # 发布时刻索引
                if 0 <= i < N:
                    if float(_trigger_series(preds[i:i + 1], lead, trigger_stat)[0]) > thr:
                        max_lead = max(max_lead, lead)
            lead_per_event.append(max_lead)
        mean_lead = float(np.mean(lead_per_event)) if lead_per_event else 0.0

        per_lead = {}
        obs_set = set(obs_peaks)
        for lead in range(1, forecast_step + 1):
            pred_mean = _trigger_series(preds, lead, trigger_stat)   # [N] 触发序列
            pred_series = np.full(L, -np.inf)
            pred_series[lead - 1: lead - 1 + N] = pred_mean
            pred_events = extract_flood_events_windows(pred_series, thr)
            tp = sum(1 for _, _, d in pred_events if d in obs_set)
            recall = tp / len(obs_events) if obs_events else 0.0
            precision = tp / len(pred_events) if pred_events else 0.0
            f1 = (2 * recall * precision / (recall + precision)
                  if (recall + precision) > 0 else 0.0)

            # 峰值量级 / 峰现时间误差：事件窗口±1天内 pred_series 的 max 与 argmax
            rel_errs, timing_errs = [], []
            for s, e, d in obs_events:
                ws, we = max(0, s - 1), min(L, e + 1)
                window = pred_series[ws:we]
                if not np.isfinite(window).any():
                    continue
                pv = float(window.max())                  # 预报峰值（集合均值序列）
                ov = float(obs_series[d])                 # 观测峰值
                if ov > 0:
                    rel_errs.append((pv - ov) / ov)
                timing_errs.append(int(np.argmax(window)) + ws - d)

            per_lead[lead] = {
                "recall": recall, "precision": precision, "f1": f1,
                "n_obs": len(obs_events), "n_pred": len(pred_events), "tp": tp,
                "peak_rel_err_mean": float(np.mean(rel_errs)) if rel_errs else float("nan"),
                "peak_rel_err_mae": float(np.mean(np.abs(rel_errs))) if rel_errs else float("nan"),
                "peak_timing_err_mean": float(np.mean(timing_errs)) if timing_errs else float("nan"),
                "peak_timing_mae": float(np.mean(np.abs(timing_errs))) if timing_errs else float("nan"),
            }

        results[T] = {"mean_lead_time": mean_lead, "n_events": len(obs_events),
                      "per_lead": per_lead}
    return results


# --------------------------------------------------------------------------- #
# 一次采样派生指标：CRPS 矩阵 / 分位 CRPS / 事件条件 CRPS / spread-coverage
# --------------------------------------------------------------------------- #
def crps_matrix(obs, preds):
    """[N, forecast_step] 全样本 CRPS，一次计算供 lead / 分位 / 事件切片复用。"""
    return np.array([[empirical_crps(preds[i, j], obs[i, j])
                      for j in range(preds.shape[1])] for i in range(preds.shape[0])])


def quantile_crps_rows(obs, cmat, percents=PERCENTS):
    """分位（尾部）CRPS：按各预见期观测值的 top N% 切片，与实验一
    percentile_crps 完全同口径（thr = percentile(obs, 100-p)，obs >= thr）。"""
    rows = []
    for j, l in enumerate(LEAD_TIMES):
        o = obs[:, j]
        for p in percents:
            thr = float(np.percentile(o, 100.0 - p))
            idx = np.where(o >= thr)[0]
            rows.append({"Lead": l, "Percent": p, "n": int(len(idx)),
                         "crps": float(cmat[idx, j].mean()) if len(idx) else float("nan")})
    return rows


def event_window_crps_rows(cmat, day_mask):
    """事件窗口条件 CRPS：只统计目标日 (i+j) 落在洪水事件窗口内的样本。"""
    rows = []
    N = cmat.shape[0]
    for j, l in enumerate(LEAD_TIMES):
        tdays = np.arange(N) + j
        valid = tdays < len(day_mask)
        idx = np.arange(N)[valid & day_mask[tdays[valid]]]
        rows.append({"Lead": l, "n_days": int(len(idx)),
                     "crps": float(cmat[idx, j].mean()) if len(idx) else float("nan")})
    return rows


def spread_coverage_by_lead(obs, preds, day_mask=None):
    """分预见期 spread（集合标准差均值）与 90% 区间覆盖率。
    day_mask=None 统计全部样本；否则只统计目标日落在 mask 内的样本
    （前提：loader obs 与 obs_series 逐日对齐校验已通过）。"""
    out = {}
    N = preds.shape[0]
    for j, l in enumerate(LEAD_TIMES):
        idx = np.arange(N)
        if day_mask is not None:
            tdays = idx + j
            valid = tdays < len(day_mask)
            idx = idx[valid & day_mask[tdays[valid]]]
        if len(idx) == 0:
            out[l] = {"n": 0, "spread_mean": float("nan"), "coverage90": float("nan")}
            continue
        ens = preds[idx, j, :]                        # [n, S]
        lo = np.percentile(ens, 5, axis=1)
        hi = np.percentile(ens, 95, axis=1)
        out[l] = {"n": int(len(idx)),
                  "spread_mean": float(ens.std(axis=1).mean()),
                  "coverage90": float(((obs[idx, j] >= lo) & (obs[idx, j] <= hi)).mean())}
    return out


# --------------------------------------------------------------------------- #
# 预测样本落盘 / 离线重算支撑（改指标时无需重新采样）
# --------------------------------------------------------------------------- #
def save_basin_preds(result_dir, basin, obs, preds, obs_series, thresholds, trace=None):
    """把单流域的原始采样结果存盘，供 recompute_fig5.py 离线重算指标。
    目录结构：{result_dir}/preds/{basin}/{preds,obs,obs_series}.npy + thresholds.json
    preds: [N, F, S]  obs: [N, F]  obs_series: [L]  thresholds: {T: thr}
    trace 非空时另存 trace.npz：ref [N,F] 当天注入的混合参考（标准化空间，缩放前）、
    scale [N] 两遍法幅度缩放系数（无重标定则不含该键）。
    """
    d = os.path.join(result_dir, "preds", str(basin))
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "preds.npy"), preds.astype(np.float32))
    np.save(os.path.join(d, "obs.npy"), obs.astype(np.float32))
    np.save(os.path.join(d, "obs_series.npy"), obs_series.astype(np.float32))
    with open(os.path.join(d, "thresholds.json"), "w") as f:
        json.dump({str(k): float(v) for k, v in thresholds.items()}, f)
    if trace is not None and trace.get("ref") is not None:
        payload = {"ref": np.asarray(trace["ref"], dtype=np.float32)}
        if trace.get("scale") is not None:
            payload["scale"] = np.asarray(trace["scale"], dtype=np.float32)
        np.savez_compressed(os.path.join(d, "trace.npz"), **payload)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="图五：降水预报质量对洪水预报技能与预警能力的影响")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--library_path", type=str, default=None)
    ap.add_argument("--ckpt", type=str, required=True, help="RAG-B2 checkpoint（.pt）")
    ap.add_argument("--retrieval_mode", type=str, default="soft",
                    choices=["soft", "no_retrieval"])
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--random_retrieval", type=int, default=0,
                    help="1=Random 内容消融评估：参考在有效条目中均匀随机抽取"
                         "（须搭配 --random_retrieval 1 训练的权重，训练/测试口径一致）")
    ap.add_argument("--sample_groups", type=int, default=1,
                    help="采样期检索多样化组数 G：num_samples 个成员分 G 组，"
                         "每组按检索权重独立抽样参考（1=关闭，保持确定性混合注入）")
    ap.add_argument("--group_k", type=int, default=3,
                    help="每组参考混合的事件数 k（按权重抽样后均匀混合）")
    ap.add_argument("--ref_rescale", type=str, default="none",
                    choices=["none", "pred_peak"],
                    help="推理期参考幅度重标定（两遍法，不重训）：pred_peak 把检索"
                         "参考峰值对齐到第一遍预测的峰值量级，修复普通日高估/"
                         "极端日低估的量级错配。与 --sample_groups 互斥")
    ap.add_argument("--library_version", type=str, default="v1",
                    choices=["v1", "v2"],
                    help="v1=洪峰事件库（retrieval_library_b2.pt，q_dis_proj 形态键）；"
                         "v2=全量库（retrieval_library_full.pt，训练期每天一条含普通日，"
                         "qkey=过去31天径流+未来7天降雨，数据直算）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--basin_ids", type=str, default=None,
                    help="只评指定流域，逗号分隔 ID（如前导零可省略）")
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--num_samples", type=int, default=None)
    ap.add_argument("--sampling_steps", type=int, default=None)
    ap.add_argument("--result_dir", type=str, default="rag_results_fig5")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_preds", type=int, default=1,
                    help="是否把每个流域的原始预测样本(preds/obs)存为.npy，"
                         "供 recompute_fig5.py 离线重算指标（改指标无需重采样）。默认 1")
    ap.add_argument("--save_trace", type=int, default=0,
                    help="是否额外保存采样过程记录 trace.npz（当天注入 cross-attn 的"
                         "检索参考 ref、两遍法缩放系数 scale），用于事后追溯，默认 0")
    ap.add_argument("--spread_inflate", type=float, default=1.0,
                    help="采样后对集合做围绕自身均值的方差膨胀 x'=mu+k*(x-mu)，"
                         "k>1 用于修正欠分散；仅影响指标计算，落盘 npy 仍为原始样本。默认 1.0")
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

    camels_path = Path(cfg.data.camels_path)
    dr = dict(cfg.data.date_ranges)
    test_start = pd.Timestamp(dr["test_start"][:10])
    test_end = pd.Timestamp(dr["test_end"][:10])
    train_start, train_end = dr["train_start"][:10], dr["train_end"][:10]

    want_ids = None
    if args.basin_ids:
        want_ids = set(int(b) for b in args.basin_ids.split(",") if b.strip())
    if args.library_version == "v2":
        from codes.evaluate_experiment2 import prepare_test_basins_v2
        records = prepare_test_basins_v2(cfg, time_step, forecast_step, batch_size,
                                         basin_ids=want_ids)
    else:
        records = prepare_test_basins_b2(cfg, time_step, forecast_step, batch_size)
    if args.basin_ids:
        want = set(int(b) for b in args.basin_ids.split(",") if b.strip())
        records = [r for r in records if int(r["basin"]) in want]
        found = set(int(r["basin"]) for r in records)
        missing = want - found
        if missing:
            print(f"[warn] 以下流域未找到测试数据: {sorted(missing)}")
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
        if args.library_version == "v2":
            from codes.precompute_library_full import load_library_full
            lib_path = args.library_path or os.path.join(args.out_dir, "retrieval_library_full.pt")
            library = load_library_full(lib_path)
        else:
            lib_path = args.library_path or os.path.join(args.out_dir, "retrieval_library_b2.pt")
            library = load_library_b2(lib_path)

    lead_rows, lead_time_rows, crps_rows = [], [], []
    quantile_rows, event_crps_rows, spread_rows = [], [], []
    for rec in tqdm(records, desc=f"mode={args.retrieval_mode}"):
        basin = rec["basin"]
        # 全时段逐日径流：算重现期阈值 + 取测试期观测
        try:
            df = load_basin_daily(camels_path, basin)
        except (FileNotFoundError, KeyError) as e:
            print(f"[skip fig5] {basin}: {e}")
            continue
        annual_max = df["runoff"].groupby(df.index.year).max().values
        thresholds = compute_lp3_thresholds(annual_max)
        if thresholds is None:
            print(f"[skip fig5] {basin}: LP3 拟合失败")
            continue
        obs_test = df.loc[test_start:test_end, "runoff"].values
        obs_series = obs_test[time_step:]                    # 去掉前 time_step 天（无预报）

        # 一次采样：CRPS 矩阵供全部切片复用
        # ref_rescale=pred_peak 时需训练期径流标准化参数（与建库口径一致）
        runoff_mean_std = None
        if args.ref_rescale == "pred_peak":
            runoff_train = df.loc[train_start:train_end, "runoff"].values
            runoff_mean_std = (float(np.mean(runoff_train)),
                              float(np.std(runoff_train)) + 1e-8)
        out = evaluate_basin_b2(model, library, rec, cfg, device,
                                args.retrieval_mode, tau,
                                sample_groups=args.sample_groups,
                                group_k=args.group_k,
                                ref_rescale=args.ref_rescale,
                                runoff_mean_std=runoff_mean_std,
                                return_trace=bool(args.save_trace),
                                random_retrieval=bool(args.random_retrieval))
        trace = None
        if args.save_trace:
            obs, preds, trace = out
        else:
            obs, preds = out
        # 方差校准：仅在指标计算时膨胀集合，落盘仍为原始样本（避免重算时二次膨胀）
        if args.spread_inflate != 1.0:
            mu = preds.mean(axis=-1, keepdims=True)
            preds_eval = mu + args.spread_inflate * (preds - mu)
        else:
            preds_eval = preds
        # 落盘原始采样：后续改指标用 recompute_fig5.py 离线重算，无需重新采样
        if args.save_preds:
            save_basin_preds(args.result_dir, basin, obs, preds, obs_series,
                             thresholds, trace=trace)
        cmat = crps_matrix(obs, preds_eval)

        # 1) 分预见期逐流域 CRPS（与 evaluate_experiment2 输出完全同口径）
        crps_rows.append({"Basin": basin,
                          **{f"crps_l{l}": float(cmat[:, j].mean())
                             for j, l in enumerate(LEAD_TIMES)}})

        # 1b) 分位（尾部）CRPS：与实验一 top% 口径一致
        for r in quantile_crps_rows(obs, cmat):
            quantile_rows.append({"Basin": basin, **r})

        # 2) 分重现期 recall/precision/F1 + mean lead time + 峰值/峰现时间误差
        #    多口径触发：mean / P50 / P75 / P90，同一份 preds 派生，不重复采样
        for trigger_stat in TRIGGER_STATS:
            metrics = flood_metrics(obs_series, preds_eval, thresholds, forecast_step,
                                    trigger_stat=trigger_stat)
            for T, m in metrics.items():
                lead_time_rows.append({"Basin": basin, "ReturnPeriod": T,
                                       "Trigger": trigger_stat,
                                       "mean_lead_time": m["mean_lead_time"],
                                       "n_events": m["n_events"]})
                for lead, p in m["per_lead"].items():
                    lead_rows.append({"Basin": basin, "ReturnPeriod": T,
                                      "Trigger": trigger_stat, "Lead": lead,
                                      **p})

        # 3) 事件窗口条件 CRPS + 事件切片 spread/coverage
        #    （依赖 loader obs 与 obs_series 逐日对齐，先校验，坏样本被删过的流域跳过）
        N = preds.shape[0]
        if obs.shape[0] == N and len(obs_series) >= N + forecast_step - 1:
            aligned = all(np.allclose(obs[:, j], obs_series[j:j + N])
                          for j in range(forecast_step))
        else:
            aligned = False
        if aligned:
            for T in sorted(thresholds):
                mask = event_day_mask(obs_series, thresholds[T])
                if not mask.any():
                    continue
                for r in event_window_crps_rows(cmat, mask):
                    event_crps_rows.append({"Basin": basin, "ReturnPeriod": T, **r})
                for l, s_ in spread_coverage_by_lead(obs, preds_eval, mask).items():
                    spread_rows.append({"Basin": basin, "Slice": f"event_T{T}",
                                        "Lead": l, **s_})
        else:
            print(f"[warn] {basin}: loader obs 与 obs_series 未对齐"
                  f"（测试期可能删除过坏样本），跳过事件条件 CRPS / 事件切片 spread")

        # 4) 全样本 spread / 90% 覆盖率
        for l, s_ in spread_coverage_by_lead(obs, preds_eval, None).items():
            spread_rows.append({"Basin": basin, "Slice": "all", "Lead": l, **s_})

    df_lead = pd.DataFrame(lead_rows)
    df_lt = pd.DataFrame(lead_time_rows)
    df_crps = pd.DataFrame(crps_rows)
    df_q = pd.DataFrame(quantile_rows)
    df_ev = pd.DataFrame(event_crps_rows)
    df_sc = pd.DataFrame(spread_rows)
    prefix = "DRUM-B2" if args.retrieval_mode == "no_retrieval" else "RAG-DRUM-B2"
    if not df_lead.empty:
        df_lead.to_csv(os.path.join(args.result_dir, f"{prefix}_fig5_lead_metrics.csv"),
                       index=False)
    if not df_lt.empty:
        df_lt.to_csv(os.path.join(args.result_dir, f"{prefix}_fig5_mean_lead_time.csv"),
                     index=False)
    if not df_crps.empty:
        df_crps.to_csv(os.path.join(args.result_dir, f"{prefix}_lead_crps.csv"),
                       index=False)
    if not df_q.empty:
        df_q.to_csv(os.path.join(args.result_dir, f"{prefix}_fig5_quantile_crps.csv"),
                    index=False)
    if not df_ev.empty:
        df_ev.to_csv(os.path.join(args.result_dir, f"{prefix}_fig5_event_crps.csv"),
                     index=False)
    if not df_sc.empty:
        df_sc.to_csv(os.path.join(args.result_dir, f"{prefix}_fig5_spread_coverage.csv"),
                     index=False)

    # 跨流域汇总（分 return period、分 lead time 均值）
    summary = {"model": args.retrieval_mode, "seed": args.seed,
               "n_basins": int(len(df_lt["Basin"].unique())) if not df_lt.empty else 0}
    if not df_lead.empty:
        g = df_lead.groupby(["ReturnPeriod", "Trigger", "Lead"])[["recall", "precision", "f1"]].mean()
        summary["lead_metrics_mean"] = g.reset_index().to_dict("records")
    if not df_lt.empty:
        g2 = df_lt.groupby(["ReturnPeriod", "Trigger"])[["mean_lead_time", "n_events"]].mean()
        summary["mean_lead_time_mean"] = g2.reset_index().to_dict("records")
    if not df_crps.empty:
        summary["lead_crps_mean"] = {f"crps_l{l}": float(df_crps[f"crps_l{l}"].mean())
                                     for l in LEAD_TIMES}
    if not df_q.empty:
        summary["quantile_crps_mean"] = (
            df_q.groupby(["Percent", "Lead"])["crps"].mean().reset_index()
            .to_dict("records"))
    if not df_ev.empty:
        summary["event_crps_mean"] = (
            df_ev.groupby(["ReturnPeriod", "Lead"])[["crps", "n_days"]].mean()
            .reset_index().to_dict("records"))
    if not df_sc.empty:
        summary["spread_coverage_mean"] = (
            df_sc.groupby(["Slice", "Lead"])[["spread_mean", "coverage90"]].mean()
            .reset_index().to_dict("records"))
    if not df_lead.empty:
        summary["peak_err_mean"] = (
            df_lead.groupby(["ReturnPeriod", "Trigger", "Lead"])
            [["peak_rel_err_mean", "peak_rel_err_mae",
              "peak_timing_err_mean", "peak_timing_mae"]].mean()
            .reset_index().to_dict("records"))
    with open(os.path.join(args.result_dir, f"summary_{prefix}_fig5.json"), "w") as f:
        json.dump(summary, f, indent=1)

    # 落盘重算元信息：recompute_fig5.py 依赖 forecast_step / lead_times 等
    with open(os.path.join(args.result_dir, "meta.json"), "w") as f:
        json.dump({
            "forecast_step": int(forecast_step),
            "lead_times": [int(x) for x in LEAD_TIMES],
            "percents": [float(x) for x in PERCENTS],
            "trigger_stats": list(TRIGGER_STATS),
            "retrieval_mode": args.retrieval_mode,
            "library_version": args.library_version,
            "tau": float(tau),
            "num_samples": int(cfg.evaluate.num_samples),
            "sampling_steps": int(cfg.evaluate.sampling_steps),
            "n_basins": int(len(df_lt["Basin"].unique())) if not df_lt.empty else 0,
        }, f, indent=1)

    print("\n跨流域 mean lead time（分重现期、分触发口径）：")
    if not df_lt.empty:
        print(df_lt.pivot_table(index="ReturnPeriod", columns="Trigger",
                                values="mean_lead_time").round(3).to_string())
    print("\n跨流域 F1（分重现期、分触发口径，7 个预见期均值）：")
    if not df_lead.empty:
        print(df_lead.pivot_table(index="ReturnPeriod", columns="Trigger", values="f1")
              .round(3).to_string())
    print("\n跨流域尾部 CRPS（top%，分预见期）：")
    if not df_q.empty:
        print(df_q.pivot_table(index="Percent", columns="Lead", values="crps")
              .round(3).to_string())
    print("\n跨流域事件窗口条件 CRPS（分重现期、分预见期）：")
    if not df_ev.empty:
        print(df_ev.pivot_table(index="ReturnPeriod", columns="Lead", values="crps")
              .round(3).to_string())
    print(f"\nSaved -> {args.result_dir}")


if __name__ == "__main__":
    main()
