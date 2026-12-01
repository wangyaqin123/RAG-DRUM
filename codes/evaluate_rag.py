"""阶段四：方案A RAG-DRUM 尾部评估与消融。

核心评估（在测试集 runoff > Q95 的子集上）：
  - 尾部锐度：洪峰相对误差的中位数与 90 分位绝对值
  - 尾部概率校准：CRPS、90%/95% 区间覆盖率

消融（--mode）：
  main       分层候选池 + 真实检索（默认）
  random     检索特异性消融：候选池内随机 k 事件采样
  random_global 全局池内随机 k 事件采样（与 global 配对，解耦池范围与选择规则）
  global     候选池结构消融：全局 531 流域检索
  self       候选池结构消融：仅目标流域自身检索
  no_phi     检索键消融：移除 φ_ext，仅用 [Pool(xd_emb), Pool(xs_emb)]
  leave_out  留出极端测试：各流域洪峰排名前 2 事件移出检索库
  k_grid     k 值敏感性：k ∈ {1,3,5,8} 的尾部 CRPS 曲线
  drum_base  DRUM 基线（原始 EpsModel，无检索）

用法（逐行）：
  python -m codes.evaluate_rag --mode main            --limit 8
  python -m codes.evaluate_rag --mode k_grid          --limit 8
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
from codes.create_data import create_X, create_Y, TimeseriesDataset
from codes.load_forcing import load_forcing
from codes.load_discharge import load_discharge
from codes.load_attribute import load_attribute
from codes.get_normal_attribute import get_normal_attribute
from codes.predefined_stats import get_mean_std_values
from codes.epsilon_conditional import EpsModel
from codes.epsilon_conditional_rag import EpsModel_RAG
from codes.precompute_library import load_library
from codes.retrieval import RetrievalLibrary, build_candidate_keys

_FORCING_SOURCES = {
    "daymet": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "nldas": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
    "maurer": ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
}

_C_RET_DIM = 384


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def empirical_crps(ensemble: np.ndarray, obs: float) -> float:
    """单样本经验 CRPS。ensemble: [num_samples]。"""
    m = len(ensemble)
    term1 = float(np.mean(np.abs(ensemble - obs)))
    if m < 2:
        return term1
    d = np.abs(ensemble[:, None] - ensemble[None, :])
    eye = np.eye(m, dtype=bool)
    term2 = float(d[~eye].mean())
    return term1 - 0.5 * term2


def interval_coverage(ensemble: np.ndarray, obs: float, level: float) -> int:
    lo, hi = np.percentile(ensemble, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return int(lo <= obs <= hi)


def tail_metrics(obs: np.ndarray, preds: np.ndarray, q_dis95: float, levels=(0.90, 0.95)):
    """obs: [N], preds: [N, num_samples]。返回尾部（obs>Q95）指标 dict。"""
    mask = obs > q_dis95
    if mask.sum() == 0:
        return {"n_tail": 0, "n_total": int(len(obs))}
    o = obs[mask]
    p = preds[mask]
    pred_mean = p.mean(axis=1)
    rel_err = np.abs(pred_mean - o) / np.clip(o, 1e-6, None)

    crps_vals = np.array([empirical_crps(p[i], o[i]) for i in range(len(o))])

    out = {
        "n_total": int(len(obs)),
        "n_tail": int(mask.sum()),
        "rel_err_median": float(np.median(rel_err)),
        "rel_err_q90": float(np.quantile(rel_err, 0.90)),
        "crps_mean": float(np.mean(crps_vals)),
        "crps_median": float(np.median(crps_vals)),
    }
    for lv in levels:
        cov = np.mean([interval_coverage(p[i], o[i], lv) for i in range(len(o))])
        out[f"coverage_{int(lv*100)}"] = float(cov)
    return out


# --------------------------------------------------------------------------- #
# 采样
# --------------------------------------------------------------------------- #
def ddim_sample(predict_fn, B, n_steps, sampling_steps, device, out_dim=1):
    """通用 DDIM 采样（guide_w=0，确定性）。predict_fn(x, t_norm) -> [B, out_dim]。"""
    x = torch.randn(B, out_dim, device=device)
    beta = torch.linspace(0.0001, 0.02, n_steps, device=device)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    stride = n_steps // sampling_steps
    for i in range(sampling_steps - 1, -1, -1):
        t_train = i * stride
        t_norm = t_train / float(n_steps)
        eps = predict_fn(x, t_norm)
        ab_t = alpha_bar[t_train]
        ab_prev = torch.tensor(1.0, device=device) if i == 0 else alpha_bar[(i - 1) * stride]
        pred_x0 = (x - torch.sqrt(1.0 - ab_t) * eps) / (torch.sqrt(ab_t) + 1e-8)
        x = torch.sqrt(ab_prev) * pred_x0 + torch.sqrt(1.0 - ab_prev) * eps
    return x.clamp(min=0.0)


def ddpm_sample(predict_fn, B, n_steps, device, out_dim=1):
    """通用 DDPM 祖先采样：完整执行 n_steps 步，t>0 时加入后验噪声。"""
    x = torch.randn(B, out_dim, device=device)
    beta = torch.linspace(0.0001, 0.02, n_steps, device=device)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)

    for t in range(n_steps - 1, -1, -1):
        t_norm = t / float(n_steps)
        eps = predict_fn(x, t_norm)
        ab_t = alpha_bar[t]
        ab_prev = torch.tensor(1.0, device=device) if t == 0 else alpha_bar[t - 1]
        pred_x0 = (x - torch.sqrt(1.0 - ab_t) * eps) / (torch.sqrt(ab_t) + 1e-8)

        # q(x_{t-1} | x_t, x0) 的后验均值与方差。
        mean_coef_x0 = beta[t] * torch.sqrt(ab_prev) / (1.0 - ab_t)
        mean_coef_xt = (1.0 - ab_prev) * torch.sqrt(alpha[t]) / (1.0 - ab_t)
        mean = mean_coef_x0 * pred_x0 + mean_coef_xt * x
        if t > 0:
            posterior_var = beta[t] * (1.0 - ab_prev) / (1.0 - ab_t)
            x = mean + torch.sqrt(posterior_var) * torch.randn_like(x)
        else:
            x = mean

    return x.clamp(min=0.0)


def _safe_retrieve(library, basin, q_emb, q_phi, top_k, tau, random=False,
                   query_window_len=365):
    device = q_emb.device
    B = q_emb.shape[0]
    c_ret = torch.zeros(B, _C_RET_DIM, device=device)
    if basin not in library.pools:
        return c_ret
    n = sum(int(library.c[s].shape[0]) for s in library.pools[basin] if s in library.c)
    if n == 0:
        return c_ret
    eff_k = min(int(top_k), n)
    c_ret, _, _ = library.retrieve(basin, q_emb, q_phi, eff_k, tau, random=random,
                                   query_window_len=query_window_len)
    return c_ret


# --------------------------------------------------------------------------- #
# 测试数据
# --------------------------------------------------------------------------- #
def prepare_test_basins(cfg, time_step, batch_size):
    camels_path = Path(cfg.data.camels_path)
    basin_list = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    path_attribute = camels_path / "camels_attributes"
    normal_attribute = get_normal_attribute(basin_list, path_attribute)
    mean_std_values = get_mean_std_values(dict(cfg.data.date_ranges))
    ms = mean_std_values["daymet"]["prcp(mm/day)"]
    prcp_mean, prcp_std = ms["mean"], ms["std"]

    thresholds = json.load(open(Path(cfg.data.out_dir) / "basin_thresholds.json", encoding="utf-8"))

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

        X = np.array(create_X(forcing, time_step))
        Y = np.array(create_Y(discharge, time_step))
        neg_idx = np.where(Y < 0)[0]
        nan_idx = np.where(np.isnan(Y))[0]
        drop = np.unique(np.concatenate([neg_idx, nan_idx]))
        if len(drop) > 0:
            X = np.delete(X, drop, axis=0)
            Y = np.delete(Y, drop, axis=0)
        if len(Y) == 0:
            continue

        loader = torch.utils.data.DataLoader(TimeseriesDataset(X, Y), batch_size=batch_size,
                                            shuffle=False, drop_last=False)
        static = torch.tensor(load_attribute(basin, normal_attribute), dtype=torch.float32)

        th = thresholds.get(basin, {})
        q_rain90 = th.get("q_rain90", float("nan"))
        q_dis95 = th.get("q_dis95", float("nan"))
        std_threshold = (q_rain90 - prcp_mean) / prcp_std if np.isfinite(q_rain90) else float("inf")
        q_dis95 = q_dis95 if np.isfinite(q_dis95) else float("inf")

        records.append({
            "basin": basin, "loader": loader, "static": static,
            "std_threshold": float(std_threshold), "q_dis95": float(q_dis95),
        })
    return records


# --------------------------------------------------------------------------- #
# 变体检索库
# --------------------------------------------------------------------------- #
def build_variant_library(library, mode):
    """构造消融用的检索库变体（返回新 RetrievalLibrary）。"""
    basins = list(library.c.keys())
    all_basins = list(library.c.keys())
    if mode in ("global", "random_global"):
        pools = {b: all_basins for b in basins}
    elif mode == "self":
        pools = {b: [b] for b in basins}
    elif mode == "no_phi":
        # 复用原库，但将候选键重建为无 φ 版本（query 侧在评估时置 φ=0）
        lib2 = RetrievalLibrary(dict(library.pools))
        for b in basins:
            lib2.add_basin(b, library.c[b], torch.zeros_like(library.phi[b]), library.meta[b])
        return lib2
    elif mode == "leave_out":
        lib2 = RetrievalLibrary(dict(library.pools))
        for b in basins:
            peaks = np.array([m.get("peak_value", 0.0) for m in library.meta[b]])
            order = np.argsort(-peaks)
            keep = order[2:] if len(order) > 2 else np.array([], dtype=np.int64)
            if len(keep) == 0:
                lib2.add_basin(b, torch.zeros(1, _C_RET_DIM), torch.zeros(1), [])
            else:
                lib2.add_basin(b, library.c[b][keep], library.phi[b][keep],
                               [library.meta[b][i] for i in keep])
        return lib2
    else:  # main / random
        pools = dict(library.pools)
    if mode in ("global", "self", "random_global"):
        # 必须把事件嵌入灌进新库，否则候选池为空、c_ret 恒为 0
        lib2 = RetrievalLibrary(pools)
        for b in basins:
            lib2.add_basin(b, library.c[b], library.phi[b], library.meta[b])
        return lib2
    return library


# --------------------------------------------------------------------------- #
# 单流域评估
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_basin(model, library, rec, cfg, k, tau, mode, device):
    basin = rec["basin"]
    obs_list, pred_blocks = [], []
    sampling_steps = int(cfg.evaluate.sampling_steps)
    num_samples = int(cfg.evaluate.num_samples)
    n_steps = int(cfg.train.n_steps)
    use_phi = (mode != "no_phi")

    for X, Y in rec["loader"]:
        X = X.to(device)
        B = X.shape[0]
        xs = rec["static"].to(device).unsqueeze(0).expand(B, -1)

        xd_emb, xs_emb = model.encode(X, xs)
        q_emb = torch.cat([xd_emb, xs_emb], dim=1)
        if use_phi:
            q_phi = (X[:, :, 0] > rec["std_threshold"]).sum(dim=1).float().unsqueeze(1)
        else:
            q_phi = torch.zeros(B, 1, device=device)

        c_ret = _safe_retrieve(library, basin, q_emb, q_phi, k, tau,
                               random=(mode in ("random", "random_global")))

        def predict_fn(x, t_norm, _xd_emb=xd_emb, _xs_emb=xs_emb, _c_ret=c_ret):
            t_emb = model.time_embedding(torch.full((x.shape[0],), t_norm, device=device))
            return model.decode(x, t_emb, _xd_emb, _xs_emb, _c_ret)

        per_batch = []
        for _ in range(num_samples):
            x = ddim_sample(predict_fn, B, n_steps, sampling_steps, device, out_dim=1)
            per_batch.append(x.cpu().numpy().flatten())
        pred_blocks.append(np.array(per_batch).T)  # [B, num_samples]
        obs_list.append(Y.numpy().flatten())

    obs = np.concatenate(obs_list)
    preds = np.concatenate(pred_blocks, axis=0)  # [N, num_samples]
    return obs, preds


@torch.no_grad()
def evaluate_basin_drum_base(model, rec, cfg, device):
    """DRUM 基线（原始 EpsModel，无 c_ret）。"""
    obs_list, pred_blocks = [], []
    sampling_steps = int(cfg.evaluate.sampling_steps)
    num_samples = int(cfg.evaluate.num_samples)
    n_steps = int(cfg.train.n_steps)

    for X, Y in rec["loader"]:
        X = X.to(device)
        B = X.shape[0]
        xs = rec["static"].to(device).unsqueeze(0).expand(B, -1)

        def predict_fn(x, t_norm, _X=X, _xs=xs):
            return model(x, torch.full((x.shape[0],), t_norm, device=device), _X, _xs)

        per_batch = []
        for _ in range(num_samples):
            x = ddim_sample(predict_fn, B, n_steps, sampling_steps, device, out_dim=1)
            per_batch.append(x.cpu().numpy().flatten())
        pred_blocks.append(np.array(per_batch).T)
        obs_list.append(Y.numpy().flatten())

    return np.concatenate(obs_list), np.concatenate(pred_blocks, axis=0)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="RAG-DRUM 尾部评估与消融")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--library_path", type=str, default=None)
    ap.add_argument("--ckpt", type=str, required=True, help="RAG checkpoint（.pt）")
    ap.add_argument("--drum_ckpt", type=str, default=None, help="DRUM 基线 EpsModel checkpoint")
    ap.add_argument("--mode", type=str, default="main",
                    choices=["main", "random", "global", "self", "no_phi",
                             "leave_out", "k_grid", "drum_base", "random_global"])
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--num_samples", type=int, default=None)
    ap.add_argument("--sampling_steps", type=int, default=None)
    ap.add_argument("--result_dir", type=str, default="rag_results")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（保证 DDIM 采样可复现）")
    args = ap.parse_args()

    # 固定随机种子：DDIM 起始噪声与随机检索采样都依赖随机数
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
    batch_size = args.batch_size or int(cfg.train.batch_size)
    tau = args.tau if args.tau is not None else float(cfg.retrieval.tau)
    k = args.k if args.k is not None else int(cfg.retrieval.top_k)
    if args.num_samples:
        cfg.evaluate.num_samples = args.num_samples
    if args.sampling_steps:
        cfg.evaluate.sampling_steps = args.sampling_steps
    os.makedirs(args.result_dir, exist_ok=True)

    records = prepare_test_basins(cfg, time_step, batch_size)
    if args.limit:
        records = records[: args.limit]
    print(f"Prepared {len(records)} test basins")

    if args.mode == "drum_base":
        model = EpsModel(input_size=cfg.model_a.input_size, static_attr_len=cfg.model_a.static_attr_len,
                         hidden_size=cfg.model_a.hidden_size, emb_dim=cfg.model_a.emb_dim).to(device)
        sd = torch.load(args.drum_ckpt, map_location=device)
        model.load_state_dict(sd)
        model.eval()
        rows = []
        for rec in tqdm(records, desc="DRUM baseline"):
            obs, preds = evaluate_basin_drum_base(model, rec, cfg, device)
            rows.append({"basin": rec["basin"], **tail_metrics(obs, preds, rec["q_dis95"])})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.result_dir, "tail_drum_base.csv"), index=False)
        print(df.describe().to_string())
        return

    # RAG 评估
    model = EpsModel_RAG(input_size=cfg.model_a.input_size, static_attr_len=cfg.model_a.static_attr_len,
                         hidden_size=cfg.model_a.hidden_size, emb_dim=cfg.model_a.emb_dim,
                         c_ret_dim=cfg.model_a.c_ret_dim, reduced_dim=cfg.model_a.reduced_dim).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    lib_path = args.library_path or os.path.join(args.out_dir, "retrieval_library.pt")
    base_library = load_library(lib_path)

    if args.mode == "k_grid":
        k_rows = []
        for kk in cfg.ablations.k_grid:
            rows = []
            for rec in tqdm(records, desc=f"k={kk}"):
                obs, preds = evaluate_basin(model, base_library, rec, cfg, kk, tau, "main", device)
                rows.append({"basin": rec["basin"], **tail_metrics(obs, preds, rec["q_dis95"])})
            agg = pd.DataFrame(rows)
            out = {"k": int(kk), "crps_mean": float(agg["crps_mean"].mean()),
                   "crps_median": float(agg["crps_median"].mean()),
                   "rel_err_median": float(agg["rel_err_median"].mean()),
                   "rel_err_q90": float(agg["rel_err_q90"].mean()),
                   "n_tail": int(agg["n_tail"].sum())}
            print(f"k={kk}: {out}")
            k_rows.append(out)
        kdf = pd.DataFrame(k_rows)
        kdf.to_csv(os.path.join(args.result_dir, "tail_crps_k_grid.csv"), index=False)
        print(kdf.to_string(index=False))
        return

    library = build_variant_library(base_library, args.mode)
    rows = []
    for rec in tqdm(records, desc=f"mode={args.mode}"):
        obs, preds = evaluate_basin(model, library, rec, cfg, k, tau, args.mode, device)
        rows.append({"basin": rec["basin"], **tail_metrics(obs, preds, rec["q_dis95"])})

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.result_dir, f"tail_{args.mode}.csv")
    df.to_csv(out_csv, index=False)
    summary = {
        "mode": args.mode, "k": k, "tau": tau, "seed": args.seed,
        "n_tail_total": int(df["n_tail"].sum()),
        "crps_mean": float(df["crps_mean"].mean()),
        "rel_err_median": float(df["rel_err_median"].mean()),
        "rel_err_q90": float(df["rel_err_q90"].mean()),
        "coverage_90": float(df["coverage_90"].mean()),
        "coverage_95": float(df["coverage_95"].mean()),
    }
    with open(os.path.join(args.result_dir, f"summary_{args.mode}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    print(df.describe().to_string())


if __name__ == "__main__":
    main()