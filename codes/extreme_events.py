"""阶段一 (1.1)：极端洪水事件的 POT 提取与多变量片段构建。

流程（对单个流域）：
  1. 加载逐日径流 (mm/day) 与 daymet 强迫（降雨、最高/最低温）。
  2. 以 Q95（稀疏流域放宽至 Q90）作为峰值超阈值 (POT) 阈值。
  3. 去聚类后识别独立洪峰，以洪峰日为锚点截取 [peak-15, peak+15] 共 31 天的
     多变量片段（径流、降雨、温度三类）。
  4. 返回事件索引列表与各流域统计量（径流 Q95/Q90、降雨 Q90），供候选池、
     检索库预计算与 φ_ext 使用。

产物（写入 out_dir）：
  - events.json            : [{basin, peak_date, peak_index, n_exceed, n_events_after_decluster}]
  - basin_thresholds.json  : {basin: {q_discharge95, q_discharge90, q_rain90, n_events}}
  - event_count_report.csv : 各流域事件数量（论文汇报用）
"""
import json
import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 与 load_discharge 保持一致的 cfs -> mm/day 归一化常数（详见 codes/load_discharge.py）
_DISCHARGE_SCALE = 28316846.592 * 86400


def _find_file(directory: Path, basin: str, suffix: str) -> Path:
    """在 directory 下递归查找以 basin 开头、以 suffix 结尾的文件。"""
    files = list(directory.glob(f"**/{basin}*{suffix}"))
    if not files:
        raise FileNotFoundError(f"No file for basin {basin} with suffix {suffix} in {directory}")
    return files[0]


def _read_area_from_forcing(forcing_file: Path) -> float:
    """读取 daymet 强迫文件第 3 行的流域面积（原始整数，单位 m^2）。"""
    with open(forcing_file, "r") as fp:
        fp.readline()
        fp.readline()
        area = int(fp.readline().strip())
    return area


def load_basin_daily(camels_path: Path, basin: str) -> pd.DataFrame:
    """加载单流域逐日数据，返回以日期为索引、列对齐的 DataFrame。

    返回列：
      runoff    : 径流 (mm/day)
      rainfall  : daymet 降雨 (mm/day)
      tmax/tmin : daymet 温度 (C)
    """
    discharge_file = _find_file(camels_path / "usgs_streamflow", basin, "_streamflow_qc.txt")
    forcing_file = _find_file(camels_path / "basin_mean_forcing" / "daymet", basin, "_forcing_leap.txt")

    area = _read_area_from_forcing(forcing_file)

    # 径流
    dis_cols = ["basin", "year", "mnth", "day", "qobs", "flag"]
    dis = pd.read_csv(discharge_file, sep=r"\s+", header=None, names=dis_cols)
    dis["date"] = pd.to_datetime(dict(year=dis["year"], month=dis["mnth"], day=dis["day"]))
    dis = dis.set_index("date")
    dis["runoff"] = _DISCHARGE_SCALE * dis["qobs"].astype(np.float32) / (area * 10 ** 6)

    # 强迫
    for_cols = ["Year", "Mnth", "Day", "Hr", "dayl(s)", "prcp(mm/day)", "srad(W/m2)",
                "swe(mm)", "tmax(C)", "tmin(C)", "vp(Pa)"]
    forc = pd.read_csv(forcing_file, sep=r"\s+", header=3, names=for_cols)
    forc["date"] = pd.to_datetime(dict(year=forc["Year"], month=forc["Mnth"], day=forc["Day"]))
    forc = forc.set_index("date")

    common = dis.index.intersection(forc.index)
    df = pd.DataFrame({
        "runoff": dis.loc[common, "runoff"].values,
        "rainfall": forc.loc[common, "prcp(mm/day)"].values.astype(np.float32),
        "tmax": forc.loc[common, "tmax(C)"].values.astype(np.float32),
        "tmin": forc.loc[common, "tmin(C)"].values.astype(np.float32),
    }, index=common)
    df["temperature"] = (df["tmax"] + df["tmin"]) / 2.0
    return df


def _decluster_peaks(exceed_idx: np.ndarray, runoff: np.ndarray, min_sep: int) -> np.ndarray:
    """对超过阈值的索引做去聚类，返回独立洪峰的全局索引（按径流降序贪心选取）。"""
    peaks = []
    for i in exceed_idx:
        # 局部极大值：相邻的超过阈值天数中，取窗口内的最大值作为峰
        if runoff[i] >= np.max(runoff[max(0, i - 1): i + 2]):
            peaks.append(i)
    peaks = np.array(peaks) if peaks else np.array([], dtype=np.int64)
    if peaks.size == 0:
        return peaks

    # 按峰值流量降序贪心去聚类，保证任意两个选中峰至少相距 min_sep 天
    order = peaks[np.argsort(-runoff[peaks])]
    selected = []
    for p in order:
        if all(abs(p - s) >= min_sep for s in selected):
            selected.append(int(p))
    return np.array(sorted(selected), dtype=np.int64)


def extract_basin_events(
        camels_path: Path,
        basin: str,
        start_date: Optional[pd.Timestamp] = None,
        end_date: Optional[pd.Timestamp] = None,
        default_quantile: float = 0.95,
        sparse_quantile: float = 0.90,
        sparse_min_events: int = 5,
        pre_days: int = 15,
        post_days: int = 15,
        decluster_days: int = 15,
) -> Dict:
    """对单个流域执行 POT 提取，返回事件信息与流域统计。

    返回 dict 键：
      events   : [{basin, peak_date, peak_index}]  （peak_index 为该流域全序列的全局索引）
      q_dis95  : 径流 Q95
      q_dis90  : 径流 Q90
      q_rain90 : 降雨 Q90
      n_raw_exceed : 超过原始阈值的总天数
    """
    df = load_basin_daily(camels_path, basin)
    if start_date is not None:
        df = df[df.index >= start_date]
    if end_date is not None:
        df = df[df.index <= end_date]
    if len(df) == 0:
        return {"events": [], "q_dis95": float("nan"), "q_dis90": float("nan"),
                "q_rain90": float("nan"), "n_raw_exceed": 0, "n_days": 0}

    runoff = df["runoff"].values
    rainy = df["rainfall"].values

    q_dis95 = float(np.nanquantile(runoff, default_quantile))
    q_dis90 = float(np.nanquantile(runoff, sparse_quantile))
    q_rain90 = float(np.nanquantile(rainy, sparse_quantile))

    # 阈值选择：稀疏流域放宽到 Q90
    n_exceed_default = int(np.sum(runoff > q_dis95))
    if n_exceed_default < sparse_min_events:
        threshold = q_dis90
        used_quantile = sparse_quantile
    else:
        threshold = q_dis95
        used_quantile = default_quantile

    exceed_idx = np.where(runoff > threshold)[0]
    peaks = _decluster_peaks(exceed_idx, runoff, decluster_days)

    dates = df.index
    events = []
    for p in peaks:
        lo, hi = p - pre_days, p + post_days
        if lo < 0 or hi >= len(runoff):
            continue
        events.append({
            "basin": basin,
            "peak_date": str(dates[p].date()),
            "peak_index": int(p),
            "start_index": int(lo),
            "end_index": int(hi),
            "peak_value": float(runoff[p]),
        })

    return {
        "events": events,
        "q_dis95": q_dis95,
        "q_dis90": q_dis90,
        "q_rain90": q_rain90,
        "used_quantile": used_quantile,
        "n_raw_exceed": int(n_exceed_default),
        "n_events": len(events),
        "n_days": int(len(runoff)),
    }


def extract_all_events(camels_path: Path, basin_list: List[str], out_dir: Path,
                       start_date=None, end_date=None, cfg=None) -> None:
    """对全部流域执行 POT 提取，保存事件索引与统计，并打印事件数量报告。

    cfg: 可选，配置对象（含 extreme_events 段）；None 时使用默认参数。
    """
    os.makedirs(out_dir, exist_ok=True)

    pre_days = post_days = 15
    default_q, sparse_q, sparse_min, decluster = 0.95, 0.90, 5, 15
    if cfg is not None:
        ee = cfg.extreme_events
        pre_days = int(ee.get("pre_days", 15))
        post_days = int(ee.get("post_days", 15))
        default_q = float(ee.get("default_quantile", 0.95))
        sparse_q = float(ee.get("sparse_quantile", 0.90))
        sparse_min = int(ee.get("sparse_min_events", 5))
        decluster = int(ee.get("decluster_days", 15))

    all_events = []
    thresholds = {}
    report = []
    for basin in basin_list:
        try:
            res = extract_basin_events(
                camels_path, basin, start_date=start_date, end_date=end_date,
                default_quantile=default_q, sparse_quantile=sparse_q,
                sparse_min_events=sparse_min, pre_days=pre_days, post_days=post_days,
                decluster_days=decluster)
        except FileNotFoundError as e:
            print(f"[skip] {basin}: {e}")
            continue

        thresholds[basin] = {
            "q_dis95": res["q_dis95"], "q_dis90": res["q_dis90"],
            "q_rain90": res["q_rain90"], "n_events": res["n_events"],
        }
        for ev in res["events"]:
            all_events.append(ev)
        report.append({"basin": basin, "n_events": res["n_events"],
                       "n_raw_exceed": res["n_raw_exceed"],
                       "used_quantile": res.get("used_quantile", default_q)})

    with open(out_dir / "events.json", "w", encoding="utf-8") as f:
        json.dump(all_events, f, indent=1)
    with open(out_dir / "basin_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=1)

    df_report = pd.DataFrame(report)
    df_report.to_csv(out_dir / "event_count_report.csv", index=False)

    n_events = df_report["n_events"].astype(float)
    print(f"Flow basins processed: {len(report)}")
    print(f"Total extreme events extracted: {int(n_events.sum())}")
    print(f"Events per basin — median={n_events.median():.1f}, "
          f"min={n_events.min()}, max={n_events.max()}")
    print(f"Basins with 0 events: {int((df_report['n_events'] == 0).sum())}")


if __name__ == "__main__":
    import argparse
    from codes.rag_config import load_config

    ap = argparse.ArgumentParser(description="POT extreme event extraction")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="rag_data")
    ap.add_argument("--limit", type=int, default=None, help="仅处理前 N 个流域（冒烟测试用）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    basins = np.loadtxt(cfg.data.basin_list, dtype=str, encoding="utf-8").tolist()
    if args.limit:
        basins = basins[: args.limit]

    dr = cfg.data.date_ranges
    start = pd.Timestamp(dr.train_start[:10])
    end = pd.Timestamp(dr.train_end[:10])

    extract_all_events(Path(cfg.data.camels_path), basins, Path(args.out_dir),
                       start_date=start, end_date=end, cfg=cfg)