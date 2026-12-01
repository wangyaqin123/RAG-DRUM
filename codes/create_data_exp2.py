"""实验二：1~7 天预见期的数据切窗工具。

与实验一（create_data.py 的 create_X / create_Y）的区别：
  实验一窗口最后一天为"今天"（0 天前导），标签为单日径流；
  实验二同样以窗口最后一天（i+time_step-1）为预报发布时刻"今天"，
  预测未来 7 天径流（1~7 天预见期），并额外产出未来 7 天降水预报。

约定（窗口起点 i，历史窗口长度 tw，预见期 f）：
  X   = forcing[i : i+tw]                   历史强迫 [tw, 15]
  X_f = forcing[i+tw : i+tw+f, prcp_col]    未来 f 天降水预报（真实降雨=Daymet prcp）[f]
  Y   = discharge[i+tw : i+tw+f]            未来 f 天径流真值 [f]

注意：本文件为实验二新增，不修改 create_data.py，实验一管线不受影响。
"""
import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Optional

from codes.create_data import create_X


def create_Y_seq(label: np.ndarray, tw: int, forecast_step: int) -> List[np.ndarray]:
    """未来 forecast_step 天径流标签。

    窗口 i 的"今天" = i+tw-1，标签 = label[i+tw : i+tw+forecast_step]（1~f 天预见期）。
    """
    Y = []
    L = len(label)
    for i in range(L - tw - forecast_step + 1):
        Y.append(label[i + tw: i + tw + forecast_step])
    return Y


def create_X_forecast(forcing: np.ndarray, tw: int, forecast_step: int,
                      prcp_col: int = 0) -> List[np.ndarray]:
    """未来 forecast_step 天降水预报（默认取 daymet prcp 列 = 列 0）。

    真实降雨阶段，预报 = Daymet 实测 prcp（已标准化，与历史强迫同一 mean/std）。
    """
    Xf = []
    L = len(forcing)
    for i in range(L - tw - forecast_step + 1):
        Xf.append(forcing[i + tw: i + tw + forecast_step, prcp_col])
    return Xf


class ForecastDataset(Dataset):
    """实验二数据集：每条样本为 (X [tw,15], X_f [f], Y [f][, target_date])。"""

    def __init__(self, x: List[np.ndarray], xf: List[np.ndarray], y: List[np.ndarray],
                 target_dates: Optional[List[str]] = None):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.xf = torch.tensor(xf, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.target_dates = target_dates
        self.len = self.x.shape[0]

    def __getitem__(self, idx: int):
        if self.target_dates is None:
            return self.x[idx], self.xf[idx], self.y[idx]
        return self.x[idx], self.xf[idx], self.y[idx], self.target_dates[idx]

    def __len__(self) -> int:
        return self.len
