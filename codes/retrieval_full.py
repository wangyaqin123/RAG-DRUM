"""RAG-B2-v2 全量检索库（RATD 式：库 = 整个训练期，每天一个条目）。

与 v1（retrieval_b2.py，仅洪峰事件库）的关键差异：
  - 库内容：训练期每天一个条目（普通日 + 洪水日全覆盖），库覆盖查询分布
  - key   : [过去31天标准化径流(31) + 未来7天标准化降雨预报(7)] L2 归一化，38 维
            key 含径流量级 → 普通日天然命中低流量条目、洪水日命中高流量条目，
            v1 的"普通日 23x 高估 / 极端日 0.21x 低估"量级错配自动消解
  - value : 条目发布日后 7 天真实径流（标准化），与预测目标 [T+1,T+7] 同口径
  - 泄漏控制：条目 i（发布日 date_i）对发布时刻 T 的样本有效 ⟺ date_i+7 <= T，
            即 value 窗口完全在过去——自检索（date_i = T）天然被排除；
            行级全无效 → 参考置零（防 softmax 均匀回退泄漏，同 v1 修复口径）

检索语义：找"过去一个月水情 + 未来一周降雨"最像的历史日子，
参考 = 那个日子之后真实发生的 7 天径流。
"""
import numpy as np
import torch
from typing import Dict, Optional, Tuple

# key 维度：31 天径流 + 7 天降雨预报
KEY_DIM = 38
# value 窗口长度（天）
VAL_LEN = 7
# key 的径流回看长度（天）
KEY_LOOKBACK = 31


def make_qkey(runoff_z31: np.ndarray, prcp_z7: np.ndarray) -> np.ndarray:
    """拼接检索 key。runoff_z31 [..,31] 标准化径流；prcp_z7 [..,7] 标准化降雨预报。
    训练端 / 评估端 / 建库端共用，保证 key 口径一致。"""
    assert runoff_z31.shape[-1] == KEY_LOOKBACK
    assert prcp_z7.shape[-1] == VAL_LEN
    return np.concatenate([runoff_z31, prcp_z7], axis=-1)


class RetrievalLibraryFull:
    """v2 全量库。attribute 与 v1 RetrievalLibraryB2 同构，便于评估端平移。"""

    def __init__(self):
        self.dis: Dict[str, torch.Tensor] = {}      # [n,7] value（标准化）
        self.keys: Dict[str, torch.Tensor] = {}    # [n,38] 已 L2 归一化
        self.dates: Dict[str, np.ndarray] = {}      # [n] datetime64[D] 条目发布日
        self.mean_std: Dict[str, Tuple[float, float]] = {}  # 反标准化用

    def add_basin(self, basin: str, dis: torch.Tensor, keys: torch.Tensor,
                  dates: np.ndarray, r_mean: float, r_std: float):
        assert dis.shape[0] == keys.shape[0] == len(dates)
        assert dis.shape[1] == VAL_LEN and keys.shape[1] == KEY_DIM
        self.dis[basin] = dis.float()
        # 入库前统一 L2 归一化（检索端 query 也归一化，余弦相似度）
        k = keys.float()
        self.keys[basin] = k / (k.norm(dim=1, keepdim=True) + 1e-8)
        self.dates[basin] = np.asarray(dates, dtype="datetime64[D]")
        self.mean_std[basin] = (float(r_mean), float(r_std))

    # ------------------------------------------------------------------
    def _valid_mask(self, basin: str, target_dates, device) -> Optional[torch.Tensor]:
        """[B,n] bool：条目发布日+7 <= 样本发布时刻（value 完全在过去）。
        target_dates=None（测试期，库全在训练期）→ None（全有效）。"""
        if target_dates is None:
            return None
        dates = self.dates[basin]
        n = len(dates)
        if n == 0:
            return torch.zeros(len(target_dates), 0, dtype=torch.bool, device=device)
        targets = np.asarray(target_dates, dtype="datetime64[D]")
        # 条目 value 窗口 [date_i+1, date_i+7]，须整体 <= T ⟺ date_i + 7 <= T
        val_ends = dates + np.timedelta64(VAL_LEN, "D")     # [n] date_i+7
        valid = targets[:, None] >= val_ends[None, :]        # [B,n]
        return torch.as_tensor(valid, dtype=torch.bool, device=device)

    def _empty(self, q_key, device):
        return torch.zeros(q_key.shape[0], VAL_LEN, device=device)

    def soft_retrieve_full(self, basin: str, q_key: torch.Tensor,
                           tau: float = 0.1, target_dates=None,
                           random: bool = False
                           ) -> Tuple[torch.Tensor, None]:
        """软检索（训练/测试同口径）。q_key [B,38] 未归一化。

        random=True：RATD Table-3 的 Random 内容对照——在同样通过泄漏掩码的
        有效条目中均匀随机抽 1 条作为参考（不再按相似度加权）。用于隔离
        "检索内容有价值" vs "只是多了参数/锚点"。

        返回 (history_dis [B,7], None)。空库 / 全无效行 → 全零参考。
        """
        if basin not in self.dis:
            return self._empty(q_key, q_key.device), None

        dis = self.dis[basin].to(q_key.device)          # [n,7]
        keys = self.keys[basin].to(q_key.device)       # [n,38]（已归一化）
        n = dis.shape[0]
        if n == 0:
            return self._empty(q_key, q_key.device), None

        valid = self._valid_mask(basin, target_dates, q_key.device)

        if random:
            B = q_key.shape[0]
            r = torch.rand(B, n, device=q_key.device)   # 与相似度无关的均匀随机
            if valid is not None:
                r = r.masked_fill(~valid, -1.0)
                empty_rows = ~valid.any(dim=1)
            else:
                empty_rows = None
            idx = r.argmax(dim=-1)                      # [B] 有效条目中的均匀随机一条
            history_dis = dis[idx]                      # [B,7]
            if empty_rows is not None and empty_rows.any():
                history_dis = history_dis.clone()
                history_dis[empty_rows] = 0.0
            return history_dis, None

        qn = q_key / (q_key.norm(dim=1, keepdim=True) + 1e-8)   # [B,38]
        scores = qn @ keys.T / tau                       # [B,n] 余弦相似度

        empty_rows = None
        if valid is not None:
            scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
            # 全无效行（发布时刻太早，库内尚无完整 value 窗口）：参考置零
            empty_rows = ~valid.any(dim=1)               # [B]

        w = torch.softmax(scores, dim=-1)                # [B,n]
        history_dis = torch.einsum("bn,nt->bt", w, dis)   # [B,7]
        if empty_rows is not None and empty_rows.any():
            history_dis = history_dis.clone()
            history_dis[empty_rows] = 0.0
        return history_dis, None
