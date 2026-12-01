"""实验二：本流域检索库（参考 = 洪峰后 7 天径流序列）。

与实验一（retrieval_b.py）的关键差异：
  实验一参考为洪峰前后 31 天窗口（31 个 token），与单日预测目标时间尺度不对齐；
  实验二参考改为"洪峰日 P 之后 7 天径流序列 dis[P:P+7]"，直接对应 1~7 天预见期预测目标，
  使检索通道提供的参考内容与预测目标一致，避免 MSE 训练目标系统性压灭检索通道。

检索键：
  与实验一一致，用 7 天径流形态键（峰值/涨速/退速/洪量，DIS_KEY_DIM=4）做余弦相似度排序。
  Query 端无未来径流，形态键由模型内可训练投影 q_dis_proj 从
  （历史上下文编码 + 7 天降水预报编码）预测。

正确性约束（无未来泄漏）：
  预测发布时刻 T，某洪峰日 P 的参考窗口为 [P, P+6]，只有当 P+6 <= T 时才允许作为候选，
  即参考序列完全落在过去，不包含目标样本自身未来径流。
"""
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional

from codes.retrieval_b import DIS_KEY_DIM, compute_discharge_shape, l2_normalize

# 洪峰后参考窗口长度（天）
REF_LEN = 7


class RetrievalLibraryB2:
    """实验二静态检索库（本流域，参考=洪峰后 7 天径流）。

    attributes:
        dis      : {basin: Tensor[n_events, 7]}  洪峰后 7 天径流轨迹（标准化，Value 参照）
        dis_key  : {basin: Tensor[n_events, 4]}  7 天径流形态键（检索排序）
        meta     : {basin: List[dict]}           事件元数据（peak_date/peak_value）
    """

    def __init__(self):
        self.dis: Dict[str, torch.Tensor] = {}
        self.dis_key: Dict[str, torch.Tensor] = {}
        self.meta: Dict[str, List[dict]] = {}

    def add_basin(self, basin: str, dis: torch.Tensor, meta: List[dict],
                  dis_key: Optional[torch.Tensor] = None):
        self.dis[basin] = dis.float()
        if dis_key is None:
            dis_key = compute_discharge_shape(dis.float())
        self.dis_key[basin] = dis_key.float()
        self.meta[basin] = meta

    def _valid_mask(self, basin: str, target_dates, device) -> Optional[torch.Tensor]:
        """返回 [B, n] bool，True 表示该事件对对应样本有效（参考窗口完全在过去）。

        有效条件：peak_date + 6 <= target_date（参考 [P, P+6] 完全 <= 发布时刻 T）。
        target_dates=None 时返回 None（测试期库内事件全在训练期，天然无泄漏）。
        """
        if target_dates is None:
            return None
        metas = self.meta[basin]
        n = self.dis[basin].shape[0]
        targets = np.asarray(target_dates, dtype="datetime64[D]")
        B = len(targets)
        if len(metas) == n and n > 0:
            peaks = np.asarray([m["peak_date"] for m in metas], dtype="datetime64[D]")
            ref_ends = peaks + np.timedelta64(REF_LEN - 1, "D")     # [P, P+6]
            valid = ref_ends[None, :] <= targets[:, None]           # [B, n]
            return torch.as_tensor(valid, dtype=torch.bool, device=device)
        elif n == 0:
            return torch.zeros(B, 0, dtype=torch.bool, device=device)
        else:
            raise ValueError(f"basin {basin}: 事件元数据与检索库数量不一致")

    def _empty(self, q_dis, device):
        B = q_dis.shape[0]
        return torch.zeros(B, REF_LEN, device=device)

    def soft_retrieve(self, basin: str, q_dis: torch.Tensor,
                      target_dates=None, tau: float = 1.0) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """软检索：有效事件 softmax 加权，得到加权混合的 7 天径流参考（可微）。

        q_dis: [B, DIS_KEY_DIM]（模型预测的 7 天径流形态键）
        target_dates: 训练样本发布时刻，用于排除参考窗口未完全过去的事件。

        返回 (history_dis [B,7], history_mask None)。
        训练与测试均用本方法（全程软加权，消除训练-测试形态不一致）。
        """
        if basin not in self.dis:
            return self._empty(q_dis, q_dis.device), None

        dis = self.dis[basin].to(q_dis.device)          # [n,7]
        dk = self.dis_key[basin].to(q_dis.device)       # [n,4]
        n = dis.shape[0]
        if n == 0:
            return self._empty(q_dis, q_dis.device), None

        qn = l2_normalize(q_dis, dim=-1)                # [B,4]
        key_full = l2_normalize(dk, dim=-1)             # [n,4]
        scores = qn @ key_full.T / tau                  # [B,n]

        valid = self._valid_mask(basin, target_dates, q_dis.device)
        empty_rows = None
        if valid is not None:
            scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
            # 无任何有效事件的样本（训练期早期，库内完整洪峰尚未攒出）：
            # 参考必须置零，而不是 softmax 均匀回退到全库均值——后者会把
            # 训练后期才发生的洪水内容泄漏进早期样本。
            empty_rows = ~valid.any(dim=1)              # [B]

        w = torch.softmax(scores, dim=-1)               # [B,n]
        history_dis = torch.einsum("bn,nt->bt", w, dis)  # [B,7]
        if empty_rows is not None and empty_rows.any():
            history_dis = history_dis.clone()
            history_dis[empty_rows] = 0.0
        return history_dis, None

    def sample_retrieve(self, basin: str, q_dis: torch.Tensor, n_groups: int,
                        group_k: int = 3, tau: float = 1.0,
                        target_dates=None) -> Tuple[torch.Tensor, None]:
        """采样期检索多样化：按 soft_retrieve 同口径的 softmax 权重，对每个样本
        独立有放回抽 n_groups 组参考，每组 group_k 个事件均匀混合。

        期望意义与 soft_retrieve 完全一致（E[组参考] = w 加权混合 = 训练期注入），
        组间方差即为集合所需的 spread——把"确定性的均值注入"换成"同分布的
        蒙特卡洛注入"，不引入训练-测试口径不一致，仅用于采样阶段。

        返回 (group_dis [B, n_groups, 7], None)；空库返回全零（与 soft_retrieve 一致）。
        """
        B = q_dis.shape[0]
        if basin not in self.dis:
            return torch.zeros(B, n_groups, REF_LEN, device=q_dis.device), None

        dis = self.dis[basin].to(q_dis.device)          # [n,7]
        n = dis.shape[0]
        if n == 0:
            return torch.zeros(B, n_groups, REF_LEN, device=q_dis.device), None

        qn = l2_normalize(q_dis, dim=-1)                # [B,4]
        key_full = l2_normalize(self.dis_key[basin].to(q_dis.device), dim=-1)
        scores = qn @ key_full.T / tau                  # [B,n]

        valid = self._valid_mask(basin, target_dates, q_dis.device)
        if valid is not None:
            scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)

        w = torch.softmax(scores, dim=-1)               # [B,n]
        idx = torch.multinomial(w, n_groups * group_k, replacement=True)
        picked = dis[idx.view(B, n_groups, group_k)]    # [B,G,k,7]
        group_dis = picked.mean(dim=2)                  # [B,G,7]
        return group_dis, None
