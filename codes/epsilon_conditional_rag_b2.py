"""实验二：1~7 天预见期检索增强条件模型 EpsModel_RAG_B2。

在实验一 EpsModel_RAG_B 基础上做三处改动：
  1. future_step=7：fc 末层输出 7 维（1~7 天预见期径流序列）；
  2. 新增 forecast 分支：7 天降水预报 [B,7] 经 forecast_embedding 编码为 f_emb [B,128]，
     拼入 decoder 输入（decoder_in 从 513 -> 647），历史强迫编码器完全不变；
  3. 检索参考从"31 天窗口"改为"洪峰后 7 天径流序列"（decode 的 history_dis 为 7 天轨迹）。

编码器（time_embedding/static_mlp/forcing_embedding）与预训练 DRUM 结构完全一致，
可从实验一预训练权重复制初始化；decoder/forecast/cross_attn/dis_proj/q_dis_proj 重新训练。
"""
import torch
import torch.nn as nn

from codes.time_embedding import TimeEmbedding
from codes.forcing_embedding import ForcingEmbedding
from codes.mlp_conditional import MLP
from codes.cross_attention import MultiHeadCrossAttention
from codes.retrieval_b import DIS_KEY_DIM


class EpsModel_RAG_B2(nn.Module):
    def __init__(self, input_size=15, static_attr_len=27, hidden_size=256, emb_dim=128,
                 future_step=7, forecast_step=7, forecast_emb_dim=128,
                 num_layers=1, n_heads=8):
        super().__init__()

        self.hidden_size = hidden_size
        self.emb_dim = emb_dim
        self.future_step = future_step
        self.forecast_step = forecast_step
        self.forecast_emb_dim = forecast_emb_dim
        self.num_layers = num_layers
        self.n_heads = n_heads

        # ---- 编码器（冻结，结构同预训练 DRUM）----
        self.time_embedding = TimeEmbedding(emb_dim)
        self.static_mlp = nn.Sequential(
            nn.Linear(static_attr_len, 64),
            nn.GELU(),
            nn.Linear(64, 128)
        )
        self.forcing_embedding = ForcingEmbedding(input_size + 128, hidden_size, num_layers)

        # ---- 预报分支（新，可训练）：7 天降水预报 -> f_emb [B, forecast_emb_dim] ----
        self.forecast_embedding = nn.Sequential(
            nn.Linear(forecast_step, forecast_emb_dim),
            nn.GELU(),
            nn.Linear(forecast_emb_dim, forecast_emb_dim)
        )

        # ---- 解码器（新，可训练）：decoder_in = future_step + emb_dim + hidden + 128 + forecast_emb_dim ----
        decoder_in = future_step + emb_dim + hidden_size + 128 + forecast_emb_dim  # 647
        self.decoder_in = decoder_in

        self.mlp = MLP(decoder_in, hidden_size, emb_dim=emb_dim, xs_dim=128)

        self.decoder_lstm = nn.LSTM(
            input_size=decoder_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bias=True
        )

        self.fc = nn.Sequential(
            nn.Linear(self.hidden_size * 2, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, hidden_size // 8),
            nn.GELU(),
            nn.Linear(hidden_size // 8, self.future_step)
        )

        # ---- 方案B 核心：交叉注意力（新，可训练）----
        self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, n_heads=n_heads)
        # 径流轨迹投影：把参考径流 [B,N,1] 投影到隐藏空间 [B,N,256]（Value 内容 = 洪峰后 7 天形态）
        self.dis_proj = nn.Linear(1, hidden_size)
        # 检索查询端的径流形态键投影：从（历史上下文编码 + 预报编码）预测 7 天径流形态键 [B,4]
        self.q_dis_proj = nn.Linear(hidden_size + forecast_emb_dim, DIS_KEY_DIM)

        self._init_weights()

    def _init_weights(self):
        for name, param in self.decoder_lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
                if 'bias_ih' in name:
                    param.data[self.hidden_size:2 * self.hidden_size].fill_(1.0)

    def encode(self, xd, xs):
        """历史强迫编码（同实验一），返回 (xd_emb [B,256], xs_emb [B,128])。"""
        batch_size, seq_len, _ = xd.size()
        xs_emb = self.static_mlp(xs)
        xs_emb_expanded = xs_emb.unsqueeze(1).expand(batch_size, seq_len, -1)
        xd_combined = torch.cat((xd, xs_emb_expanded), dim=2)
        xd_emb = self.forcing_embedding(xd_combined)
        return xd_emb, xs_emb

    def forecast_ctx(self, xd, xs, forecast):
        """检索查询上下文：历史强迫末段编码 [B,256] + 预报编码 [B,128] 拼接 -> [B,384]。"""
        q_emb, _ = self.encode(xd, xs)
        f_emb = self.forecast_embedding(forecast)
        return torch.cat([q_emb, f_emb], dim=1)

    def decode(self, xt, t_emb, xd_emb, xs_emb, forecast, history_dis=None,
               history_mask=None, return_attn=False):
        """解码器前向。xt [B,future_step]，forecast [B,forecast_step]。

        history_dis: [B, N] 参考径流（N=7 软检索，或 N=k*7 硬检索）或 None。
        history_mask: [B, N] 可选，False 表示无效参考 token。
        """
        batch_size = xt.size(0)
        f_emb = self.forecast_embedding(forecast)                          # [B,128]

        combined_emb = torch.cat((t_emb, xd_emb, xs_emb), dim=1)           # [B,512]（MLP 跳连不变）
        combined_input = torch.cat((xt, t_emb, xd_emb, xs_emb, f_emb), dim=1)  # [B,647]
        decoder_input = combined_input.unsqueeze(1)

        H = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(xt.device)
        C = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(xt.device)

        out, _ = self.decoder_lstm(decoder_input, (H, C))
        h = out.squeeze(1)                                                  # [B,256]

        attn = None
        if history_dis is not None and history_dis.numel() > 0:
            dis_flat = history_dis.reshape(batch_size, -1, 1)               # [B,N,1]
            hist_flat = self.dis_proj(dis_flat)                             # [B,N,256]
            if return_attn:
                att_out, attn = self.cross_attn(h, hist_flat, return_attn=True,
                                                history_mask=history_mask)
            else:
                att_out = self.cross_attn(h, hist_flat, history_mask=history_mask)
            h = h + att_out                                                  # 残差连接

        mlp_output = self.mlp(combined_input, combined_emb)
        combined_out = torch.cat((h, mlp_output), dim=1)
        out = self.fc(combined_out)

        if return_attn:
            return out, attn
        return out

    def forward(self, xt, t, xd, xs, forecast, history_dis=None, history_mask=None,
                return_attn=False):
        t_emb = self.time_embedding(t)
        xd_emb, xs_emb = self.encode(xd, xs)
        return self.decode(xt, t_emb, xd_emb, xs_emb, forecast,
                           history_dis, history_mask, return_attn=return_attn)


def load_rag_b2_from_pretrained(rag_b2: EpsModel_RAG_B2, state_dict: dict) -> EpsModel_RAG_B2:
    """从实验一预训练 EpsModel state_dict 初始化 EpsModel_RAG_B2 的编码器。

    仅复制结构完全一致的编码器参数（time_embedding/static_mlp/forcing_embedding）；
    decoder（维度已变）、forecast_embedding、cross_attn/dis_proj/q_dis_proj（新增）保持随机初始化。
    """
    sd = rag_b2.state_dict()
    encoder_prefixes = ("time_embedding.", "static_mlp.", "forcing_embedding.")
    for k, v in state_dict.items():
        if k.startswith(encoder_prefixes) and k in sd and sd[k].shape == v.shape:
            sd[k].copy_(v)
    rag_b2.load_state_dict(sd)
    return rag_b2


def freeze_encoder_b2(rag_b2: EpsModel_RAG_B2, freeze_mode: str = "encoder_only"):
    """实验二冻结策略。

    freeze_mode 取值：
      "encoder_only"   : 冻结编码器（time_embedding/static_mlp/forcing_embedding）；
                         decoder_lstm/mlp/fc/forecast_embedding/cross_attn/dis_proj/q_dis_proj 可训练。
                         【实验二推荐，因 decoder 维度已变需重训】
      "none"           : 全部可训练（不冻结）。
    """
    if freeze_mode == "encoder_only":
        freeze_prefixes = ("time_embedding.", "static_mlp.", "forcing_embedding.")
    elif freeze_mode == "none":
        freeze_prefixes = ()
    else:
        raise ValueError(f"unknown freeze_mode: {freeze_mode}")

    for name, p in rag_b2.named_parameters():
        p.requires_grad_(not name.startswith(freeze_prefixes))

    if freeze_mode == "encoder_only":
        for mod_name in ("time_embedding", "static_mlp", "forcing_embedding"):
            sub = getattr(rag_b2, mod_name, None)
            if sub is not None:
                sub.eval()
