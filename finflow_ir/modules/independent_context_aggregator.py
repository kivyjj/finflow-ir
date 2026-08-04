import torch
import torch.nn as nn
from config import config

class IndependentContextAggregator(nn.Module):
    """
    符合 PyTorch 官方标准规范的结构上下文打捞器
    在 __init__ 中显式定义线性投影矩阵: nn.Linear(config.latent_dim, config.hidden_dim)
    与论文公式 (1) 和 (2) 实现 100% 完美的线对线映射。
    """
    def __init__(self):
        super().__init__()
        # 显式定义投影矩阵: latent_dim (256) -> hidden_dim (512)
        self.proj_tab = nn.Linear(config.latent_dim, config.hidden_dim)
        self.proj_seq = nn.Linear(config.latent_dim, config.hidden_dim)

    def forward(self, h0, z_tab, z_seq, seq_padding_mask=None):
        """
        z_tab: [B, M_tab, latent_dim]  (例如: [64, 16, 256])
        z_seq: [B, L, latent_dim]      (例如: [64, 24, 256])
        """
        B = z_tab.shape[0]

        # 1. 静态表格均值池化 [B, latent_dim] -> 线性投影为 [B, hidden_dim]
        c_tab_raw = z_tab.mean(dim=1)      # [B, 256]
        c_tab = self.proj_tab(c_tab_raw)   # [B, 512] (对应论文公式 1 中的 W_s)

        # 2. 动态时序掩码感知池化 [B, latent_dim] -> 线性投影为 [B, hidden_dim]
        if seq_padding_mask is not None:
            mask_2d = seq_padding_mask.view(B, z_seq.shape[1])  # [B, L]
            mask_3d = mask_2d.unsqueeze(-1).float()            # [B, L, 1]
            c_seq_raw = (z_seq * mask_3d).sum(dim=1) / mask_3d.sum(dim=1).clamp(min=1.0) # [B, 256]
        else:
            c_seq_raw = z_seq.mean(dim=1)  # [B, 256]

        c_seq = self.proj_seq(c_seq_raw)  # [B, 512] (对应论文公式 2 中的 W_t)

        return c_tab, c_seq
