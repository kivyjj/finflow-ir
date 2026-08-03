import torch
import torch.nn as nn
from config import config

class IndependentContextAggregator(nn.Module):
    """
    消融实验 Variant (1): w/o Dependency Preservation
    彻底切断静态与时序之间的 Cross-Attention 交互，采用独立的 Pooling 操作。
    自动将特征维度自适应投影为 config.hidden_dim (512 维)。
    """
    def __init__(self):
        super().__init__()
        self.hidden_dim = config.hidden_dim
        # 动态延迟初始化投影层 (自适应捕获输入维度)
        self.proj_tab = None
        self.proj_seq = None

    def forward(self, h0, z_tab, z_seq, seq_padding_mask=None):
        B = z_tab.shape[0]
        device = z_tab.device

        # 1. 静态表格独立均值池化 [B, 256]
        c_tab_raw = z_tab.mean(dim=1)
        if c_tab_raw.dim() == 3:
            c_tab_raw = c_tab_raw.squeeze(1)

        # 🚀 首次前向传播时自动绑定正确维度 (256 -> 512)
        if self.proj_tab is None:
            in_dim_tab = c_tab_raw.shape[-1]
            self.proj_tab = nn.Linear(in_dim_tab, self.hidden_dim).to(device)

        c_tab = self.proj_tab(c_tab_raw)  # 完美输出 [B, 512]

        # 2. 动态时序独立均值池化 [B, 256]
        if seq_padding_mask is not None:
            mask_2d = seq_padding_mask.view(B, z_seq.shape[1])  # [B, L]
            mask_3d = mask_2d.unsqueeze(-1).float()            # [B, L, 1]
            c_seq_raw = (z_seq * mask_3d).sum(dim=1) / mask_3d.sum(dim=1).clamp(min=1.0)
        else:
            c_seq_raw = z_seq.mean(dim=1)

        if c_seq_raw.dim() == 3:
            c_seq_raw = c_seq_raw.squeeze(1)

        # 🚀 首次前向传播时自动绑定正确维度 (256 -> 512)
        if self.proj_seq is None:
            in_dim_seq = c_seq_raw.shape[-1]
            self.proj_seq = nn.Linear(in_dim_seq, self.hidden_dim).to(device)

        c_seq = self.proj_seq(c_seq_raw)  # 完美输出 [B, 512]

        return c_tab, c_seq
