import torch
import torch.nn as nn
from config import config

class IndependentContextAggregator(nn.Module):
    """
    消融实验 Variant (1): w/o Dependency Preservation
    彻底切断静态与时序之间的 Cross-Attention 交互，采用独立的 Pooling 操作。
    100% 保证输出为 2 维张量 [B, hidden_dim]。
    """
    def __init__(self):
        super().__init__()
        hidden_dim = config.hidden_dim
        self.proj_tab = nn.Linear(hidden_dim, hidden_dim)
        self.proj_seq = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, h0, z_tab, z_seq, seq_padding_mask=None):
        """
        z_tab: [B, M_tab, hidden_dim]
        z_seq: [B, L, hidden_dim]
        """
        B = z_tab.shape[0]

        # 1. 静态表格独立均值池化 -> 强转 2D [B, hidden_dim]
        c_tab = z_tab.mean(dim=1)
        if c_tab.dim() == 3:
            c_tab = c_tab.squeeze(1)
        c_tab = self.proj_tab(c_tab)

        # 2. 动态时序独立均值池化 -> 强转 2D [B, hidden_dim]
        if seq_padding_mask is not None:
            mask_2d = seq_padding_mask.view(B, z_seq.shape[1])  # [B, L]
            mask_3d = mask_2d.unsqueeze(-1).float()            # [B, L, 1]
            c_seq = (z_seq * mask_3d).sum(dim=1) / mask_3d.sum(dim=1).clamp(min=1.0)
        else:
            c_seq = z_seq.mean(dim=1)

        if c_seq.dim() == 3:
            c_seq = c_seq.squeeze(1)
        c_seq = self.proj_seq(c_seq)

        return c_tab, c_seq
