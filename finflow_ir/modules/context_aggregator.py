import torch
import torch.nn as nn
from config import config


class CrossModalContextAggregator(nn.Module):
    """
    无监督对称特征打捞器 (Symmetric Relational Aggregator, SRA)

    1. 🚀 引入 Dual Attention Pooling 替代 naive mean 汇聚，保留通道特异性。
    2. 🚀 引入 Softmax-Masked Attention 避免物理硬掩码，保障时序梯度光滑度 (优化 DTW)。
    3. 🚀 保持静态与动态在流匹配隐空间中的绝对对等性，确保双向无偏插补。
    """

    def __init__(self):
        super().__init__()
        # 双向多头注意力打捞
        self.tab_cross_attn = nn.MultiheadAttention(config.latent_dim, num_heads=4, batch_first=True)
        self.seq_cross_attn = nn.MultiheadAttention(config.latent_dim, num_heads=4, batch_first=True)

        # 🚨 汇聚 1：引入自适应 Attention Pooling 替代粗暴的 mean()
        self.tab_pool_query = nn.Parameter(torch.randn(1, 1, config.latent_dim))
        self.tab_pool_attn = nn.MultiheadAttention(config.latent_dim, num_heads=4, batch_first=True)

        self.seq_pool_query = nn.Parameter(torch.randn(1, 1, config.latent_dim))
        self.seq_pool_attn = nn.MultiheadAttention(config.latent_dim, num_heads=4, batch_first=True)

        # 对称投影头
        self.tab_pool_proj = nn.Sequential(
            nn.Linear(config.latent_dim, config.latent_dim),
            nn.GELU(),
            nn.Linear(config.latent_dim, config.hidden_dim)
        )
        self.seq_pool_proj = nn.Sequential(
            nn.Linear(config.latent_dim, config.latent_dim),
            nn.GELU(),
            nn.Linear(config.latent_dim, config.hidden_dim)
        )

    def forward(self, h0, z_tab, z_seq, seq_padding_mask=None):
        batch_size = h0.shape[0]

        # =======================================================
        # 1. 字段级/步长级精细双向打捞 (完全对称)
        # =======================================================
        key_padding_mask = (seq_padding_mask == 0) if seq_padding_mask is not None else None
        if key_padding_mask is not None:
            all_masked = key_padding_mask.all(dim=1)
            key_padding_mask[all_masked, 0] = False

        # Tabular 打捞 Sequence 细节
        tab_ctx_raw, _ = self.tab_cross_attn(
            query=z_tab, key=z_seq, value=z_seq,
            key_padding_mask=key_padding_mask
        )

        # Sequence 打捞 Tabular 细节
        seq_ctx_raw, _ = self.seq_cross_attn(
            query=z_seq, key=z_tab, value=z_tab, key_padding_mask=None
        )

        # =======================================================
        # 2. 🚨 核心自适应评估：对称重构
        # =======================================================
        # A. 静态特征池化 (MHA-based Adaptive Compression)
        tab_q = self.tab_pool_query.expand(batch_size, -1, -1)
        tab_pooled, _ = self.tab_pool_attn(query=tab_q, key=tab_ctx_raw, value=tab_ctx_raw)
        tab_context = self.tab_pool_proj(tab_pooled.squeeze(1))  # [B, hidden_dim]

        # B. 时序特征平滑池化 (Softmax-Masked Temporal Smoothing)
        # 彻底废除物理硬掩码乘以 0.0，保护梯度曲线的二阶光滑度，直击 DTW 优化
        seq_q = self.seq_pool_query.expand(batch_size, -1, -1)
        seq_pooled, _ = self.seq_pool_attn(
            query=seq_q, key=seq_ctx_raw, value=seq_ctx_raw,
            key_padding_mask=key_padding_mask
        )
        seq_context = self.seq_pool_proj(seq_pooled.squeeze(1))  # [B, hidden_dim]

        return tab_context, seq_context
