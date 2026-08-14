import torch
import torch.nn as nn
from finflow_ir.modules.hybrid_data_encoder import PositionalEncoding
from config import config


class HybridDataDecoder(nn.Module):
    def __init__(self, table_cat_dim, cat_cardinalities, table_num_dim, seq_feat_dim, seq_len):
        super().__init__()
        self.table_cat_dim = table_cat_dim
        self.seq_len = seq_len

        # =======================================================
        # 1. 自适应隐空间软路由
        # =======================================================
        self.table_proj = nn.Linear(config.latent_dim * 2, config.latent_dim)
        self.seq_proj = nn.Linear(config.latent_dim * 2, config.latent_dim)

        # =======================================================
        # 2. 共享表格解码流形 (Shared Tabular Decoder)
        # =======================================================
        self.shared_tabular_decoder = nn.Sequential(
            nn.Linear(config.latent_dim, config.latent_dim * 2),
            nn.GELU(),
            nn.LayerNorm(config.latent_dim * 2),
            nn.Linear(config.latent_dim * 2, config.latent_dim),
            nn.GELU(),
            nn.LayerNorm(config.latent_dim)
        )

        # =======================================================
        # 3. 🚀 修复后的数值与类别重构头
        # =======================================================
        if table_num_dim is not None:
            # 🚀 修复 1：移除 LayerNorm 瓶颈，采用自由梯度的无界 MLP
            self.static_num_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(config.latent_dim, config.latent_dim),
                    nn.GELU(),
                    nn.Linear(config.latent_dim, 1)
                ) for _ in range(table_num_dim)
            ])

            # 🚀 修复 2：增加直连线性尺度通道 (Linear Scale Highway)，直接拟合物理基准尺度
            self.direct_num_highways = nn.ModuleList([
                nn.Linear(config.latent_dim, 1) for _ in range(table_num_dim)
            ])

        # 类别型特征重构头 (保持原样，因为 Cat F1 已经是第一)
        if table_cat_dim is not None:
            self.static_cat_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(config.latent_dim, config.latent_dim),
                    nn.GELU(),
                    nn.LayerNorm(config.latent_dim),
                    nn.Linear(config.latent_dim, c)
                ) for c in cat_cardinalities
            ])

        # =======================================================
        # 4. 自适应动态时序生成器 (保持原样，因为 Seq NRMSE/DTW 已经是第一)
        # =======================================================
        if seq_feat_dim is not None:
            self.temporal_query_generator = nn.Sequential(
                nn.Linear(config.latent_dim, config.latent_dim * 2),
                nn.GELU(),
                nn.Linear(config.latent_dim * 2, seq_len * config.latent_dim)
            )

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=config.latent_dim,
                nhead=4,
                dim_feedforward=config.latent_dim * 2,
                dropout=0.1,
                batch_first=True,
                activation='gelu'
            )
            self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.temporal_projection = nn.Linear(config.latent_dim, seq_feat_dim)
            self.pos_encoder = PositionalEncoding(config.latent_dim, max_len=seq_len)

    def forward(self, z):
        batch_size = z.shape[0]

        z_table_latent = self.table_proj(z)  # [B, latent_dim]
        z_seq_latent = self.seq_proj(z)  # [B, latent_dim]

        # ==========================================
        # 1. 静态表格重构
        # ==========================================
        shared_z = self.shared_tabular_decoder(z_table_latent)

        # 🚀 数值特征重构：无界 MLP + 线性直连通道 (解开标量回归束缚)
        out_table_num_list = []
        for i, head in enumerate(self.static_num_heads):
            spec_val = head(z_table_latent)  # 非线性残差
            direct_val = self.direct_num_highways[i](z_table_latent)  # 基础物理尺度
            out_table_num_list.append(spec_val + direct_val)
        out_table_num = torch.cat(out_table_num_list, dim=-1)

        # 类别特征重构
        out_table_cat_logits = []
        for head in self.static_cat_heads:
            out_table_cat_logits.append(head(shared_z))

        # ==========================================
        # 2. 时序重构
        # ==========================================
        queries = self.temporal_query_generator(z_seq_latent)
        queries = queries.view(batch_size, self.seq_len, config.latent_dim)
        queries = self.pos_encoder(queries)

        z_seq_series = self.temporal_transformer(queries)
        out_seq = self.temporal_projection(z_seq_series)

        return out_table_num, out_table_cat_logits, out_seq
