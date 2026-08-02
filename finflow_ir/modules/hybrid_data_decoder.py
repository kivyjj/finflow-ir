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
        # 1. 自适应隐空间软路由 (Learned Subspace Routing, LSR)
        # =======================================================
        self.table_proj = nn.Linear(config.latent_dim * 2, config.latent_dim)
        self.seq_proj = nn.Linear(config.latent_dim * 2, config.latent_dim)

        # =======================================================
        # 2. 共享表格解码流形 (Shared Tabular Decoder, STD Backbone)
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
        # 3. 多维度残差特征重构头 (Residual Feature-wise MLPs, RFD)
        # =======================================================
        if table_num_dim is not None:
            # 独立重构路径：学习特征各自的物理尺度
            self.static_num_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(config.latent_dim, config.latent_dim),
                    nn.GELU(),
                    nn.LayerNorm(config.latent_dim),
                    nn.Linear(config.latent_dim, 1)
                ) for _ in range(table_num_dim)
            ])
            # 共享残差路径：投影全局相关性
            self.residual_num_projs = nn.ModuleList([
                nn.Linear(config.latent_dim, 1) for _ in range(table_num_dim)
            ])

        # 类别型特征重构头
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
        # 4. 🚨 核心优化：自适应动态时序生成器 (Dynamic Temporal Query Generator, DTQG)
        # 废除静态 Parameter Query。直接将客户专属的时序特征解压、展开为 24 个性化时间槽！
        # =======================================================
        if seq_feat_dim is not None:
            # 动态时序投影器：将单个 [B, d] 向量在隐空间非线性展开为 [B, seq_len * d]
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
        """
        z: 从 Flow Matching 或者 Encoder 过来的统一潜状态 [Batch, config.latent_dim * 2]
        """
        batch_size = z.shape[0]

        # 自适应隐空间软路由
        z_table_latent = self.table_proj(z)  # [B, latent_dim]
        z_seq_latent = self.seq_proj(z)  # [B, latent_dim]

        # ==========================================
        # 1. 静态表格重构 (先解耦，再进行多维度残差重构)
        # ==========================================
        shared_z = self.shared_tabular_decoder(z_table_latent)  # [B, latent_dim]

        # 数值特征重构：独立路径 + 共享全局残差路径
        out_table_num_list = []
        for i, head in enumerate(self.static_num_heads):
            spec_val = head(z_table_latent)  # 独立尺度信息
            shared_res = self.residual_num_projs[i](shared_z)  # 共享相关性信息
            out_table_num_list.append(spec_val + shared_res)
        out_table_num = torch.cat(out_table_num_list, dim=-1)  # [B, table_num_dim]

        # 类别特征重构 (基于共享解耦特征)
        out_table_cat_logits = []
        for head in self.static_cat_heads:
            out_table_cat_logits.append(head(shared_z))

        # ==========================================
        # 2. 🚨 核心优化：基于 DTQG 的客户特异性时序重构
        # ==========================================
        # A. 🚀 动态展开：将客户专属的 z_seq_latent 在隐空间展开为 [B, seq_len * d] 并重塑为时序格式
        queries = self.temporal_query_generator(z_seq_latent)  # [B, 24 * d]
        queries = queries.view(batch_size, self.seq_len, config.latent_dim)  # [B, 24, d]

        # B. 注入时间坐标位置编码
        queries = self.pos_encoder(queries)

        # C. 通过 2 层自注意力进行深度时序序列交互，还原客户真实交易波动特征（非模板生成）
        z_seq_series = self.temporal_transformer(queries)

        # D. 物理映射输出
        out_seq = self.temporal_projection(z_seq_series)

        return out_table_num, out_table_cat_logits, out_seq
