import torch
import torch.nn as nn
from config import config

class MaskedHybridDataEncoder(nn.Module):
    def __init__(self, table_cat_dim, num_scalers, cat_encoders, seq_scalers, cat_cardinalities, table_num_dim, seq_feat_dim, seq_len):
        super().__init__()
        self.table_num_dim = table_num_dim
        self.table_cat_dim = len(cat_cardinalities) if table_cat_dim is not None else 0

        # =======================================================
        # 1. 静态特征级 MASK Tokens
        # =======================================================
        self.mask_token_num = nn.Parameter(torch.randn(self.table_num_dim, config.latent_dim))
        if self.table_cat_dim > 0:
            self.mask_token_cat = nn.Parameter(torch.randn(self.table_cat_dim, config.latent_dim))

        # 模态级时序缺失 Token
        self.mask_token_seq = nn.Parameter(torch.randn(1, 1, config.latent_dim))

        # ------------------- 静态投影 -------------------
        self.table_num_proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, config.latent_dim),
                nn.GELU(),
                nn.LayerNorm(config.latent_dim)
            ) for _ in range(self.table_num_dim)
        ])

        if self.table_cat_dim > 0:
            self.static_cat_emb = nn.ModuleList([
                nn.Embedding(c, config.latent_dim) for c in cat_cardinalities
            ])

        # ------------------- 时序投影与缺失模式编码 -------------------
        if seq_feat_dim is not None:
            self.seq_proj = nn.Linear(seq_feat_dim, config.latent_dim)

            # Missing Pattern Encoding
            self.seq_pattern_proj = nn.Linear(seq_feat_dim, config.latent_dim)
            self.pos_encoder = PositionalEncoding(config.latent_dim, max_len=seq_len) # 注意这里换成 latent_dim 保持对齐

        # ------------------- 跨模态交互 -------------------
        self.pre_norm_table = nn.LayerNorm(config.latent_dim)
        self.pre_norm_seq = nn.LayerNorm(config.latent_dim)

        self.t2s_attn = nn.MultiheadAttention(config.latent_dim, num_heads=config.num_heads, dropout=config.dropout, batch_first=True)
        self.s2t_attn = nn.MultiheadAttention(config.latent_dim, num_heads=config.num_heads, dropout=config.dropout, batch_first=True)

        # ------------------- 动态 Attention Pooling -------------------
        self.tab_pool_attn = nn.MultiheadAttention(config.latent_dim, num_heads=4, batch_first=True)
        self.seq_pool_attn = nn.MultiheadAttention(config.latent_dim, num_heads=4, batch_first=True)

        # 输出潜状态的归一化 (512 维)
        self.latent_norm = nn.LayerNorm(config.latent_dim * 2)

    def forward(self, table_num_data, table_cat_data, seq_data, seq_padding_mask,
                mask_tab_num, mask_tab_cat, mask_seq_feat, mod_mask_tab, mod_mask_seq):

        # =======================================================
        # 1. 静态特征特异化 Tokenization
        # =======================================================
        z_num_list = []
        for i in range(self.table_num_dim):
            feat = self.table_num_proj[i](table_num_data[:, i:i + 1]).unsqueeze(1)
            m_num = mask_tab_num[:, i:i + 1].unsqueeze(-1)
            feat = feat * m_num + self.mask_token_num[i].unsqueeze(0).unsqueeze(0) * (1 - m_num)
            # -------------------------ablation study------------------------------------
            # feat = feat * m_num + 0.0 * (1 - m_num)
            # -------------------------ablation study------------------------------------
            z_num_list.append(feat)
        z_num_feat = torch.cat(z_num_list, dim=1)

        z_cat_feats = []
        for i, emb in enumerate(self.static_cat_emb):
            feat = emb(table_cat_data[:, i]).unsqueeze(1)
            m_cat = mask_tab_cat[:, i:i + 1].unsqueeze(-1)
            # feat = feat * m_cat + self.mask_token_cat[i].unsqueeze(0).unsqueeze(0) * (1 - m_cat)
            #-------------------------ablation study------------------------------------
            feat = feat * m_cat + 0.0 * (1 - m_cat)
            # -------------------------ablation study------------------------------------
            z_cat_feats.append(feat)
        z_cat_feat = torch.cat(z_cat_feats, dim=1)

        z_table = torch.cat([z_num_feat, z_cat_feat], dim=1)

        # =======================================================
        # 2. 时序特征：细粒度缺失模式注入 (Pattern-Aware Encoding)
        # =======================================================
        z_seq_raw = self.seq_proj(seq_data)

        # 计算 1 - mask，突出“缺失的分布”
        missing_pattern = 1.0 - mask_seq_feat
        mask_emb = self.seq_pattern_proj(missing_pattern)

        z_seq = z_seq_raw + mask_emb
        # -------------------------ablation study------------------------------------
        # z_seq = z_seq_raw
        # -------------------------ablation study------------------------------------
        z_seq = self.pos_encoder(z_seq)

        # 极端情况兜底：全盘替换为 mask_token_seq
        m_mod_seq = mod_mask_seq.unsqueeze(-1)
        z_seq = z_seq * m_mod_seq + self.mask_token_seq * (1 - m_mod_seq)
        # -------------------------ablation study------------------------------------
        # z_seq = z_seq * m_mod_seq + 0.0 * (1 - m_mod_seq)
        # -------------------------ablation study------------------------------------

        # =======================================================
        # 3. 跨模态交互 (Single-shot Semantic Exchange)
        # =======================================================
        z_table_norm = self.pre_norm_table(z_table)
        z_seq_norm = self.pre_norm_seq(z_seq)

        key_padding_mask = (seq_padding_mask == 0) if seq_padding_mask is not None else None
        if key_padding_mask is not None:
            all_masked = key_padding_mask.all(dim=1)
            key_padding_mask[all_masked, 0] = False

        # table_enhanced, _ = self.t2s_attn(
        #     query=z_table_norm, key=z_seq_norm, value=z_seq_norm, key_padding_mask=key_padding_mask
        # )
        # seq_enhanced, _ = self.s2t_attn(
        #     query=z_seq_norm, key=z_table_norm, value=z_table_norm, key_padding_mask=None
        # )
        #---------------------ablation study----------------------------#
        table_enhanced = z_table_norm
        seq_enhanced = z_seq_norm
        # ---------------------ablation study----------------------------#
        # =======================================================
        # 4. 动态查询池化 (Dynamic Query Pooling)
        # =======================================================
        tab_q = table_enhanced.mean(dim=1, keepdim=True)
        table_pooled, _ = self.tab_pool_attn(query=tab_q, key=table_enhanced, value=table_enhanced)
        table_pooled = table_pooled.squeeze(1)

        if seq_padding_mask is not None:
            seq_mask_expanded = seq_padding_mask.unsqueeze(-1)
            seq_q = (seq_enhanced * seq_mask_expanded).sum(dim=1, keepdim=True) / seq_mask_expanded.sum(dim=1, keepdim=True).clamp(min=1)
        else:
            seq_q = seq_enhanced.mean(dim=1, keepdim=True)

        seq_pooled, _ = self.seq_pool_attn(query=seq_q, key=seq_enhanced, value=seq_enhanced, key_padding_mask=key_padding_mask)
        seq_pooled = seq_pooled.squeeze(1)

        # =======================================================
        # 5. 联合状态输出 (Incomplete Hypothesis / Perfect State)
        # =======================================================
        h_state = torch.cat([table_pooled, seq_pooled], dim=-1)
        h_state = self.latent_norm(h_state)

        return h_state, z_table_norm, z_seq_norm

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
