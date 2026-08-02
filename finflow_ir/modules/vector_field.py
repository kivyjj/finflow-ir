import torch
import torch.nn as nn
from config import config

class LatentRestorationVectorField(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dim = config.latent_dim * 2
        self.hidden_dim = config.hidden_dim

        # 1. 时间嵌入 (保持独立，因为它控制 ODE 积分的进度，极其特殊)
        self.time_embed = nn.Sequential(
            nn.Linear(1, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim)
        )

        # 2. 🚨 【核心重构】：大一统的混合条件投影网络 (Condition Projection)
        # 输入维度：h0 (input_dim) + tab_context (hidden_dim) + seq_context (hidden_dim)
        total_cond_dim = self.input_dim + self.hidden_dim + self.hidden_dim

        self.condition_proj = nn.Sequential(
            nn.Linear(total_cond_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim)
        )

        # 3. 状态投影
        self.ht_proj = nn.Linear(self.input_dim, self.hidden_dim)

        # 4. AdaLN 调制网络 (将时间与混合条件最终融合)
        self.cond_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.hidden_dim, config.num_blocks * self.hidden_dim * 2)
        )

        # 5. 残差块与输出头
        self.blocks = nn.ModuleList([
            AdaLNResidualBlock(self.hidden_dim)
            for _ in range(config.num_blocks)
        ])
        self.output_head = nn.Linear(self.hidden_dim, self.input_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)
        nn.init.zeros_(self.cond_mlp[1].weight)
        nn.init.zeros_(self.cond_mlp[1].bias)

    def forward(self, h_t, t, h0, tab_context, seq_context):
        """
        h_t : [B, input_dim]   - 当前流经状态
        t   : [B, 1]           - 时间步
        h0  : [B, input_dim]   - 残缺假设
        tab_context: [B, hidden_dim] - 动态打捞的表格特征
        seq_context: [B, hidden_dim] - 动态打捞的时序特征
        """
        # 1. 提取时间特征
        t_emb = self.time_embed(t)

        # 2. 🚨 【你的神级逻辑落地】：拼接所有空间维度的条件，用 MLP 深度非线性融合
        raw_cond = torch.cat([h0, tab_context, seq_context], dim=-1)
        c_emb = self.condition_proj(raw_cond)

        # 3. 时间与空间条件的最终会师
        # (这里用加法是绝对安全的，因为 t_emb 代表演化进度，c_emb 代表物理目标，两者语义正交)
        joint_cond = t_emb + c_emb

        ada_params = self.cond_mlp(joint_cond).chunk(config.num_blocks * 2, dim=-1)

        # 4. 流经残差块
        h = self.ht_proj(h_t)
        for i, block in enumerate(self.blocks):
            gamma = ada_params[2 * i]
            beta = ada_params[2 * i + 1]
            h = block(h, gamma, beta)

        # 5. 输出速度场
        v_pred = self.output_head(h)
        return v_pred


class AdaLNResidualBlock(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )

    def forward(self, x, gamma, beta):
        h = self.norm(x)
        h = h * (1 + gamma) + beta
        return x + self.ffn(h)
