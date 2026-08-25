import torch
import torch.nn as nn
import torch.nn.functional as F
from config import config
from finflow_ir.modules.hybrid_data_encoder import MaskedHybridDataEncoder
from finflow_ir.modules.hybrid_data_decoder import HybridDataDecoder
from finflow_ir.modules.vector_field import LatentRestorationVectorField
from finflow_ir.modules.context_aggregator import CrossModalContextAggregator
from finflow_ir.modules.independent_context_aggregator import IndependentContextAggregator

class FlowMatchingSystem(nn.Module):
    def __init__(
            self,
            encoder: MaskedHybridDataEncoder,
            decoder: HybridDataDecoder,
            vector_field: LatentRestorationVectorField
            # ------------------w/o latent restoration----------------------------
            # vector_field: None
            # ------------------w/o latent restoration----------------------------
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.vector_field = vector_field
        # 实例化无监督对称特征打捞器 (Symmetric Relational Aggregator, SRA)
        self.context_aggregator = CrossModalContextAggregator()
        #------------------w/o bi att ----------------------------
        # self.context_aggregator = IndependentContextAggregator()
        # ------------------w/o bi att---------------------------

        # 上下文增强型风险分类头 (Context-Augmented Risk Head)
        risk_input_dim = config.latent_dim * 2 + config.hidden_dim * 2
        self.risk_head = nn.Sequential(
            nn.Linear(risk_input_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 1)
        )
        self.risk_weight = 1.0
        self.current_epoch = 1

    # =====================================================
    # 模块 1：直达语义流匹配桥 (Latent Restoration Bridge, LRB)
    # =====================================================
    def compute_flow_loss(self, h0, h1, tab_context, seq_context, t, h_t):
        """
        基于随机条件高斯桥路径学习稠密流场 (SLFB)
        """
        target_velocity = h1 - h0  # 物理直达位移目标

        # 预测桥流速
        pred_velocity = self.vector_field(h_t=h_t, t=t, h0=h0, tab_context=tab_context, seq_context=seq_context)

        return F.mse_loss(pred_velocity, target_velocity, reduction='mean')

    # =====================================================
    # 模块 2：条件流桥 ODE 求解器 (推理时保持纯净确定性)
    # =====================================================
    @torch.no_grad()
    def restore_latent(self, h0, tab_context, seq_context, steps=50):
        # 确定性起航
        h = h0
        dt = 1.0 / steps
        B = h.shape[0]
        device = h.device

        for i in range(steps):
            t_val = i * dt
            t = torch.full((B, 1), t_val, device=device)

            velocity = self.vector_field(h_t=h, t=t, h0=h0, tab_context=tab_context, seq_context=seq_context)
            h = h + velocity * dt

        return h

    # =====================================================
    # 模块 3：重构损失计算
    # =====================================================
    def reconstruction_loss(self, out_num, out_cat_logits, out_seq, gt_num, gt_cat, gt_seq, mask_seq_missing,
                            mask_tab_num, mask_tab_cat):
        # A. 数值重构误差：只对非天然缺失的物理点计算 MSE
        sq_num_error = ((out_num - gt_num) ** 2) * mask_tab_num
        loss_num = sq_num_error.sum() / mask_tab_num.sum().clamp(min=1.0)

        # B. 类别重构误差：只对非 "Unknown" 的客观真实点计算交叉熵
        loss_cat = 0.0
        for i in range(len(out_cat_logits)):
            max_index = out_cat_logits[i].size(-1) - 1
            safe_target = torch.clamp(gt_cat[:, i].long(), min=0, max=max_index)

            ce_loss = F.cross_entropy(out_cat_logits[i], safe_target, reduction='none')
            masked_ce_loss = ce_loss * mask_tab_cat[:, i]
            loss_cat += masked_ce_loss.sum() / mask_tab_cat[:, i].sum().clamp(min=1.0)

        loss_cat /= max(len(out_cat_logits), 1)

        # C. 时序重构误差使用 true_seq_missing 超掩码
        seq_error = ((out_seq - gt_seq) ** 2) * mask_seq_missing
        loss_seq = seq_error.sum() / mask_seq_missing.sum().clamp(min=1.0)

        recon_loss = 2.0 * loss_num + 1.0 * loss_cat + 1.0 * loss_seq
        return recon_loss, loss_num, loss_cat, loss_seq

    # =====================================================
    # 模块 4：前向传播与大一统逻辑 (Path-Wise End-to-End Co-optimization)
    # =====================================================
    def forward(self, batch_dict, mode='train'):
        device = next(self.parameters()).device

        gt_num = batch_dict["gt_table_num"].to(device).float()
        gt_cat = batch_dict["gt_table_cat"].to(device)
        gt_seq = batch_dict["gt_sequence"].to(device).float()

        # 🚀 纠正 2：时序长度掩码各归其位
        seq_padding_mask = batch_dict.get("seq_padding_mask", None)
        if seq_padding_mask is not None:
            seq_padding_mask = seq_padding_mask.to(device).float()

        # 提取时序超掩码
        true_seq_missing = batch_dict["true_seq_missing"].to(device).float()

        if mode == 'train':
            B = gt_num.shape[0]

            # -----------------------------------
            # 阶段 1：Teacher 建立完美的潜状态 h1 以及完备上下文
            # -----------------------------------
            ones_num = torch.ones_like(batch_dict["mask_tab_num"]).to(device)
            ones_cat = torch.ones_like(batch_dict["mask_tab_cat"]).to(device)
            ones_seq = torch.ones_like(batch_dict["mask_seq_feat"]).to(device)
            ones_mod = torch.ones((B, 1), device=device)

            h1, z_tab_teacher, z_seq_teacher = self.encoder(
                gt_num, gt_cat, gt_seq, seq_padding_mask,
                ones_num, ones_cat, ones_seq, ones_mod, ones_mod
            )

            tab_context_teacher, seq_context_teacher = self.context_aggregator(
                h1, z_tab_teacher, z_seq_teacher, seq_padding_mask
            )

            # -----------------------------------
            # 阶段 2：Student 提取残缺假设 h0
            # -----------------------------------
            mask_tab_num_stu = batch_dict["mask_tab_num"].to(device).float()
            mask_tab_cat_stu = batch_dict["mask_tab_cat"].to(device).float()
            mask_seq_feat_stu = batch_dict["mask_seq_feat"].to(device).float()

            h0, z_tab_stu, z_seq_stu = self.encoder(
                batch_dict["table_num"].to(device).float(),
                batch_dict["table_cat"].to(device),
                batch_dict["sequence"].to(device).float(),
                seq_padding_mask,
                mask_tab_num_stu,
                mask_tab_cat_stu,
                mask_seq_feat_stu,
                batch_dict["mod_mask_tab"].to(device).float(),
                batch_dict["mod_mask_seq"].to(device).float()
            )

            tab_context, seq_context = self.context_aggregator(h0, z_tab_stu, z_seq_stu, seq_padding_mask)

            # -----------------------------------
            # 阶段 3：多路物理重构监督 (Path-Wise Joint Reconstruction)
            # -----------------------------------
            true_tab_num_mask = batch_dict["tab_num_mask"].to(device).float()
            true_tab_cat_mask = batch_dict["tab_cat_mask"].to(device).float()

            # A. 完美的 Teacher 状态重构 (保障 Decoder 基础解码力)
            out_num_t, out_cat_t, out_seq_t = self.decoder(h1)
            recon_loss_teacher, _, _, _ = self.reconstruction_loss(
                out_num_t, out_cat_t, out_seq_t, gt_num, gt_cat, gt_seq,
                mask_seq_missing=true_seq_missing,
                mask_tab_num=true_tab_num_mask,
                mask_tab_cat=true_tab_cat_mask
            )
            t = torch.rand(B, 1, device=device)
            #
            # # B. 🚀 核心优化 1：微型常微分方程回滚重构 (Micro-ODE Rollout Reconstruction, MORR)
            # # 彻底解决 1-step 欧拉跳转带来的截断误差，在训练中提供高光滑、高置信度的还原隐状态 h_pred
            h_pred = h0
            steps_rollout = torch.randint(
                low=3,
                high=8,
                size=(1,)
            ).item()
            dt_rollout = 1.0 / steps_rollout
            for i in range(steps_rollout):
                t_val = i * dt_rollout
                t_tensor = torch.full((B, 1), t_val, device=device)

                # 运行速度场：不脱开梯度，允许重建损失通过 5 步积分器反传回速度场本身！
                velocity = self.vector_field(
                    h_t=h_pred, t=t_tensor,
                    h0=h0,
                    tab_context=tab_context,
                    seq_context=seq_context
                )
                h_pred = h_pred + velocity * dt_rollout

            eval_mask_t_num = true_tab_num_mask - mask_tab_num_stu
            eval_mask_t_cat = true_tab_cat_mask - mask_tab_cat_stu
            eval_mask_s_feat = true_seq_missing - mask_seq_feat_stu
            #
            # # C. 🚀 将完全无泄漏、高光滑度的 h_pred 喂给 Decoder 进行自监督插补
            out_num_p, out_cat_p, out_seq_p = self.decoder(h_pred)
            recon_loss_path_raw, _, _, _ = self.reconstruction_loss(
                out_num_p, out_cat_p, out_seq_p, gt_num, gt_cat, gt_seq,
                mask_seq_missing=eval_mask_s_feat,
                mask_tab_num=eval_mask_t_num,
                mask_tab_cat=eval_mask_t_cat
            )

            # 融合重构损失 (30% 完美态监督 + 70% 路径态自监督插补)
            weight = 0.5 + 0.5 * t
            recon_loss_path = (weight.squeeze(-1) * recon_loss_path_raw).mean()
            epoch_val = getattr(self, 'current_epoch', 1)

            w_teacher, w_path = 0.6, 0.4
            recon_loss = w_teacher * recon_loss_teacher + w_path * recon_loss_path

            # -----------------------------------
            # 阶段 4：双路径决策监督 (Path-Wise Risk Loss)
            # 🚀 分类器也同步在纯净、无泄露的 h_pred 域上训练，实现 100% 域对齐
            # -----------------------------------
            risk_label = batch_dict["risk_label"].to(device).float()

            pos_weight_tensor = torch.tensor([self.pos_weight], device=device)

            # A. Teacher 决策在 100% 完备域上训练 (完美对齐 Teacher 上下文)
            risk_input_t = torch.cat([h1, tab_context_teacher, seq_context_teacher], dim=-1)
            risk_logits_t = self.risk_head(risk_input_t).squeeze(-1)
            risk_loss_teacher = F.binary_cross_entropy_with_logits(risk_logits_t, risk_label, pos_weight=pos_weight_tensor)

            # B. Student 决策在模型预测出的完整状态 h_pred 域上训练 (完美对齐 Student 上下文)
            tab_context_pred, seq_context_pred = self.context_aggregator(h_pred, z_tab_stu, z_seq_stu, seq_padding_mask)
            risk_input_p = torch.cat([h_pred, tab_context_pred, seq_context_pred], dim=-1)
            risk_logits_p = self.risk_head(risk_input_p).squeeze(-1)
            risk_loss_path = F.binary_cross_entropy_with_logits(risk_logits_p, risk_label, pos_weight=pos_weight_tensor)

            risk_loss = 1.0 * risk_loss_teacher + 0.5 * risk_loss_path

            # --------------w/o Risk Guidance---------------------
            # 阶段 4：双路径决策监督 (消融变体 4: w/o Risk Guidance)
            # -----------------------------------
            # risk_label = batch_dict["risk_label"].to(device).float()
            # pos_weight_tensor = torch.tensor([self.pos_weight], device=device)
            #
            # # 1. Teacher 分支：分类头正常训练，但截断对 h1 和 encoder 的梯度！
            # risk_input_t = torch.cat([h1.detach(), tab_context_teacher.detach(), seq_context_teacher.detach()], dim=-1)
            # risk_logits_t = self.risk_head(risk_input_t).squeeze(-1)
            # risk_loss_teacher = F.binary_cross_entropy_with_logits(risk_logits_t, risk_label,
            #                                                        pos_weight=pos_weight_tensor)
            #
            # # 2. Student 分支：分类头正常训练，但截断对 h_pred、encoder 和 vector_field 的梯度！
            # tab_context_pred, seq_context_pred = self.context_aggregator(h_pred, z_tab_stu, z_seq_stu, seq_padding_mask)
            # risk_input_p = torch.cat([h_pred.detach(), tab_context_pred.detach(), seq_context_pred.detach()], dim=-1)
            # risk_logits_p = self.risk_head(risk_input_p).squeeze(-1)
            # risk_loss_path = F.binary_cross_entropy_with_logits(risk_logits_p, risk_label, pos_weight=pos_weight_tensor)
            #
            # # 3. 风险损失正常加总，用于更新 risk_head 本身的参数
            # risk_loss = 1.0 * risk_loss_teacher + 0.5 * risk_loss_path
            # --------------w/o Risk Guidance---------------------

            # -----------------------------------
            # 阶段 5：Flow Matching 桥损失计算 (SLFB 随机桥路径)
            # -----------------------------------
            sigma_t = 0.02 * t * (1.0 - t)
            noise = torch.randn_like(h0)
            h_t_flow_detached = (1 - t) * h0 + t * h1.detach() + sigma_t * noise

            pred_velocity_flow = self.vector_field(
                h_t=h_t_flow_detached,
                t=t,
                h0=h0,
                tab_context=tab_context.detach(),
                seq_context=seq_context.detach()
            )
            target_velocity = h1.detach() - h0
            flow_loss = F.mse_loss(pred_velocity_flow, target_velocity, reduction='mean')
            # ------------------w/o latent restoration----------------------------
            # flow_loss = torch.tensor(0.0, device=device)
            # ------------------w/o latent restoration----------------------------
            # -----------------------------------
            # 阶段 6：总体联合优化
            # -----------------------------------
            total_loss = 1.0 * flow_loss + 1.0 * recon_loss + self.risk_weight * risk_loss

            metrics = {
                "total": total_loss.item(), "flow": flow_loss.item(),
                "recon": recon_loss.item(), "risk": risk_loss.item()
            }
            return total_loss, metrics, h1

        elif mode == 'predict_and_impute':
            # -----------------------------------
            # 推理阶段：残缺推断与复原 (保持不变)
            # -----------------------------------
            h0, z_tab_stu, z_seq_stu = self.encoder(
                batch_dict["table_num"].to(device).float(),
                batch_dict["table_cat"].to(device),
                batch_dict["sequence"].to(device).float(),
                seq_padding_mask,
                batch_dict["mask_tab_num"].to(device).float(),
                batch_dict["mask_tab_cat"].to(device).float(),
                batch_dict["mask_seq_feat"].to(device).float(),
                batch_dict["mod_mask_tab"].to(device).float(),
                batch_dict["mod_mask_seq"].to(device).float()
            )

            tab_context, seq_context = self.context_aggregator(h0, z_tab_stu, z_seq_stu, seq_padding_mask)

            h_restore = self.restore_latent(h0, tab_context, seq_context, steps=config.num_ode_steps)
            # ------------------w/o latent restoration----------------------------
            # h_restore = h0
            # ------------------w/o latent restoration----------------------------

            # 推理时，分类器也同步合并高阶上下文进行无偏差决策

            tab_context_restore, seq_context_restore = self.context_aggregator(h_restore, z_tab_stu, z_seq_stu, seq_padding_mask)

            risk_input_restore = torch.cat([h_restore, tab_context_restore, seq_context_restore], dim=-1)
            risk_logits = self.risk_head(risk_input_restore).squeeze(-1)
            risk_prob = torch.sigmoid(risk_logits)

            out_table_num, out_table_cat_logits, out_seq = self.decoder(h_restore)

            return risk_prob, out_table_num, out_table_cat_logits, out_seq, h_restore, h0
