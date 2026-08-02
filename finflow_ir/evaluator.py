import torch
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score,
    brier_score_loss,
    recall_score,
    precision_score  # 🚀 新增：导入精确率评估函数
)
from sklearn.metrics.pairwise import linear_kernel
from scipy.stats import ks_2samp
from tslearn.metrics import dtw
from config import config


class Evaluator:
    def __init__(self, system, device):
        self.system = system
        self.device = device

    @staticmethod
    def compute_cka(X, Y):
        """
        Centered Kernel Alignment (CKA) - 高效 O(N^2) 双重去中心化版本
        """
        K = linear_kernel(X)
        L = linear_kernel(Y)

        mean_col_K = K.mean(axis=0, keepdims=True)
        mean_row_K = K.mean(axis=1, keepdims=True)
        mean_all_K = K.mean()
        K_c = K - mean_col_K - mean_row_K + mean_all_K

        mean_col_L = L.mean(axis=0, keepdims=True)
        mean_row_L = L.mean(axis=1, keepdims=True)
        mean_all_L = L.mean()
        L_c = L - mean_col_L - mean_row_L + mean_all_L

        hsic_xy = np.sum(K_c * L_c)
        hsic_xx = np.sum(K_c * K_c)
        hsic_yy = np.sum(L_c * L_c)
        return hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-8)

    @staticmethod
    def compute_latent_metrics(X, Y):
        """
        计算隐空间的几何对齐指标：余弦相似度（方向）与 L2 距离（空间尺度）
        """
        norm_X = X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-8)
        norm_Y = Y / (np.linalg.norm(Y, axis=-1, keepdims=True) + 1e-8)

        # 1. 余弦相似度 (Cosine Similarity)
        cosine_sim = np.mean(np.sum(norm_X * norm_Y, axis=-1))

        # 2. L2 距离 (L2 Distance)
        l2_dist = np.mean(np.sqrt(np.sum((X - Y) ** 2, axis=-1)))

        return cosine_sim, l2_dist

    @staticmethod
    def compute_ks_stat(labels, probs):
        """
        计算金融风控标准的 KS 统计量
        """
        if len(np.unique(labels)) < 2:
            return 0.0

        prob_good = probs[labels == 0]
        prob_bad = probs[labels == 1]

        if len(prob_good) == 0 or len(prob_bad) == 0:
            return 0.0

        ks_stat, _ = ks_2samp(prob_good, prob_bad)
        return ks_stat

    @torch.no_grad()
    def evaluate(self, val_loader):
        """
        执行四维一体大一统评估 (Comprehensive Four-Pillar Evaluation)
        🚨 彻底净化：删除了所有历史冗余的 is_pretraining 逻辑，专注 1 阶段大一统
        """
        self.system.eval()

        # --- 容器初始化 ---
        all_h0, all_h1_gt, all_h_restore = [], [], []
        all_risk_probs, all_risk_labels = [], []

        # 类别型插补隔离容器
        num_cat_cols = len(self.system.decoder.static_cat_heads)
        col_cat_preds = [[] for _ in range(num_cat_cols)]
        col_cat_labels = [[] for _ in range(num_cat_cols)]

        # 数值型重构容器
        num_mse_sum, num_mae_sum, num_count = 0.0, 0.0, 0.0
        all_gt_num_eval = []  # 收集被评估的数值真值，用于精密计算 NRMSE

        # 时序重构容器
        seq_mse_sum, seq_mae_sum, seq_count = 0.0, 0.0, 0.0
        dtw_distances = []

        print("\n=== 🚀 正在执行四维一体大一统评估 (Comprehensive Probing Evaluation) ===")

        for batch_dict in val_loader:
            gt_num = batch_dict["gt_table_num"].to(self.device).float()
            gt_cat = batch_dict["gt_table_cat"].to(self.device)
            gt_seq = batch_dict["gt_sequence"].to(self.device).float()

            seq_padding_mask = batch_dict.get("seq_padding_mask", None)
            if seq_padding_mask is not None:
                seq_padding_mask = seq_padding_mask.to(self.device).float()

            mask_tab_num = batch_dict["mask_tab_num"].to(self.device)
            mask_tab_cat = batch_dict["mask_tab_cat"].to(self.device)
            mask_seq_feat = batch_dict["mask_seq_feat"].to(self.device)

            B = gt_num.shape[0]

            # 1. Teacher: 提取完美的 Ground Truth 潜状态 h1_gt
            ones_num = torch.ones_like(mask_tab_num)
            ones_cat = torch.ones_like(mask_tab_cat)
            ones_seq = torch.ones_like(mask_seq_feat)
            ones_mod = torch.ones((B, 1), device=self.device)

            h1_gt, _, _ = self.system.encoder(
                gt_num, gt_cat, gt_seq, seq_padding_mask,
                ones_num, ones_cat, ones_seq, ones_mod, ones_mod
            )

            # 2. Student: 执行残缺推断与复原
            risk_probs, out_num, out_cat_logits, out_seq, h_restore, h0 = self.system(batch_dict, mode='predict_and_impute')

            # 收集 CKA 与几何对齐评估数据
            all_h0.append(h0.cpu().numpy())
            all_h1_gt.append(h1_gt.cpu().numpy())
            all_h_restore.append(h_restore.cpu().numpy())

            # 收集分类数据
            if 'risk_label' in batch_dict:
                all_risk_probs.append(risk_probs.cpu().numpy())
                all_risk_labels.append(batch_dict['risk_label'].cpu().numpy())

            # 3. 收集数值型插补误差
            if "eval_mask_t_num" in batch_dict:
                eval_mask_num = batch_dict["eval_mask_t_num"].to(self.device)
            else:
                eval_mask_num = (mask_tab_num == 0.0).float()

            if eval_mask_num.sum() > 0:
                sq_err = ((out_num - gt_num) ** 2) * eval_mask_num
                abs_err = torch.abs(out_num - gt_num) * eval_mask_num

                num_mse_sum += sq_err.sum().item()
                num_mae_sum += abs_err.sum().item()
                num_count += eval_mask_num.sum().item()

                # 收集用于计算真值标准差的物理格点
                all_gt_num_eval.append(gt_num[eval_mask_num == 1.0].cpu().numpy())

            # 统计类别型插补误差 (严格实施列隔离收集)
            if "eval_mask_t_cat" in batch_dict:
                eval_mask_cat = batch_dict["eval_mask_t_cat"].to(self.device)
            else:
                eval_mask_cat = (mask_tab_cat == 0.0).float()

            for i in range(len(out_cat_logits)):
                mask_i = (eval_mask_cat[:, i] == 1.0)
                if mask_i.sum() > 0:
                    preds = torch.argmax(out_cat_logits[i], dim=-1)[mask_i]
                    labels = gt_cat[:, i][mask_i]
                    col_cat_preds[i].extend(preds.cpu().numpy())
                    col_cat_labels[i].extend(labels.cpu().numpy())

            # 统计时序插补误差
            if "eval_mask_s_feat" in batch_dict:
                eval_mask_s = batch_dict["eval_mask_s_feat"].to(self.device)
            else:
                eval_mask_s = (mask_seq_feat == 0.0).float()

            # 对时序增加 Padding Mask
            if seq_padding_mask is not None:
                eval_mask_s = eval_mask_s * seq_padding_mask.unsqueeze(-1)

            if eval_mask_s.sum() > 0:
                seq_se = ((out_seq - gt_seq) ** 2) * eval_mask_s
                seq_ae = torch.abs(out_seq - gt_seq) * eval_mask_s

                seq_mse_sum += seq_se.sum().item()
                seq_mae_sum += seq_ae.sum().item()
                seq_count += eval_mask_s.sum().item()

            # 统计时序 DTW 距离
            valid_missing_time_steps = (eval_mask_s.sum(dim=-1) > 0).float() if seq_padding_mask is None else (
                                                                                                                      eval_mask_s.sum(
                                                                                                                          dim=-1) > 0).float() * seq_padding_mask
            calc_idx = torch.where(valid_missing_time_steps.sum(dim=1) > 0)[0]
            if len(calc_idx) > 10:
                calc_idx = calc_idx[torch.randperm(len(calc_idx))[:10]]

            for i in calc_idx:
                valid_len = int(seq_padding_mask[i].sum().item()) if seq_padding_mask is not None else \
                    out_seq.shape[1]
                s_true = gt_seq[i, :valid_len, :].cpu().numpy()
                s_pred = out_seq[i, :valid_len, :].cpu().numpy()
                s_true_clean = np.nan_to_num(s_true, nan=0.0, posinf=1e6, neginf=-1e6)
                s_pred_clean = np.nan_to_num(s_pred, nan=0.0, posinf=1e6, neginf=-1e6)
                dist = dtw(s_true_clean, s_pred_clean)
                dtw_distances.append(dist)

        # =========================================================
        # 👑 四维指标精密结算
        # =========================================================
        h0_np = np.vstack(all_h0)
        h1_gt_np = np.vstack(all_h1_gt)
        h_restore_np = np.vstack(all_h_restore)

        # ---------------------------------------------------------
        # Pillar 1: Latent State Fidelity (隐空间几何保真度)
        # ---------------------------------------------------------
        sample_size = min(5000, h1_gt_np.shape[0])
        idx = np.random.choice(h1_gt_np.shape[0], sample_size, replace=False)

        # 🚀 对照组一：流恢复状态 h_restore vs. 完备参考状态 h1 (Ours)
        cka_score = self.compute_cka(h1_gt_np[idx], h_restore_np[idx])
        cosine_sim, l2_dist = self.compute_latent_metrics(h1_gt_np[idx], h_restore_np[idx])

        # 🚀 对照组二：残缺原状态 h0 vs. 完备参考状态 h1 (Base Missingness)
        cka_h0 = self.compute_cka(h1_gt_np[idx], h0_np[idx])
        cosine_h0, l2_h0 = self.compute_latent_metrics(h1_gt_np[idx], h0_np[idx])

        # ---------------------------------------------------------
        # Pillar 3: Imputation Quality - Numerical (数值表格重构)
        # ---------------------------------------------------------
        rmse = np.sqrt(num_mse_sum / num_count) if num_count > 0 else 0.0
        mae = num_mae_sum / num_count if num_count > 0 else 0.0

        # 动态计算真实数值分布的标准差，确保 NRMSE 绝对严谨
        if len(all_gt_num_eval) > 0:
            gt_num_eval_flat = np.concatenate(all_gt_num_eval)
            std_gt_num = np.std(gt_num_eval_flat) if len(gt_num_eval_flat) > 0 else 1.0
        else:
            std_gt_num = 1.0
        nrmse = rmse / (std_gt_num + 1e-8)

        # ---------------------------------------------------------
        # Pillar 3: Imputation Quality - Categorical (类别表格重构)
        # ---------------------------------------------------------
        column_accuracies = []
        column_weighted_f1s = []
        column_macro_f1s = []

        for col_idx in range(num_cat_cols):
            if len(col_cat_labels[col_idx]) > 0:
                y_true = col_cat_labels[col_idx]
                y_pred = col_cat_preds[col_idx]

                column_accuracies.append(accuracy_score(y_true, y_pred))
                column_weighted_f1s.append(f1_score(y_true, y_pred, average='weighted'))
                column_macro_f1s.append(f1_score(y_true, y_pred, average='macro'))

        cat_impute_acc = np.mean(column_accuracies) if column_accuracies else 0.0
        cat_impute_weighted_f1 = np.mean(column_weighted_f1s) if column_weighted_f1s else 0.0
        cat_impute_macro_f1 = np.mean(column_macro_f1s) if column_macro_f1s else 0.0

        # ---------------------------------------------------------
        # Pillar 3: Imputation Quality - Temporal (时序序列重构)
        # ---------------------------------------------------------
        seq_mse = seq_mse_sum / seq_count if seq_count > 0 else 0.0
        seq_mae = seq_mae_sum / seq_count if seq_count > 0 else 0.0
        mean_dtw = np.mean(dtw_distances) if len(dtw_distances) > 0 else 0.0

        # 返回数据包
        metrics_results = {
            "val_cka": cka_score,
            "val_cosine": cosine_sim,
            "val_l2": l2_dist,
            "val_cka_h0": cka_h0,
            "val_cosine_h0": cosine_h0,
            "val_l2_h0": l2_h0,
            "val_nrmse": nrmse,
            "val_rmse": rmse,
            "val_mae": mae,
            "val_cat_acc": cat_impute_acc,
            "val_cat_wf1": cat_impute_weighted_f1,
            "val_cat_mf1": cat_impute_macro_f1,
            "val_seq_mse": seq_mse,
            "val_seq_mae": seq_mae,
            "val_seq_dtw": mean_dtw
        }

        # ---------------------------------------------------------
        # Pillar 2: Risk Decision Performance (风控决策与概率校准)
        # ---------------------------------------------------------
        if len(all_risk_labels) > 0:
            probs = np.concatenate(all_risk_probs)
            labels = np.concatenate(all_risk_labels)
            try:
                auroc = roc_auc_score(labels, probs)
                prauc = average_precision_score(labels, probs, pos_label=1)
                ks_stat = self.compute_ks_stat(labels, probs)
                brier_score = brier_score_loss(labels, probs)

                preds_binary = (probs >= 0.5).astype(int)
                risk_macro_f1 = f1_score(labels, preds_binary, average='macro')

                # 🚀 核心修改：计算专属于“违约少数派(Class 1)”的三个黄金风控决策指标！
                risk_precision = precision_score(labels, preds_binary, pos_label=1)
                risk_recall = recall_score(labels, preds_binary, pos_label=1)
                risk_default_f1 = f1_score(labels, preds_binary, pos_label=1, average='binary')
            except ValueError:
                auroc, prauc, ks_stat, brier_score, risk_macro_f1, risk_precision, risk_recall, risk_default_f1 = 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            auroc, prauc, ks_stat, brier_score, risk_macro_f1, risk_precision, risk_recall, risk_default_f1 = 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        # 打印豪华的“全维度四维一体探测评估”大成绩单
        print(f"📊 [Pillar 1 - Latent State Fidelity]")
        print(f"   📌 Ours Alignment: h_restore (流恢复) vs. h1 (完备上限)")
        print(f"      - CKA Score (Topology):  {cka_score:.4f} (→ 1.0)")
        print(f"      - Cosine Similarity:     {cosine_sim:.4f} (→ 1.0)")
        print(f"      - L2 Distance (Scale):   {l2_dist:.4f} (↓ 0.0)")
        print(f"   📌 Base Alignment: h0 (残缺) vs. h1 (完备上限)")
        print(f"      - CKA Score (Topology):  {cka_h0:.4f} (→ 1.0)")
        print(f"      - Cosine Similarity:     {cosine_h0:.4f} (→ 1.0)")
        print(f"      - L2 Distance (Scale):   {l2_h0:.4f} (↓ 0.0)")

        print(f"📊 [Pillar 2 - Risk Decision Performance]")
        print(f"   - AUROC (Area under ROC): {auroc:.4f} (↑ 1.0)")
        print(f"   - PR-AUC (Precision-Recall): {prauc:.4f} (↑ 1.0)")
        print(f"   - KS Statistic (风控排队能力): {ks_stat:.4f} (↑ 1.0)")
        print(f"   - Brier Score (概率校准误差): {brier_score:.4f} (↓ 0.0)")
        print(f"   - Risk Classification Macro F1:    {risk_macro_f1:.4f} (↑ 1.0)")
        print(f"   - Default Precision (坏人精确率):  {risk_precision:.4f} (↑ 1.0)  <-- 🚀 新增")
        print(f"   - Default Recall (坏人拦截召回率): {risk_recall:.4f} (↑ 1.0)   <-- 🚀 新增")
        print(f"   - Default F1-Score (坏人 F1 评分):  {risk_default_f1:.4f} (↑ 1.0)  <-- 🚀 新增")

        print(f"📊 [Pillar 3 - Imputation Quality (Numerical Table)]")
        print(f"   - Normalized RMSE (NRMSE): {nrmse:.4f} (↓ 0.0)")
        print(f"   - Original RMSE:           {rmse:.4f} (↓ 0.0)")
        print(f"   - Mean Absolute Error (MAE): {mae:.4f} (↓ 0.0)")

        print(f"📊 [Pillar 3 - Imputation Quality (Categorical Table)]")
        print(f"   - Classification Accuracy:  {cat_impute_acc:.4f} (↑ 1.0)")
        print(f"   - Weighted F1-Score:        {cat_impute_weighted_f1:.4f} (↑ 1.0)")
        print(f"   - Macro F1-Score:           {cat_impute_macro_f1:.4f} (↑ 1.0)")
        print("     Column-wise Accuracy & Weighted F1 Details:")
        for col_idx in range(num_cat_cols):
            col_name = config.cat_columns[col_idx]
            col_acc = column_accuracies[col_idx] if col_idx < len(column_accuracies) else 0.0
            col_wf1 = column_weighted_f1s[col_idx] if col_idx < len(column_weighted_f1s) else 0.0
            print(f"       - {col_name}: Accuracy: {col_acc:.4f} | Weighted-F1: {col_wf1:.4f}")

        print(f"📊 [Pillar 3 - Imputation Quality (Temporal Sequence)]")
        print(f"   - Sequence MSE:             {seq_mse:.4f} (↓ 0.0)")
        print(f"   - Sequence MAE:             {seq_mae:.4f} (↓ 0.0)")
        print(f"   - Dynamic Time Warping(DTW): {mean_dtw:.4f} (↓ 0.0)")
        print("=========================================================\n")

        # 🚀 同步将这三个极重要的学术指标打包进字典返回，并剔除了 weighted f1 冗余
        metrics_results.update({
            "val_auroc": auroc,
            "val_prauc": prauc,
            "val_ks": ks_stat,
            "val_brier": brier_score,
            "val_risk_mf1": risk_macro_f1,
            "val_risk_precision": risk_precision,  # 🚀
            "val_risk_recall": risk_recall,  # 🚀
            "val_risk_df1": risk_default_f1  # 🚀
        })

        return metrics_results
