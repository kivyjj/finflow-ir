import pandas as pd
import numpy as np
import torch
import warnings
from pathlib import Path
from config import config
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, accuracy_score,
    brier_score_loss, precision_score, recall_score
)
from scipy.stats import ks_2samp
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from tslearn.metrics import dtw
from scipy.stats import wasserstein_distance
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def compute_ks_stat(labels, probs):
    prob_good = probs[labels == 0]
    prob_bad = probs[labels == 1]
    if len(prob_good) == 0 or len(prob_bad) == 0:
        return 0.0
    return ks_2samp(prob_good, prob_bad)[0]


def format_metric(val):
    if val is None or np.isnan(val):
        return "   -  "
    return f"{val:.4f}"


# BDHD 非线性依赖评估计算引擎
def _rbf_kernel(X, gamma=None):
    X_sq = np.sum(X ** 2, axis=1, keepdims=True)
    D_sq = X_sq + X_sq.T - 2 * np.dot(X, X.T)
    D_sq = np.maximum(D_sq, 0.0)
    if gamma is None:
        median_dist = np.median(D_sq)
        gamma = 1.0 / (median_dist + 1e-8) if median_dist > 0 else 1.0
    return np.exp(-gamma * D_sq)


def compute_hsic(X, Y):
    """
    Normalized HSIC (nHSIC / Kernel Alignment)
    """
    valid_cols_X = np.std(X, axis=0) > 1e-6
    valid_cols_Y = np.std(Y, axis=0) > 1e-6

    X_clean = X[:, valid_cols_X] if np.sum(valid_cols_X) > 0 else X
    Y_clean = Y[:, valid_cols_Y] if np.sum(valid_cols_Y) > 0 else Y

    N = X_clean.shape[0]
    if N < 10:
        return 0.0

    def _rbf(mat):
        X_sq = np.sum(mat ** 2, axis=1, keepdims=True)
        D_sq = np.maximum(X_sq + X_sq.T - 2 * np.dot(mat, mat.T), 0.0)
        med = np.median(D_sq)
        gamma = 1.0 / (med + 1e-5) if med > 0 else 1.0
        return np.exp(-gamma * D_sq)

    K = _rbf(X_clean)
    L = _rbf(Y_clean)

    H = np.eye(N) - (1.0 / N) * np.ones((N, N))
    K_c = np.dot(H, np.dot(K, H))
    L_c = np.dot(H, np.dot(L, H))

    hsic_xy = np.trace(np.dot(K_c, L_c))
    hsic_xx = np.trace(np.dot(K_c, K_c))
    hsic_yy = np.trace(np.dot(L_c, L_c))

    nhsic = hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-8)
    return max(0.0, float(nhsic))


def compute_bdhd(real_num, real_cat, real_seq, res_num, res_cat, res_seq, cat_encoders, sample_size=2000):
    try:
        from sklearn.preprocessing import StandardScaler, OneHotEncoder

        N_total = real_num.shape[0]
        N = min(sample_size, N_total)
        if N < 10:
            return np.nan

        idx_sample = np.random.choice(N_total, N, replace=False)

        enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        enc.fit(real_cat[idx_sample])
        real_cat_oh = enc.transform(real_cat[idx_sample])
        res_cat_oh = enc.transform(res_cat[idx_sample])

        real_tab = np.hstack([real_num[idx_sample], real_cat_oh])
        res_tab = np.hstack([res_num[idx_sample], res_cat_oh])

        real_s = real_seq[idx_sample]
        res_s = res_seq[idx_sample]

        scaler_tab = StandardScaler()
        real_tab_scaled = scaler_tab.fit_transform(real_tab)
        res_tab_scaled = scaler_tab.transform(res_tab)

        scaler_seq = StandardScaler()
        real_s_scaled = scaler_seq.fit_transform(real_s)
        res_s_scaled = scaler_seq.transform(res_s)

        real_hsic = compute_hsic(real_tab_scaled, real_s_scaled)
        res_hsic = compute_hsic(res_tab_scaled, res_s_scaled)

        diff = np.abs(real_hsic - res_hsic) / (real_hsic + res_hsic + 1e-8)
        ratio = res_hsic / (real_hsic + 1e-8)
        penalty = max(0.0, 0.5 - ratio)

        return float(diff + 0.5 * penalty)
    except Exception:
        return np.nan


def plot_variance_collapse_kde(gt_vals, preds_dict):
    """
    自动生成学术级缺失值数值预测概率密度对比图 (KDE Distribution Plot)
    揭示 MissForest / MICE 等传统模型的方差坍塌 (Mean Collapse) 假象
    """
    try:
        plt.figure(figsize=(8.5, 5), dpi=300)
        plt.rcParams['font.family'] = 'sans-serif'

        sns.kdeplot(gt_vals, label='Ground Truth (Real Data)', color='#1f77b4', linewidth=2.5)

        colors = {'MICE + LightGBM': '#2ca02c', 'KNN + LightGBM': '#ff7f0e', 'MissForest + LightGBM': '#9467bd',
                  'Mean/Mode Imputation + LGBM': '#7f7f7f'}
        linestyles = {'MICE + LightGBM': ':', 'KNN + LightGBM': '-.', 'MissForest + LightGBM': '--',
                      'Mean/Mode Imputation + LGBM': ':'}

        for model_name, pred_vals in preds_dict.items():
            if model_name in colors:
                sns.kdeplot(
                    pred_vals,
                    label=f"{model_name}",
                    color=colors[model_name],
                    linestyle=linestyles[model_name],
                    linewidth=2.0
                )

        plt.title('Predicted Density on Missing Numerical Attributes (Variance Collapse Proof)', fontsize=11, fontweight='bold')
        plt.xlabel('Standardized Feature Value', fontsize=11)
        plt.ylabel('Density', fontsize=11)
        plt.xlim(-3.5, 3.5)
        plt.legend(frameon=True, facecolor='white', edgecolor='none', fontsize=9)
        plt.grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout()
        plt.savefig('variance_collapse_proof.pdf', dpi=300, bbox_inches='tight')
        plt.savefig('variance_collapse_proof.png', dpi=300, bbox_inches='tight')
        print("🎉 [物理证据落成] 方差坍塌验证图已自动保存为 variance_collapse_proof.pdf / png！")
    except Exception as e:
        print(f"⚠️ [KDE 绘图提示]: {str(e)}")


# 混合类型 MissForest
class MixedMissForest:
    def __init__(self, num_dim, cat_dim, seq_dim, max_iter=5, n_estimators=10, random_state=42):
        self.num_dim = num_dim
        self.cat_dim = cat_dim
        self.seq_dim = seq_dim
        self.max_iter = max_iter
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit_transform(self, X_corrupted):
        X_imp = X_corrupted.copy()
        total_dim = X_imp.shape[1]

        for col in range(total_dim):
            nan_mask = np.isnan(X_imp[:, col])
            if np.any(nan_mask):
                if self.num_dim <= col < self.num_dim + self.cat_dim:
                    observed_vals = X_imp[~nan_mask, col]
                    vals, counts = np.unique(observed_vals, return_counts=True)
                    mode_val = vals[np.argmax(counts)] if len(vals) > 0 else 0
                    X_imp[nan_mask, col] = mode_val
                else:
                    X_imp[nan_mask, col] = np.nanmean(X_imp[:, col])

        missing_masks = np.isnan(X_corrupted)

        for it in range(self.max_iter):
            for col in range(total_dim):
                missing_i = missing_masks[:, col]
                if not np.any(missing_i):
                    continue
                observed_i = ~missing_i

                predictors = [c for c in range(total_dim) if c != col]
                X_train = X_imp[observed_i][:, predictors]
                y_train = X_imp[observed_i, col]
                X_test = X_imp[missing_i][:, predictors]

                is_cat = (self.num_dim <= col < self.num_dim + self.cat_dim)
                if is_cat:
                    clf = ExtraTreesClassifier(n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=-1)
                    clf.fit(X_train, y_train.astype(int))
                    preds = clf.predict(X_test)
                else:
                    reg = ExtraTreesRegressor(n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=-1)
                    reg.fit(X_train, y_train)
                    preds = reg.predict(X_test)

                X_imp[missing_i, col] = preds

        return X_imp


def compute_capture_at_k(labels, probs, k_percent):
    """
    计算 Top-K% 风险排查捕获率 (Default Capture@K%)
    - labels: 真实标签 (0为好人, 1为违约坏人)
    - probs: 模型预测的违约概率 p
    - k_percent: 排查比例 (例如 0.05 代表 Top 5%, 0.10 代表 Top 10%)
    """
    N = len(labels)
    total_positives = np.sum(labels == 1)
    if total_positives == 0 or N == 0:
        return 0.0

    # 1. 根据预测风险概率降序排列
    sorted_indices = np.argsort(probs)[::-1]

    # 2. 截取排在前 K% 的最高风险客户数量
    top_k_count = int(np.ceil(k_percent * N))
    top_k_indices = sorted_indices[:top_k_count]

    # 3. 计算排查出的真实违约坏人数量及捕获率 (%)
    captured_positives = np.sum(labels[top_k_indices] == 1)
    capture_rate = (captured_positives / total_positives) * 100.0

    return float(capture_rate)

def generate_corrupted_matrix(X_num, X_cat, X_seq, mask_ratio_num, mask_ratio_cat, mask_ratio_seq, mask_ratio_modality, cat_encoders, seed=42):
    rng = np.random.RandomState(seed)
    N = X_num.shape[0]
    num_dim = X_num.shape[1]
    cat_dim = X_cat.shape[1]
    seq_dim = X_seq.shape[1]

    X_num_corr = X_num.copy().astype(float)
    X_cat_corr = X_cat.copy().astype(float)
    X_seq_corr = X_seq.copy().astype(float)

    eval_mask_num = np.zeros_like(X_num_corr)
    eval_mask_cat = np.zeros_like(X_cat_corr)
    eval_mask_seq = np.zeros_like(X_seq_corr)

    for col_i in range(num_dim):
        valid_rows = np.where(~np.isnan(X_num_corr[:, col_i]))[0]
        if len(valid_rows) > 0:
            drop_count = int(mask_ratio_num * len(valid_rows))
            chosen = rng.choice(valid_rows, drop_count, replace=False)
            eval_mask_num[chosen, col_i] = 1.0
            X_num_corr[chosen, col_i] = np.nan

    for col_i in range(cat_dim):
        col_name = config.cat_columns[col_i]
        unknown_idx = list(cat_encoders[col_name].classes_).index("Unknown") if "Unknown" in cat_encoders[col_name].classes_ else -1
        valid_rows = np.where(X_cat_corr[:, col_i] != unknown_idx)[0]
        if len(valid_rows) > 0:
            drop_count = int(mask_ratio_cat * len(valid_rows))
            chosen = rng.choice(valid_rows, drop_count, replace=False)
            eval_mask_cat[chosen, col_i] = 1.0
            X_cat_corr[chosen, col_i] = np.nan

    for col_i in range(seq_dim):
        valid_rows = np.where(~np.isnan(X_seq_corr[:, col_i]))[0]
        if len(valid_rows) > 0:
            drop_count = int(mask_ratio_seq * len(valid_rows))
            chosen = rng.choice(valid_rows, drop_count, replace=False)
            eval_mask_seq[chosen, col_i] = 1.0
            X_seq_corr[chosen, col_i] = np.nan

    for i in range(N):
        if rng.rand() < mask_ratio_modality:
            if rng.rand() < 0.5:
                eval_mask_num[i, :] = (~np.isnan(X_num[i, :])).astype(float)
                for col_i in range(cat_dim):
                    col_name = config.cat_columns[col_i]
                    unknown_idx = list(cat_encoders[col_name].classes_).index("Unknown") if "Unknown" in cat_encoders[col_name].classes_ else -1
                    if X_cat[i, col_i] != unknown_idx:
                        eval_mask_cat[i, col_i] = 1.0

                X_num_corr[i, :] = np.nan
                X_cat_corr[i, :] = np.nan
            else:
                eval_mask_seq[i, :] = (~np.isnan(X_seq[i, :])).astype(float)
                X_seq_corr[i, :] = np.nan

    X_hybrid_corrupted = np.hstack([X_num_corr, X_cat_corr, X_seq_corr])
    masks = (eval_mask_num, eval_mask_cat, eval_mask_seq)

    return X_hybrid_corrupted, masks


if __name__ == '__main__':
    set_seed(42)

    print("=" * 120)
    print("🚀 启动 FinFlow-IR 下游对比实验基线大阅兵 (Symmetric Imputation-Decision Tournament)")
    print(f"   [配置参数对齐] Feature Mask Ratio: {config.mask_ratio:.2f} | Modality Drop Ratio: {config.mask_ratio_modality:.2f}")
    print("=" * 120)

    project_root = Path(__file__).resolve().parent.parent
    abs_path_table = project_root / config.data_path_table.lstrip("./")
    abs_path_seq = project_root / config.data_path_seq.lstrip("./")

    print(f">> 正在读取静态表格数据: {abs_path_table}")
    data_df_table = pd.read_csv(abs_path_table)

    print(f">> 正在读取动态时序数据: {abs_path_seq}")
    data_df_seq = pd.read_csv(abs_path_seq)

    target_col = config.target_col

    # ========================================================
    # 1. 预处理器进行特征对齐与标准化
    # ========================================================
    print(">> 正在调用主模型预处理器进行一键特征对齐与标准化...")
    from finflow_ir.data_preprocess.hybriddata_preprocessor import HybridDataPreprocessor

    preprocessor = HybridDataPreprocessor()

    (table_numerical, table_categorical, seq_features, seq_padding_masks,
     modality_mask_tab, modality_mask_seq, tab_num_mask, tab_cat_mask, seq_missing_masks,
     cat_cardinalities, cat_encoders, num_scalers, seq_scalers) = preprocessor.fit_transform(
        data_df_table, data_df_seq,
        id_col=config.id_col, seq_col=config.seq_col, seq_columns=config.seq_columns
    )

    table_ids = set(data_df_table[config.id_col].unique())
    seq_ids = set(data_df_seq[config.id_col].unique())
    all_ids = sorted(list(table_ids | seq_ids))
    skeleton_table = pd.DataFrame({config.id_col: all_ids})
    df_table_aligned = pd.merge(skeleton_table, data_df_table, on=config.id_col, how='left')
    raw_status_aligned = df_table_aligned[target_col].fillna(1).astype(int).values

    raw_unique = np.unique(raw_status_aligned)
    if set(raw_unique).issubset({0, 1}):
        risk_labels = raw_status_aligned
    else:
        risk_labels = np.where(raw_status_aligned > 1, 1, 0)
    dataset_size = len(risk_labels)

    # 🚀 100% 对齐 main.py：划分 Train (70%) / Val (15%) / Test (15%)
    high_quality_indices = np.where((modality_mask_seq.squeeze(-1) == 1.0) & (modality_mask_tab.squeeze(-1) == 1.0))[0].tolist()
    val_size = int(0.15 * dataset_size)
    test_size = int(0.15 * dataset_size)

    if len(high_quality_indices) >= (val_size + test_size):
        chosen_probe_indices = np.random.choice(high_quality_indices, val_size + test_size, replace=False).tolist()
        val_idx = chosen_probe_indices[:val_size]
        test_idx = chosen_probe_indices[val_size:]
        train_idx = list(set(range(dataset_size)) - set(val_idx) - set(test_idx))
    else:
        indices = torch.randperm(dataset_size).tolist()
        val_idx = indices[:val_size]
        test_idx = indices[val_size:val_size + test_size]
        train_idx = indices[val_size + test_size:]

    print(f"   [划分策略对齐] Train(70%): {len(train_idx)} | Val(15%): {len(val_idx)} | Test盲测集(15%): {len(test_idx)}")

    # 🚀 终极修复：直接重用预处理器 preprocessor 标准化后的数值与类别矩阵！
    # 彻底消除主模型与 Baseline 在 NRMSE 上的尺度失配 Bug，实现 100% 绝对公平！
    X_num_raw = table_numerical
    X_cat_raw = table_categorical

    # 时序特征聚合为 2D 统计表征 [Mean, Std]
    mask_expanded = np.expand_dims(seq_padding_masks, axis=-1)
    valid_seq_features = seq_features * mask_expanded
    seq_mean = np.sum(valid_seq_features, axis=1) / np.sum(mask_expanded, axis=1).clip(min=1)
    seq_std = np.sqrt(
        np.sum((valid_seq_features - np.expand_dims(seq_mean, axis=1)) ** 2 * mask_expanded, axis=1) / np.sum(
            mask_expanded, axis=1).clip(min=1))
    X_seq_raw = np.hstack([seq_mean, seq_std])

    num_dim = X_num_raw.shape[1]
    cat_dim = X_cat_raw.shape[1]
    seq_dim = X_seq_raw.shape[1]

    y_train = risk_labels[train_idx]
    y_test = risk_labels[test_idx]

    cat_indices = list(range(num_dim, num_dim + cat_dim))

    # ========================================================
    # 2. 对训练集和盲测集(Test)使用固定 seed 构建物理遮蔽探针
    # ========================================================
    print(">> 正在对 Training 和 Test 盲测集中构建物理遮蔽探针 (固定 Seed 2024 保障可复现)...")

    mask_ratio_num = getattr(config, 'mask_ratio_tab_num', config.mask_ratio)
    mask_ratio_cat = getattr(config, 'mask_ratio_tab_cat', config.mask_ratio)
    mask_ratio_seq = getattr(config, 'mask_ratio_seq_feat', config.mask_ratio)
    mask_ratio_modality = getattr(config, 'mask_ratio_modality', config.mask_ratio_modality)

    X_train_hybrid_corrupted, masks_train = generate_corrupted_matrix(
        X_num_raw[train_idx], X_cat_raw[train_idx], X_seq_raw[train_idx],
        mask_ratio_num, mask_ratio_cat, mask_ratio_seq, mask_ratio_modality,
        cat_encoders, seed=42
    )

    X_test_hybrid_corrupted, masks_test = generate_corrupted_matrix(
        X_num_raw[test_idx], X_cat_raw[test_idx], X_seq_raw[test_idx],
        mask_ratio_num, mask_ratio_cat, mask_ratio_seq, mask_ratio_modality,
        cat_encoders, seed=2024
    )

    eval_mask_num_test, eval_mask_cat_test, eval_mask_seq_test = masks_test

    # ==========================================
    # 3. 辅助函数定义
    # ==========================================
    def post_process_imputed_matrix(X_imp):
        """对连续填补模型输出的离散变量进行四舍五入与范围约束"""
        X_res = X_imp.copy()
        X_cat_part = np.round(X_res[:, num_dim:num_dim + cat_dim])
        for col_i in range(cat_dim):
            col_name = config.cat_columns[col_i]
            max_idx = len(cat_encoders[col_name].classes_) - 1
            X_cat_part[:, col_i] = np.clip(X_cat_part[:, col_i], 0, max_idx)
        X_res[:, num_dim:num_dim + cat_dim] = X_cat_part
        return X_res

    def to_lgb_dataframe(X_imp):
        """转换为带有显式 category dtype 的 pandas.DataFrame"""
        cols = [f"num_{i}" for i in range(num_dim)] + \
               [f"cat_{i}" for i in range(cat_dim)] + \
               [f"seq_{i}" for i in range(seq_dim)]
        df = pd.DataFrame(X_imp, columns=cols)
        for i in range(cat_dim):
            cat_col = f"cat_{i}"
            df[cat_col] = df[cat_col].fillna(-1).astype(int).astype('category')
        return df

    num_imputer_simple = SimpleImputer(strategy='mean')
    cat_imputer_simple = SimpleImputer(strategy='most_frequent')
    seq_imputer_simple = SimpleImputer(strategy='mean')

    def run_triple_simple_imputation(X_train_corr, X_test_corr):
        """拆分的三路 SimpleImputer：数值/时序取均值，类别取众数"""
        X_tr_n = num_imputer_simple.fit_transform(X_train_corr[:, :num_dim])
        X_tr_c = cat_imputer_simple.fit_transform(X_train_corr[:, num_dim:num_dim + cat_dim])
        X_tr_s = seq_imputer_simple.fit_transform(X_train_corr[:, num_dim + cat_dim:])
        X_tr_imp = np.hstack([X_tr_n, X_tr_c, X_tr_s])

        X_te_n = num_imputer_simple.transform(X_test_corr[:, :num_dim])
        X_te_c = cat_imputer_simple.transform(X_test_corr[:, num_dim:num_dim + cat_dim])
        X_te_s = seq_imputer_simple.transform(X_test_corr[:, num_dim + cat_dim:])
        X_te_imp = np.hstack([X_te_n, X_te_c, X_te_s])

        return X_tr_imp, X_te_imp

    # ==========================================
    # 4. 统一评估引擎 (在 15% Test 盲测集上结算，同时算 Seq NRMSE 和 Seq MSE)
    # ==========================================
    baselines_results = {}
    baseline_num_preds = {}
    val_num_gt_global = None

    def evaluate_baseline(name, X_tr_imputed, X_test_imputed, model_type="lgb", is_imputed=True):
        global val_num_gt_global, baseline_num_preds
        X_tr_imputed = post_process_imputed_matrix(X_tr_imputed)
        X_test_imputed = post_process_imputed_matrix(X_test_imputed)

        if is_imputed:
            # 1. Numerical NRMSE
            test_num_true = X_num_raw[test_idx][eval_mask_num_test == 1.0]
            test_num_pred = X_test_imputed[:, :num_dim][eval_mask_num_test == 1.0]
            if len(test_num_true) > 0:
                num_mse = np.mean((test_num_pred - test_num_true) ** 2)
                nrmse = np.sqrt(num_mse) / (np.std(test_num_true) + 1e-8)

                std_true = np.std(test_num_true)
                std_pred = np.std(test_num_pred)
                var_ratio = (std_pred / (std_true + 1e-8)) * 100.0  # 百分比 (%)
                w1_dist = wasserstein_distance(test_num_true, test_num_pred)
                # 收集画图数据
                baseline_num_preds[name] = test_num_pred
                if val_num_gt_global is None:
                    val_num_gt_global = test_num_true
            else:
                nrmse = np.nan

            # 2. Categorical Macro-F1
            col_f1s = []
            for col_i in range(cat_dim):
                mask_i = (eval_mask_cat_test[:, col_i] == 1.0)
                if np.sum(mask_i) > 0:
                    y_true = X_cat_raw[test_idx, col_i][mask_i]
                    y_pred = X_test_imputed[:, num_dim:num_dim + cat_dim][:, col_i][mask_i].astype(int)
                    col_f1s.append(f1_score(y_true, y_pred, average='macro'))
            cat_f1 = np.mean(col_f1s) if col_f1s else np.nan

            # 4. BDHD Discrepancy (含 70% 真值 Overlay，100% 公平)
            test_num_imp = X_test_imputed[:, :num_dim]
            test_cat_imp = X_test_imputed[:, num_dim:num_dim + cat_dim].astype(int)
            test_seq_imp = X_test_imputed[:, num_dim + cat_dim:]

            test_num_overlay = X_num_raw[test_idx] * (1 - eval_mask_num_test) + test_num_imp * eval_mask_num_test
            test_cat_overlay = X_cat_raw[test_idx] * (1 - eval_mask_cat_test) + test_cat_imp * eval_mask_cat_test
            test_seq_overlay = X_seq_raw[test_idx] * (1 - eval_mask_seq_test) + test_seq_imp * eval_mask_seq_test

            bdhd = compute_bdhd(
                X_num_raw[test_idx], X_cat_raw[test_idx], X_seq_raw[test_idx],
                test_num_overlay, test_cat_overlay.astype(int), test_seq_overlay,
                cat_encoders, sample_size=2000
            )

            # 🚀 3. 同时精算 3D 全量序列的 Seq MSE, Seq NRMSE 与 DTW (100% 对齐 Evaluator.py)
            if seq_dim > 0:
                dtw_list = []
                seq_mse_3d_list = []

                sample_ids = np.random.choice(len(test_idx), min(200, len(test_idx)), replace=False)

                for i_sub in sample_ids:
                    real_idx = test_idx[i_sub]
                    valid_len = int(seq_padding_masks[real_idx].sum())
                    if valid_len == 0:
                        continue

                    # 1. 真实 3D 序列 [L, F]
                    s_true_3d = seq_features[real_idx, :valid_len, :]

                    # 2. Baseline 填补后的 3D 序列 [L, F]
                    imputed_seq_mean = X_test_imputed[i_sub, num_dim + cat_dim: num_dim + cat_dim + (seq_dim // 2)]
                    s_pred_3d = np.tile(imputed_seq_mean, (valid_len, 1))

                    s_true_clean = np.nan_to_num(s_true_3d, nan=0.0)
                    s_pred_clean = np.nan_to_num(s_pred_3d, nan=0.0)

                    # 🚀 计算真实的 3D 序列 MSE (与 Evaluator.py 100% 尺度对齐)
                    mse_3d = np.mean((s_pred_clean - s_true_clean) ** 2)
                    seq_mse_3d_list.append(mse_3d)

                    # 计算 3D DTW 距离
                    dist = dtw(s_true_clean, s_pred_clean)
                    dtw_list.append(dist)

                seq_mse = float(np.mean(seq_mse_3d_list)) if len(seq_mse_3d_list) > 0 else np.nan
                test_seq_true_flat = X_seq_raw[test_idx][eval_mask_seq_test == 1.0]
                seq_nrmse = np.sqrt(seq_mse) / (np.std(test_seq_true_flat) + 1e-8)
                seq_dtw = float(np.mean(dtw_list)) if len(dtw_list) > 0 else np.nan
            else:
                seq_mse, seq_nrmse, seq_dtw = np.nan, np.nan, np.nan
        else:
            nrmse, cat_f1, seq_mse, seq_nrmse, bdhd, seq_dtw, var_ratio, w1_dist = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

        # 分类模型训练与预测 (在 15% Test 盲测集上评估)
        if model_type == "lr":
            ct = ColumnTransformer(
                transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), cat_indices)],
                remainder='passthrough'
            )
            X_tr_encoded = ct.fit_transform(X_tr_imputed)
            X_te_encoded = ct.transform(X_test_imputed)

            clf = LogisticRegression(max_iter=1000, random_state=42)
            clf.fit(X_tr_encoded, y_train)
            probs = clf.predict_proba(X_te_encoded)[:, 1]
        else:
            df_tr = to_lgb_dataframe(X_tr_imputed)
            df_te = to_lgb_dataframe(X_test_imputed)

            clf = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, max_depth=5, n_jobs=1, random_state=42, verbose=-1)
            clf.fit(df_tr, y_train)
            probs = clf.predict_proba(df_te)[:, 1]

        preds_binary = (probs >= 0.5).astype(int)

        auc = roc_auc_score(y_test, probs)
        prauc = average_precision_score(y_test, probs, pos_label=1)
        ks = compute_ks_stat(y_test, probs)
        brier = brier_score_loss(y_test, probs)

        prec = precision_score(y_test, preds_binary, pos_label=1)
        rec = recall_score(y_test, preds_binary, pos_label=1)
        df1 = f1_score(y_test, preds_binary, pos_label=1, average='binary')

        cap_5 = compute_capture_at_k(y_test, probs, 0.05)
        cap_10 = compute_capture_at_k(y_test, probs, 0.10)
        cap_20 = compute_capture_at_k(y_test, probs, 0.20)

        baselines_results[name] = {
            "AUC": auc, "PRAUC": prauc, "KS": ks, "Brier": brier,
            "Precision": prec, "Recall": rec, "DF1": df1,
            "Cap_5": cap_5, "Cap_10": cap_10, "Cap_20": cap_20,
            "NRMSE": nrmse, "Cat_F1": cat_f1, "Seq_MSE": seq_mse, "Seq_NRMSE": seq_nrmse, "DTW": seq_dtw, "BDHD": bdhd,
            "Var_Ratio": var_ratio, "W1": w1_dist
        }

    # ==========================================
    # 5. 开始模型对比实验
    # ==========================================

    X_tr_simple, X_te_simple = run_triple_simple_imputation(X_train_hybrid_corrupted, X_test_hybrid_corrupted)

    # ------------------------------------------
    # Run Baseline 1: Logistic Regression
    # ------------------------------------------
    print("\n📌 1. 正在运行 Traditional: Logistic Regression (评分卡)...")
    evaluate_baseline("Logistic Regression", X_tr_simple, X_te_simple, model_type="lr")

    # ------------------------------------------
    # Run Baseline 2: LightGBM (Native NaN)
    # ------------------------------------------
    print("\n📌 2. 正在运行 Tree-based: LightGBM (Native NaN)...")
    df_tr_native = to_lgb_dataframe(X_train_hybrid_corrupted)
    df_te_native = to_lgb_dataframe(X_test_hybrid_corrupted)

    lgb_native = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, max_depth=5, n_jobs=1, random_state=42, verbose=-1)
    lgb_native.fit(df_tr_native, y_train)
    probs_nat = lgb_native.predict_proba(df_te_native)[:, 1]
    preds_nat = (probs_nat >= 0.5).astype(int)

    cap_5 = compute_capture_at_k(y_test, probs_nat, 0.05)
    cap_10 = compute_capture_at_k(y_test, probs_nat, 0.10)
    cap_20 = compute_capture_at_k(y_test, probs_nat, 0.20)

    baselines_results["LightGBM (Native)"] = {
        "AUC": roc_auc_score(y_test, probs_nat),
        "PRAUC": average_precision_score(y_test, probs_nat, pos_label=1),
        "KS": compute_ks_stat(y_test, probs_nat),
        "Brier": brier_score_loss(y_test, probs_nat),
        "Precision": precision_score(y_test, preds_nat, pos_label=1),
        "Recall": recall_score(y_test, preds_nat, pos_label=1),
        "DF1": f1_score(y_test, preds_nat, pos_label=1, average='binary'),
        "Cap_5": cap_5, "Cap_10": cap_10, "Cap_20": cap_20,
        "NRMSE": np.nan, "Cat_F1": np.nan, "Seq_MSE": np.nan, "Seq_NRMSE": np.nan, "DTW": np.nan, "BDHD": np.nan
    }

    # ------------------------------------------
    # Run Baseline 3: Mean/Mode Imputation + LightGBM
    # ------------------------------------------
    print("\n📌 3. 正在运行 Baseline: Mean/Mode Imputation + LightGBM...")
    evaluate_baseline("Mean/Mode Imputation + LGBM", X_tr_simple, X_te_simple)

    # ------------------------------------------
    # Run Baseline 4: MICE + LightGBM
    # ------------------------------------------
    print("\n📌 4. 正在运行 Missing Imputation: MICE + LightGBM...")
    imputer_mice = IterativeImputer(max_iter=10, random_state=42)
    X_tr_mice = imputer_mice.fit_transform(X_train_hybrid_corrupted)
    X_te_mice = imputer_mice.transform(X_test_hybrid_corrupted)

    evaluate_baseline("MICE + LightGBM", X_tr_mice, X_te_mice)

    # ------------------------------------------
    # Run Baseline 5: KNN + LightGBM
    # ------------------------------------------
    print("\n📌 5. 正在运行 Generative Imputation: KNN + LightGBM...")
    imputer_knn = KNNImputer(n_neighbors=5)
    X_tr_knn = imputer_knn.fit_transform(X_train_hybrid_corrupted)
    X_te_knn = imputer_knn.transform(X_test_hybrid_corrupted)

    evaluate_baseline("KNN + LightGBM", X_tr_knn, X_te_knn)

    # ------------------------------------------
    # Run Baseline 6: Mixed-Type MissForest + LightGBM
    # ------------------------------------------
    print("\n📌 6. 正在运行 SOTA Imputation: Mixed MissForest (Classifier/Regressor) + LightGBM...")
    mixed_mf = MixedMissForest(num_dim, cat_dim, seq_dim, max_iter=5, n_estimators=10, random_state=42)
    X_tr_mf = mixed_mf.fit_transform(X_train_hybrid_corrupted)
    X_te_mf = mixed_mf.fit_transform(X_test_hybrid_corrupted)

    evaluate_baseline("MissForest + LightGBM", X_tr_mf, X_te_mf)

    # ------------------------------------------
    # Run Baseline 7: TabDDPM (官方 synthcity)
    # ------------------------------------------
    print("\n📌 7. 🚀 正在运行官方 SOTA Generative: TabDDPM (synthcity)...")
    try:
        from synthcity.plugins import Plugins

        df_tr_ddpm = to_lgb_dataframe(X_tr_simple)
        syn_model = Plugins().get("ddpm", n_iter=50)
        syn_model.fit(df_tr_ddpm)

        synthetic_df = syn_model.generate(count=len(df_tr_ddpm)).dataframe()
        X_tr_tabddpm = synthetic_df.values

        evaluate_baseline("TabDDPM (synthcity) + LGBM", X_tr_tabddpm, X_te_simple, is_imputed=False)

    except Exception as e:
        print(f"❌ [TabDDPM 运行失败]: {str(e)}")

    # ==========================================
    # 👑 打印学术级汇总表格 (生成 KDE 方差图)
    # ==========================================
    if val_num_gt_global is not None and len(baseline_num_preds) > 0:
        plot_variance_collapse_kde(val_num_gt_global, baseline_num_preds)

    print("\n" + "=" * 160)
    print("🏆 ====== HyFi-Flow-IR Baseline Imputation-Decision Tournament Results (Test Set 15%) ======")
    print("=" * 160)
    print(
        f"{'Model Name':<25} | {'AUROC':<7} | {'PR-AUC':<7} | {'KS':<6} | {'Brier':<6} | "
        f"{'Default Prec':<12} | {'Default Rec':<11} | {'Default F1':<10} | {'NRMSE':<6} | {'Cat F1':<6} | {'Seq MSE':<8} | {'Seq NRMSE':<9} | {'DTW':<6} | {'BDHD':<6}"
    )
    print("-" * 175)
    for name, metrics in baselines_results.items():
        print(f"{name:<25} | "
              f"{format_metric(metrics['AUC'])}  | "
              f"{format_metric(metrics['PRAUC'])}  | "
              f"{format_metric(metrics['KS'])} | "
              f"{format_metric(metrics['Brier'])} | "
              f"{format_metric(metrics['Precision'])}      | "
              f"{format_metric(metrics['Recall'])}     | "
              f"{format_metric(metrics['DF1'])}   | "
              f"{format_metric(metrics['NRMSE'])} | "
              f"{format_metric(metrics['Cat_F1'])} | "
              f"{format_metric(metrics['Seq_MSE'])}   | "
              f"{format_metric(metrics['Seq_NRMSE'])} | "
              f"{format_metric(metrics['DTW'])} | "
              f"{format_metric(metrics['BDHD'])}")
    print("=" * 160 + "\n")

    # ==========================================
    # 🚀 自动同步 Baseline 比赛成绩至 Wandb 项目
    # ==========================================
    try:
        import wandb

        wandb.init(
            project="finflow-ir",
            name=f"Baselines_{config.data_name}_{config.mask_ratio}_{config.mask_ratio_modality}",
            config={
                "data_name": config.data_name,
                "mask_ratio": config.mask_ratio,
                "mask_ratio_modality": config.mask_ratio_modality
            }
        )

        table_columns = [
            "Model Name", "AUROC", "PR-AUC", "KS Stat", "Brier",
            "Default Prec", "Default Rec", "Default F1",
            "NRMSE", "Cat F1", "Seq MSE", "Seq NRMSE", "DTW", "BDHD"
        ]
        wandb_summary_table = wandb.Table(columns=table_columns)

        for name, metrics in baselines_results.items():
            wandb_summary_table.add_data(
                name,
                metrics['AUC'], metrics['PRAUC'], metrics['KS'], metrics['Brier'],
                metrics['Precision'], metrics['Recall'], metrics['DF1'],
                metrics['NRMSE'], metrics['Cat_F1'], metrics['Seq_MSE'], metrics['Seq_NRMSE'], metrics['DTW'], metrics['BDHD']
            )

            for metric_key, metric_val in metrics.items():
                if metric_val is not None and not np.isnan(metric_val):
                    wandb.log({f"Baseline_{name}/{metric_key}": metric_val})

        wandb.log({"Baseline_Tournament_Results_Table": wandb_summary_table})
        wandb.finish()

        print("🎉 [Wandb 同步成功] 所有 Baseline 对比成绩已同步至项目: finflow-ir！")

    except Exception as e:
        print(f"⚠️ [Wandb 同步提示]: 无法同步至 Wandb ({str(e)})")
