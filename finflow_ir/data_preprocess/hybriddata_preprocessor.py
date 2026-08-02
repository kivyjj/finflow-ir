import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pandas as pd
from typing import List, Tuple
from config import config
from pathlib import Path



class HybridDataPreprocessor:
    def __init__(self):
        self.table_scalers = {}
        self.cat_encoders = {}
        self.seq_scalers = {}
        self.feature_info = {}

    def fit_transform(self, df_table: pd.DataFrame, df_seq: pd.DataFrame, id_col: str, seq_col: str, seq_columns: List[str]):

        table_ids = set(df_table[id_col].unique()) if df_table is not None else set()
        seq_ids = set(df_seq[id_col].unique()) if df_seq is not None else set()
        all_ids = sorted(list(table_ids | seq_ids))
        id_to_index = {id: idx for idx, id in enumerate(all_ids)}
        N = len(all_ids)

        # 宏观模态级掩码 (整个模态是否缺失)
        modality_mask_tab = np.zeros((N, 1), dtype=np.float32)
        modality_mask_seq = np.zeros((N, 1), dtype=np.float32)

        # =========================================================
        # 1. 处理静态表格数据 (Tabular)
        # =========================================================
        skeleton_table = pd.DataFrame({id_col: all_ids})
        if df_table is not None:
            df_table_full = pd.merge(skeleton_table, df_table, on=id_col, how='left')

            # 使用任意一列来判断该模态是否整体存在 (这里假设第一个 num_col 是基础必有字段，或你可以根据业务调整)
            valid_tab_idx = df_table_full[df_table_full[config.num_columns[0]].notna()].index
            modality_mask_tab[valid_tab_idx] = 1.0

            table_numerical, table_categorical, tab_num_mask, tab_cat_mask, cat_cardinalities = \
                self.fit_transform_tabular_data(df_table_full, id_col)
        else:
            table_numerical = np.zeros((N, config.table_num_dim), dtype=np.float32)
            table_categorical = np.zeros((N, config.table_cat_dim), dtype=np.int32)
            tab_num_mask = np.zeros((N, config.table_num_dim), dtype=np.float32)
            tab_cat_mask = np.zeros((N, config.table_cat_dim), dtype=np.float32)
            cat_cardinalities = [2] * config.table_cat_dim

        # =========================================================
        # 2. 处理动态时序数据 (Sequence)
        # =========================================================
        if df_seq is not None:
            seq_features, seq_padding_masks, seq_missing_masks = \
                self.fit_transform_seq_data(all_ids, df_seq, id_col, id_to_index, seq_col, seq_columns)

            valid_seq_idx = np.where(seq_padding_masks.sum(axis=1) > 0)[0]
            modality_mask_seq[valid_seq_idx] = 1.0
        else:
            max_seq_len = config.max_seq_len
            seq_features = np.zeros((N, max_seq_len, len(seq_columns)), dtype=np.float32)
            seq_padding_masks = np.zeros((N, max_seq_len), dtype=np.float32)
            seq_missing_masks = np.zeros((N, max_seq_len, len(seq_columns)), dtype=np.float32)

        return (table_numerical, table_categorical, seq_features, seq_padding_masks,
                modality_mask_tab, modality_mask_seq, tab_num_mask, tab_cat_mask, seq_missing_masks,
                cat_cardinalities, self.cat_encoders, self.table_scalers, self.seq_scalers)

    def fit_transform_seq_data(self, common_ids, df_seq, id_col, id_to_index, seq_col, seq_columns):
        groups = df_seq.groupby(id_col)
        max_seq_len = groups.size().max()
        num_seq_features = len(seq_columns)

        seq_features = np.zeros((len(common_ids), max_seq_len, num_seq_features), dtype=np.float32)
        seq_padding_masks = np.zeros((len(common_ids), max_seq_len), dtype=np.float32)
        # 🚀 新增：特征级缺失掩码
        seq_missing_masks = np.zeros((len(common_ids), max_seq_len, num_seq_features), dtype=np.float32)

        for col in seq_columns:
            if col not in self.seq_scalers:
                valid_global_vals = df_seq[col].dropna().values.reshape(-1, 1)
                scaler = StandardScaler()
                if len(valid_global_vals) > 0:
                    scaler.fit(valid_global_vals)
                else:
                    scaler.fit(np.zeros((1, 1)))  # 修正了原版 np.zeros(1,1) 的形状警告
                self.seq_scalers[col] = scaler

        for id, group in groups:
            idx = id_to_index[id]
            group = group.sort_values(seq_col)
            seq_len = min(len(group), max_seq_len)
            seq_padding_masks[idx, :seq_len] = 1.0

            for f, col in enumerate(seq_columns):
                raw_values = group[col].values[:seq_len]

                # 🚀 记录特征级缺失：不是 NaN 的地方设为 1.0
                feat_valid_mask = (~np.isnan(raw_values)).astype(np.float32)
                seq_missing_masks[idx, :seq_len, f] = feat_valid_mask

                clean_values = np.nan_to_num(raw_values, nan=0.0)
                scaled = self.seq_scalers[col].transform(clean_values.reshape(-1, 1)).flatten()
                seq_features[idx, :seq_len, f] = scaled

        return seq_features, seq_padding_masks, seq_missing_masks

    def fit_transform_tabular_data(self, df_table_full, id_col):
        cat_cardinalities = []
        num_features_list = []
        cat_features_list = []

        # 获取纯净的、不包含 id_col 的真实业务列列表
        actual_num_cols = [c for c in config.num_columns if c != id_col]
        actual_cat_cols = [c for c in config.cat_columns if c != id_col]

        N = len(df_table_full)
        # 根据实际真正要处理的列数来初始化掩码矩阵
        tab_num_mask = np.zeros((N, len(actual_num_cols)), dtype=np.float32)
        tab_cat_mask = np.zeros((N, len(actual_cat_cols)), dtype=np.float32)

        # -----------------------------------------------
        # 数值型特征处理
        # -----------------------------------------------
        for write_idx, col in enumerate(actual_num_cols):
            raw_series = df_table_full[col]

            # 记录缺失情况：非 NaN 的设为 1.0
            tab_num_mask[:, write_idx] = raw_series.notna().astype(np.float32)

            # 填 0 后提取
            vals = raw_series.fillna(0.0).values.reshape(-1, 1)

            # 🚨 防爆优化：只用非 NaN 的真实数据去 fit！
            scaler = StandardScaler()
            valid_vals = raw_series.dropna().values.reshape(-1, 1)
            if len(valid_vals) > 0:
                scaler.fit(valid_vals)
            else:
                scaler.fit(np.zeros((1, 1)))

            scaled = scaler.transform(vals)
            num_features_list.append(scaled)
            self.table_scalers[col] = scaler
            self.feature_info[f'table_num_{col}'] = 'numerical'

        # -----------------------------------------------
        # 类别型特征处理
        # -----------------------------------------------
        for write_idx, col in enumerate(actual_cat_cols):
            raw_series = df_table_full[col]

            # 记录缺失情况：非 NaN 的设为 1.0
            tab_cat_mask[:, write_idx] = raw_series.notna().astype(np.float32)

            temp_series = raw_series.fillna("Unknown").astype(str)
            encoder = LabelEncoder()
            encoded = encoder.fit_transform(temp_series)

            cat_features_list.append(encoded.reshape(-1, 1))
            self.cat_encoders[col] = encoder
            cat_cardinalities.append(len(encoder.classes_))
            self.feature_info[f'table_cat_{col}'] = 'categorical'

        table_numerical = np.hstack(num_features_list) if num_features_list else np.array([])
        table_categorical = np.hstack(cat_features_list) if cat_features_list else np.array([])

        return table_numerical, table_categorical, tab_num_mask, tab_cat_mask, cat_cardinalities

def preprocess_home_credit(data_dir: str, output_dir: str, sample_size: int = 50000):
    print("=" * 60)
    print(f"🚀 开始 Home Credit 数据集瘦身与对齐逻辑 (目标样本数: {sample_size})")
    print("=" * 60)

    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # ==========================================
    # 1. 定义我们精选的特征列
    # ==========================================
    id_col = 'SK_ID_CURR'
    target_col = 'TARGET'
    seq_col = 'MONTHS_BALANCE'

    tabular_num_cols = [
        'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3',
        'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY',
        'DAYS_BIRTH', 'DAYS_EMPLOYED', 'DAYS_ID_PUBLISH'
    ]

    tabular_cat_cols = [
        'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
        'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS',
        'OCCUPATION_TYPE'
    ]

    seq_cols = [
        'AMT_BALANCE', 'AMT_CREDIT_LIMIT_ACTUAL', 'AMT_DRAWINGS_ATM_CURRENT',
        'AMT_DRAWINGS_CURRENT', 'AMT_PAYMENT_TOTAL_CURRENT', 'CNT_DRAWINGS_CURRENT',
        'SK_DPD'
    ]

    # ==========================================
    # 2. 读取并采样 application_train.csv
    # ==========================================
    app_file = data_path / 'application_train.csv'
    print(f">> 正在读取静态表格: {app_file}")
    df_app = pd.read_csv(app_file)

    # 严格筛选我们需要的特征
    keep_tabular_cols = [id_col, target_col] + tabular_num_cols + tabular_cat_cols
    df_app = df_app[keep_tabular_cols]

    # 进行 365243 异常工龄清洗 (Home Credit 中的经典占位符，将其设为 NaN 更加符合真实缺失情况)
    if 'DAYS_EMPLOYED' in df_app.columns:
        df_app['DAYS_EMPLOYED'] = df_app['DAYS_EMPLOYED'].replace(365243, np.nan)

    # 随机采样指定数量的用户
    print(f">> 正在进行随机采样 (样本数: {sample_size})...")
    sampled_df_app = df_app.sample(n=sample_size, random_state=42).reset_index(drop=True)
    sampled_ids = set(sampled_df_app[id_col].unique())

    # ==========================================
    # 3. 读取、清洗并对齐时序数据 credit_card_balance.csv
    # ==========================================
    cc_file = data_path / 'credit_card_balance.csv'
    print(f">> 正在分块读取并过滤大型时序数据: {cc_file}")

    # 因为时序文件较大，使用 chunksize 分块读取，只捞取被采样的 5万 用户的数据
    chunks = []
    keep_seq_cols = [id_col, seq_col] + seq_cols
    for chunk in pd.read_csv(cc_file, usecols=keep_seq_cols, chunksize=100000):
        filtered_chunk = chunk[chunk[id_col].isin(sampled_ids)]
        chunks.append(filtered_chunk)

    df_cc_filtered = pd.concat(chunks, axis=0).reset_index(drop=True)

    # 限制时序长度：信用卡历史可能极长，我们限制每个客户最多保留最近的 24 个月
    print(">> 正在截断历史，保留最近的 24 个月...")
    df_cc_filtered = df_cc_filtered.sort_values([id_col, seq_col])
    df_cc_filtered = df_cc_filtered.groupby(id_col).tail(24).reset_index(drop=True)

    # ==========================================
    # 4. 保存瘦身对齐后的文件
    # ==========================================
    out_app_file = out_path / 'sub_application_train.csv'
    out_cc_file = out_path / 'sub_credit_card_balance.csv'

    print(f">> 正在保存对齐后的表格数据 ({len(sampled_df_app)} 行) 至: {out_app_file}")
    sampled_df_app.to_csv(out_app_file, index=False)

    print(f">> 正在保存对齐后的时序数据 ({len(df_cc_filtered)} 行) 至: {out_cc_file}")
    df_cc_filtered.to_csv(out_cc_file, index=False)

    print("\n🎉 数据预处理瘦身圆满完成！")
    print("=" * 60)


if __name__ == '__main__':
    preprocess_home_credit(
        data_dir=config.HOME_CREDIT_INPUT,
        output_dir=config.HOME_CREDIT_OUTPUT,
        sample_size=config.SAMPLE_SIZE
    )
