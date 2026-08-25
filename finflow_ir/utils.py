import numpy as np
import torch
from config import config
from finflow_ir.data_preprocess.hybriddata_preprocessor import HybridDataPreprocessor
from finflow_ir.modules.hybrid_data_encoder import MaskedHybridDataEncoder
from finflow_ir.data_preprocess.masked_hybrid_dataset import MaskedHybridDataset
from finflow_ir.modules.vector_field import LatentRestorationVectorField
from finflow_ir.modules.hybrid_data_decoder import HybridDataDecoder
from finflow_ir.flow_matching_system import FlowMatchingSystem
import pandas as pd
from typing import Tuple
import torch.nn as nn


def create_system(df_table: pd.DataFrame, df_seq: pd.DataFrame):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 数据集与 Encoder/Decoder 初始化
    dataset, encoder, decoder = df_to_latent(df_table, df_seq)

    # 2. Vector Field 初始化
    # 如果你的 LatentRestorationVectorField 不需要传 device 参数，去掉 device 即可
    vector_field = LatentRestorationVectorField()

    # 4. 组装终极神明系统
    system = FlowMatchingSystem(
        encoder=encoder,
        decoder=decoder,
        vector_field=vector_field
        # ------------------w/o latent restoration----------------------------
        # vector_field=None
        # ------------------w/o latent restoration----------------------------
    ).to(device)

    return dataset, system


def df_to_latent(
        df_table: pd.DataFrame,
        df_seq: pd.DataFrame
) -> Tuple[MaskedHybridDataset, MaskedHybridDataEncoder, HybridDataDecoder]:
    preprocessor = HybridDataPreprocessor()

    # 🚨 核心修复 1：接收全新的 13 个返回值！
    (table_numerical, table_categorical, seq_features, seq_padding_masks,
     modality_mask_tab, modality_mask_seq, tab_num_mask, tab_cat_mask, seq_missing_masks,
     cat_cardinalities, cat_encoders, num_scalers, seq_scalers) = preprocessor.fit_transform(
        df_table,
        df_seq,
        id_col=config.id_col,
        seq_col=config.seq_col,
        seq_columns=config.seq_columns
    )

    # 更新全局维度配置
    config.table_num_dim = table_numerical.shape[1]
    config.table_cat_dim = table_categorical.shape[1] if table_categorical.shape[0] > 0 else 0
    config.seq_len = seq_features.shape[1]
    config.seq_dim = seq_features.shape[2]

    # 🚨 核心修复 2：将所有 5 种 Mask 喂给极度强大的 Dataset
    hbdataset = MaskedHybridDataset(
        table_num_features=table_numerical,
        table_cat_features=table_categorical,
        seq_features=seq_features,
        seq_padding_masks=seq_padding_masks,
        modality_mask_tab=modality_mask_tab,
        modality_mask_seq=modality_mask_seq,
        tab_num_mask=tab_num_mask,
        tab_cat_mask=tab_cat_mask,
        seq_missing_masks=seq_missing_masks,
        cat_cardinalities=cat_cardinalities,
        is_training=True  # 默认构造为训练集，支持随机 Mask
    )

    # 初始化 Encoder
    encoder = MaskedHybridDataEncoder(
        table_cat_dim=config.table_cat_dim,
        num_scalers=num_scalers,
        cat_encoders=cat_encoders,
        seq_scalers=seq_scalers,
        cat_cardinalities=cat_cardinalities,
        table_num_dim=config.table_num_dim,
        seq_feat_dim=config.seq_dim,
        seq_len=config.seq_len
    )

    # 初始化 Decoder
    decoder = HybridDataDecoder(
        table_cat_dim=config.table_cat_dim,
        cat_cardinalities=cat_cardinalities,
        table_num_dim=config.table_num_dim,
        seq_feat_dim=config.seq_dim,
        seq_len=config.seq_len
    )

    return hbdataset, encoder, decoder

def decode_output_to_labels(cat_encoders, cat_indices, cat_columns):
    decoded_results = {}
    for i, col_name in enumerate(cat_columns):
        pred_indices = cat_indices[:, i]
        if isinstance(pred_indices, torch.Tensor):
            pred_indices_np = pred_indices.detach().cpu().numpy().astype(int)
        else:
            pred_indices_np = np.array(pred_indices).astype(int)

        num_classes = len(cat_encoders[col_name].classes_)
        pred_indices_np = np.clip(pred_indices_np, 0, num_classes - 1)

        real_labels = cat_encoders[col_name].inverse_transform(pred_indices_np)
        decoded_results[col_name] = real_labels

    return decoded_results

def inverse_transform_table_num(num_scalers, fake_table_num, num_cols):
    restored_data = {}

    for i, col in enumerate(num_cols):
        if col == config.id_col:
            continue
        col_data = fake_table_num[:, i].reshape(-1, 1)
        scaler = num_scalers[col]
        original_data = scaler.inverse_transform(col_data)
        restored_data[col] = original_data.flatten()

    return restored_data


def inverse_transform_sequence(seq_scalers, seq_data_3d, seq_columns):
    batch_size, seq_len, num_feats = seq_data_3d.shape
    restored_seq = np.zeros_like(seq_data_3d)

    for f, col in enumerate(seq_columns):
        if col in seq_scalers:
            scaler = seq_scalers[col]
            feat_data = seq_data_3d[:, :, f].reshape(-1, 1)
            restored_feat = scaler.inverse_transform(feat_data).reshape(batch_size, seq_len)
            restored_seq[:, :, f] = restored_feat
        else:
            restored_seq[:, :, f] = seq_data_3d[:, :, f]

    return restored_seq


@torch.no_grad()
def generate_synthetic_minority(system, bad_guys_loader, target_count=40000):
    system.eval()
    synthetic_tables_num = []
    synthetic_tables_cat = []
    synthetic_sequences = []

    generated_so_far = 0
    device = next(system.parameters()).device

    # 循环生成，直到达到我们想要的坏人样本数
    while generated_so_far < target_count:
        for batch_dict in bad_guys_loader:
            if generated_so_far >= target_count:
                break

            # 🚨 1. 每次前向传播，由于 restore_latent 内部的 torch.randn_like，
            # 即使输入相同的坏人底座，也会通过流场生成完全不同、充满多样性的新坏人！
            _, out_num, out_cat_logits, out_seq, _ = system(batch_dict, mode='predict_and_impute')

            # 2. 将生成出来的离散特征 logits 转换为类别索引
            out_cat_preds = []
            for i in range(len(out_cat_logits)):
                preds = torch.argmax(out_cat_logits[i], dim=-1, keepdim=True)
                out_cat_preds.append(preds)
            out_cat = torch.cat(out_cat_preds, dim=-1)

            # 3. 收集生成的物理特征
            synthetic_tables_num.append(out_num.cpu().numpy())
            synthetic_tables_cat.append(out_cat.cpu().numpy())
            synthetic_sequences.append(out_seq.cpu().numpy())

            generated_so_far += out_num.shape[0]

    # 拼接并返回高保真的合成坏人数据集
    return (np.vstack(synthetic_tables_num)[:target_count],
            np.vstack(synthetic_tables_cat)[:target_count],
            np.vstack(synthetic_sequences)[:target_count])



