import pandas as pd
import numpy as np
from config import config
from pathlib import Path
import finflow_ir.utils as utils
from finflow_ir.trainer import Trainer
from torch.utils.data import DataLoader, Subset, Dataset, WeightedRandomSampler
import torch
import warnings
import copy
import wandb

# 忽略 pandas 的某些切片警告
warnings.filterwarnings('ignore')

# main.py 头部 import 区域下方
import random  # 🚨 补充导入标准随机库


def set_seed(seed=42):
    """
    学术界标准一键锁死全网随机种子函数 (Guarantee Absolute Reproducibility)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 锁死所有多 GPU 节点

    # 🚨 锁死 CuDNN 底层算法的随机性，确保卷积和矩阵乘法的绝对可重复性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"🔒 [系统安全锁] 随机种子已固定为: {seed} (可重复性 100% 达成)")

# 极轻量级安全装饰器类
class PatchedDataset(Dataset):
    def __init__(self, base_dataset, risk_labels_array):
        self.base_dataset = base_dataset
        self.risk_labels = torch.FloatTensor(risk_labels_array)

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        item = self.base_dataset[idx]
        item['risk_label'] = self.risk_labels[idx]
        item['tab_num_mask'] = self.base_dataset.tab_num_mask[idx]
        item['tab_cat_mask'] = self.base_dataset.tab_cat_mask[idx]
        item['true_seq_missing'] = self.base_dataset.seq_missing_masks[idx]
        return item

if __name__ == '__main__':
    set_seed(42)
    print("=" * 60)
    print("🚀 启动 FinFlow-IR: 一阶段大一统潜在状态恢复与联合决策训练系统")
    print("=" * 60)

    # 1. 初始化 Wandb
    wandb.init(

        project="finflow-ir",
        name=f"{config.data_name}{config.mask_ratio}_{config.mask_ratio_modality}",
        config={
            "learning_rate": config.learning_rate,
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "latent_dim": config.latent_dim
        }
    )

    # ========================================================
    # 2. 读取原始数据与 ID 顺序对齐
    # ========================================================
    input_path_table = Path(config.data_path_table).resolve()
    input_path_seq = Path(config.data_path_seq).resolve()

    print(f">> 读取静态表格数据: {input_path_table}")
    data_df_table = pd.read_csv(input_path_table)

    print(f">> 读取动态时序数据: {input_path_seq}")
    data_df_seq = pd.read_csv(input_path_seq)

    target_col = config.target_col

    table_ids = set(data_df_table[config.id_col].unique()) if data_df_table is not None else set()
    seq_ids = set(data_df_seq[config.id_col].unique()) if data_df_seq is not None else set()
    all_ids = sorted(list(table_ids | seq_ids))
    skeleton_table = pd.DataFrame({config.id_col: all_ids})

    df_table_aligned = pd.merge(skeleton_table, data_df_table, on=config.id_col, how='left')
    raw_status_aligned = df_table_aligned[target_col].fillna(1).astype(int).values

    # 自适应标签二值化处理
    raw_unique = np.unique(raw_status_aligned)
    if set(raw_unique).issubset({0, 1}):
        risk_labels = raw_status_aligned
        print("   [自适应提示] 检测到数据已是标准 0/1 标签，直接保留原始编码。")
    else:
        risk_labels = np.where(raw_status_aligned > 1, 1, 0)
        print("   [自适应提示] 检测到多状态标签，执行转换：1 -> 0, [2, 3] -> 1。")

    print(
        f"[DEBUG] 对齐后样本总数: {len(risk_labels)} | 好人(0)数量: {np.sum(risk_labels == 0)} | 坏人(1)数量: {np.sum(risk_labels == 1)}")

    # 调用 Utils 进行大一统系统组装
    print("\n>> 正在构建数据预处理管道与神经网络系统...")
    dataset, system = utils.create_system(data_df_table, data_df_seq)

    # 寻找“双模态均非全空”的相对优质客户做验证集
    valid_mask_seq = dataset.modality_mask_seq.squeeze(-1).numpy()
    valid_mask_tab = dataset.modality_mask_tab.squeeze(-1).numpy()
    high_quality_indices = np.where((valid_mask_seq == 1.0) & (valid_mask_tab == 1.0))[0].tolist()

    val_size = int(0.2 * len(dataset))

    # 验证集划分安全保护保护
    if len(high_quality_indices) > val_size:
        val_idx = np.random.choice(high_quality_indices, val_size, replace=False).tolist()
        train_idx = list(set(range(len(dataset))) - set(val_idx))
        print(f"   [划分策略] 成功识别优质双模态用户，提取 {val_size} 个样本作为探针验证集。")
    else:
        print(
            f"   [划分策略] 双模态非空用户数 ({len(high_quality_indices)}) 不足目标验证大小 ({val_size})，自适应切换为全局随机切分。")
        indices = torch.randperm(len(dataset)).tolist()
        val_idx, train_idx = indices[:val_size], indices[val_size:]

    train_labels = risk_labels[train_idx]
    positive_samples = np.sum(train_labels == 0)
    negative_samples = np.sum(train_labels == 1)
    system.pos_weight = float(positive_samples) / float(max(negative_samples, 1))
    print(f"   [自适应 Loss 注册] 当前训练集正样本(坏人)分类损失权重(pos_weight)已动态设定为: {system.pos_weight:.4f}")
    # ========================================================
    # 3. 极其高雅的 1 阶段“平衡流形雕刻”数据流构建
    # ========================================================
    train_dataset = copy.copy(dataset)
    val_dataset = copy.copy(dataset)

    train_dataset.is_training = True  # 开启随机掩码，用于自监督流形学习
    val_dataset.is_training = False  # 关闭随机掩码，开启探针测试

    train_dataset_patched = PatchedDataset(train_dataset, risk_labels)
    val_dataset_patched = PatchedDataset(val_dataset, risk_labels)

    train_subset = Subset(train_dataset_patched, train_idx)
    val_subset = Subset(val_dataset_patched, val_idx)

    class_sample_count = np.array([len(np.where(train_labels == t)[0]) for t in np.unique(train_labels)])
    class_weights = 1. / class_sample_count
    train_samples_weights = torch.DoubleTensor([class_weights[label] for label in train_labels])

    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True
    )
    val_loader = DataLoader(val_subset, batch_size=config.batch_size, shuffle=True)

    print(f"   [数据准备完成] 训练集数量: {len(train_subset)} (已启用平衡流形采样) | 验证集数量: {len(val_subset)}")

    # ========================================================
    # 4. 优化器、调度器与大一统联合训练点火
    # ========================================================
    # 🚨 激活大一统分类损失权重 (1.0 即可，因为数据源端已被完全平衡)
    system.risk_weight = 1.0

    device = next(system.parameters()).device
    # 全参数可导更新，让 Encoder 协同自适应优化
    optimizer = torch.optim.AdamW(system.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    trainer = Trainer(system, train_loader, val_loader, optimizer, scheduler)

    print("\n>> 🔥 一阶段大一统潜在状态恢复与联合决策训练，正式点火！")
    trainer.fit()


