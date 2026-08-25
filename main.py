import pandas as pd
import numpy as np
from config import config
from pathlib import Path
import finflow_ir.utils as utils
from finflow_ir.trainer import Trainer
from torch.utils.data import DataLoader, Subset, Dataset
import torch
import warnings
import copy
import wandb
import random

warnings.filterwarnings('ignore')


def set_seed(seed=42):
    """
    学术界标准一键锁死全网随机种子函数 (Guarantee Absolute Reproducibility)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"🔒 [系统安全锁] 随机种子已固定为: {seed} (可重复性 100% 达成)")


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
    print("🚀 启动 HyFi-Flow-IR: 一阶段大一统潜在状态恢复与联合决策训练系统")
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

    print(f"[DEBUG] 对齐后样本总数: {len(risk_labels)} | 好人(0)数量: {np.sum(risk_labels == 0)} | 坏人(1)数量: {np.sum(risk_labels == 1)}")

    # 构建预处理管道与系统
    print("\n>> 正在构建数据预处理管道与神经网络系统...")
    dataset, system = utils.create_system(data_df_table, data_df_seq)

    # 寻找“双模态均非全空”的相对优质客户做验证集与测试集
    valid_mask_seq = dataset.modality_mask_seq.squeeze(-1).numpy()
    valid_mask_tab = dataset.modality_mask_tab.squeeze(-1).numpy()
    high_quality_indices = np.where((valid_mask_seq == 1.0) & (valid_mask_tab == 1.0))[0].tolist()

    total_len = len(dataset)
    val_size = int(0.15 * total_len)   # 15% 验证集 (用于 Early Stopping 保存模型)
    test_size = int(0.15 * total_len)  # 15% 测试集 (用于最终盲测评估)

    # 🚀 学术规范划分策略：Train (70%) / Val (15%) / Test (15%)
    if len(high_quality_indices) >= (val_size + test_size):
        chosen_probe_indices = np.random.choice(high_quality_indices, val_size + test_size, replace=False).tolist()
        val_idx = chosen_probe_indices[:val_size]
        test_idx = chosen_probe_indices[val_size:]
        train_idx = list(set(range(total_len)) - set(val_idx) - set(test_idx))
        print(f"   [划分策略] 提取 {val_size} 个样本做 Val 集, {test_size} 个样本做 Test 盲测集。")
    else:
        indices = torch.randperm(total_len).tolist()
        val_idx = indices[:val_size]
        test_idx = indices[val_size:val_size + test_size]
        train_idx = indices[val_size + test_size:]
        print(f"   [划分策略] 随机切换为 Train/Val/Test 3-Split 切分。")

    train_labels = risk_labels[train_idx]
    positive_samples = np.sum(train_labels == 0)
    negative_samples = np.sum(train_labels == 1)
    raw_pos_weight = float(positive_samples) / float(max(negative_samples, 1))
    system.pos_weight = min(20.0, raw_pos_weight)
    print(f"   [自适应 Loss 注册] 当前训练集坏人分类损失权重(pos_weight)已设定为: {system.pos_weight:.4f}")

    # ========================================================
    # 3. 构造的数据流 (Train/Val/Test 隔离)
    # ========================================================
    train_dataset = copy.copy(dataset)
    val_dataset = copy.copy(dataset)
    test_dataset = copy.copy(dataset)

    train_dataset.is_training = True   # 开启随机物理掩码
    val_dataset.is_training = False   # 固定物理掩码，测试验证集
    test_dataset.is_training = False  # 固定物理掩码，测试盲测集

    train_dataset_patched = PatchedDataset(train_dataset, risk_labels)
    val_dataset_patched = PatchedDataset(val_dataset, risk_labels)
    test_dataset_patched = PatchedDataset(test_dataset, risk_labels)

    train_subset = Subset(train_dataset_patched, train_idx)
    val_subset = Subset(val_dataset_patched, val_idx)
    test_subset = Subset(test_dataset_patched, test_idx)

    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True
    )
    # 🚀 核心优化：验证集与测试集的 shuffle 必须设为 False，保证评估结果幂等平滑！
    val_loader = DataLoader(val_subset, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_subset, batch_size=config.batch_size, shuffle=False)

    print(f"   [数据准备完成] 训练集: {len(train_subset)} | 验证集: {len(val_subset)} | 测试盲测集: {len(test_subset)}")

    # ========================================================
    # 4. 优化器、调度器与 Trainer 实例化
    # ========================================================
    system.risk_weight = 1.0

    optimizer = torch.optim.AdamW(system.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    # 🚀 传入 test_loader 进行训练后的终极盲测评估
    trainer = Trainer(
        system=system,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler
    )

    print("\n>> 🔥 一阶段大一统潜在状态恢复与联合决策训练，正式点火！")
    # 运行 fit()，会在训练完成后自动加载最高损失/最高性能的 Checkpoint，在 test_loader 上输出最终盲测成绩！
    final_test_metrics = trainer.fit()

    print("\n👑 [最终测试盲测集 Final Test Metrics 汇总包]:")
    for k, v in final_test_metrics.items():
        print(f"   - {k}: {v:.4f}")
