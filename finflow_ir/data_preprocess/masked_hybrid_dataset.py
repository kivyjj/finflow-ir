import torch
from torch.utils.data import Dataset
import numpy as np
from config import config
class MaskedHybridDataset(Dataset):
    def __init__(self,
                 table_num_features: np.ndarray,
                 table_cat_features: np.ndarray,
                 seq_features: np.ndarray,
                 seq_padding_masks: np.ndarray,
                 modality_mask_tab: np.ndarray,
                 modality_mask_seq: np.ndarray,
                 tab_num_mask: np.ndarray,
                 tab_cat_mask: np.ndarray,
                 seq_missing_masks: np.ndarray,
                 cat_cardinalities: list,
                 # 🚨 新增：自监督随机掩码的超参数
                 mask_ratio_tab_num: float = config.mask_ratio,
                 mask_ratio_tab_cat: float = config.mask_ratio,
                 mask_ratio_seq_feat: float = config.mask_ratio,
                 mask_ratio_modality: float = config.mask_ratio_modality,  # 随机丢弃一整个模态的概率
                 is_training: bool = True):

        self.table_num_features = torch.FloatTensor(table_num_features)
        self.table_cat_features = torch.tensor(table_cat_features, dtype=torch.long)
        self.seq_features = torch.FloatTensor(seq_features)

        self.seq_padding_masks = torch.FloatTensor(seq_padding_masks)
        self.modality_mask_tab = torch.FloatTensor(modality_mask_tab)
        self.modality_mask_seq = torch.FloatTensor(modality_mask_seq)
        self.tab_num_mask = torch.FloatTensor(tab_num_mask)
        self.tab_cat_mask = torch.FloatTensor(tab_cat_mask)
        self.seq_missing_masks = torch.FloatTensor(seq_missing_masks)

        self.cat_cardinalities = torch.tensor(cat_cardinalities, dtype=torch.long)
        self.num_cols_count = table_num_features.shape[1]

        self.mask_ratios = {
            'tab_num': mask_ratio_tab_num,
            'tab_cat': mask_ratio_tab_cat,
            'seq_feat': mask_ratio_seq_feat,
            'modality': mask_ratio_modality
        }
        self.is_training = is_training

    def __len__(self):
        return len(self.table_num_features)

    def __getitem__(self, idx):
        # 1. 抓取真实的特征和天然的缺失 Mask
        t_num = self.table_num_features[idx].clone()
        t_cat = self.table_cat_features[idx].clone()
        s_feat = self.seq_features[idx].clone()

        # 真实世界的掩码 (1=存在, 0=真实缺失)
        mask_t_num = self.tab_num_mask[idx].clone()
        mask_t_cat = self.tab_cat_mask[idx].clone()
        mask_s_feat = self.seq_missing_masks[idx].clone()
        mod_mask_tab = self.modality_mask_tab[idx].clone()
        mod_mask_seq = self.modality_mask_seq[idx].clone()

        # ========================================================
        # 2. 🚨 【动态随机遮盖 (Dynamic Random Masking)】 🚨
        # 只有在 Training 阶段才人为搞破坏，强迫网络学习 Imputation
        # ========================================================
        eval_mask_t_num = torch.ones_like(mask_t_num)
        eval_mask_t_cat = torch.ones_like(mask_t_cat)
        eval_mask_s_feat = torch.zeros_like(mask_s_feat)

        if self.is_training:
            # A. 特征级别的随机遮盖 (在原来真实存在的特征上，按概率抹掉)
            # 通过生成均匀分布随机数，只有当随机数 > mask_ratio 时才保留
            rand_t_num = torch.rand(mask_t_num.shape)
            mask_t_num = mask_t_num * (rand_t_num > self.mask_ratios['tab_num']).float()

            rand_t_cat = torch.rand(mask_t_cat.shape)
            mask_t_cat = mask_t_cat * (rand_t_cat > self.mask_ratios['tab_cat']).float()

            rand_s_feat = torch.rand(mask_s_feat.shape)
            mask_s_feat = mask_s_feat * (rand_s_feat > self.mask_ratios['seq_feat']).float()

            # B. 模态级别的随机遮盖 (直接模拟某个人交白卷的情况)
            if torch.rand(1).item() < self.mask_ratios['modality']:
                mod_mask_tab *= 0.0
                mask_t_num *= 0.0
                mask_t_cat *= 0.0

            if torch.rand(1).item() < self.mask_ratios['modality']:
                mod_mask_seq *= 0.0
                mask_s_feat *= 0.0
        else:
            eval_drop_rate = 0.10
            # tabular num
            rand_t_num = torch.rand(mask_t_num.shape)
            eval_mask_t_num = mask_t_num * (rand_t_num <= eval_drop_rate).float()
            mask_t_num = mask_t_num * (rand_t_num > eval_drop_rate).float()
            # tabular cat
            rand_t_cat = torch.rand(mask_t_cat.shape)
            eval_mask_t_cat = mask_t_cat * (rand_t_cat <= eval_drop_rate).float()
            mask_t_cat = mask_t_cat * (rand_t_cat > eval_drop_rate).float()
            # sequence
            rand_s_feat = torch.rand(mask_s_feat.shape)
            eval_mask_s_feat = mask_s_feat * (rand_s_feat <= eval_drop_rate).float()
            mask_s_feat = mask_s_feat * (rand_s_feat > eval_drop_rate).float()
        # ========================================================
        # 3. 构造最终字典返回给 DataLoader
        # ========================================================
        # 注意：这里我们返回的仍然是“脏数据(带有0或Unknown)”和“掩码”。
        # 真正在网络里替换成 [MASK] Token 的操作，必须交给神经网络的前向传播 (forward) 去做。

        return {
            'table_num': t_num,
            'table_cat': t_cat,
            'sequence': s_feat,
            'seq_padding_mask': self.seq_padding_masks[idx],  # 长度限制掩码 (永远不变)

            # 以下是极其丰满的缺失指示器矩阵，指导模型去填补哪些地方
            'mask_tab_num': mask_t_num,
            'mask_tab_cat': mask_t_cat,
            'mask_seq_feat': mask_s_feat,
            'mod_mask_tab': mod_mask_tab,
            'mod_mask_seq': mod_mask_seq,

            'eval_mask_t_num': eval_mask_t_num,
            'eval_mask_t_cat': eval_mask_t_cat,
            'eval_mask_s_feat': eval_mask_s_feat,

            # Ground Truth (供重构 Loss 计算使用)
            # 我们把那些没被随机破坏的原始纯净数据也返回去，供算 Loss 时对答案！
            'gt_table_num': self.table_num_features[idx],
            'gt_table_cat': self.table_cat_features[idx],
            'gt_sequence': self.seq_features[idx],
        }
