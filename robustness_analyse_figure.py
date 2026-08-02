import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

# 设置学术论文绘图风格
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['grid.color'] = '#e0e0e0'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.7

# 1. 准备数据
missing_ratios = ['10%/5%', '20%/10%', '30%/20%', '50%/30%']
x = np.arange(len(missing_ratios))

# 各模型指标数据
ff_auroc  = [0.7195, 0.7199, 0.7206, 0.7145]
ff_ks     = [0.3263, 0.3354, 0.3330, 0.3197]
ff_rec    = [0.5680, 0.5760, 0.5139, 0.5535]
ff_f1     = [0.2378, 0.2428, 0.2489, 0.2344]

lgb_auroc = [0.7195, 0.7245, 0.7015, 0.6856]
lgb_ks    = [0.3263, 0.3322, 0.2933, 0.2637]
lgb_rec   = [0.0073, 0.0061, 0.0097, 0.0000]
lgb_f1    = [0.0143, 0.0120, 0.0097, 0.0000]

mice_auroc = [0.7195, 0.7175, 0.6962, 0.6802]
mice_ks    = [0.3263, 0.3306, 0.2940, 0.2653]
mice_rec   = [0.0085, 0.0012, 0.0061, 0.0012]
mice_f1    = [0.0167, 0.0024, 0.0061, 0.0024]

mf_auroc  = [0.7195, 0.7213, 0.6927, 0.6637]
mf_ks     = [0.3263, 0.3288, 0.2835, 0.2372]
mf_rec    = [0.0073, 0.0024, 0.0024, 0.0012]
mf_f1     = [0.0144, 0.0048, 0.0024, 0.0024]

# 2. 创建 2x2 画布
fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True)

# 学术颜色配置
c_ff   = '#d62728'  # 醒目红 (Ours)
c_lgb  = '#1f77b4'  # 科技蓝
c_mice = '#2ca02c'  # 森林绿
c_mf   = '#9467bd'  # 紫色

# (a) AUROC
axes[0, 0].plot(x, ff_auroc, '*-', color=c_ff, label='FinFlow-IR (Ours)', linewidth=2.5, markersize=9)
axes[0, 0].plot(x, lgb_auroc, 'o--', color=c_lgb, label='LGBM Native', linewidth=1.8, markersize=6)
axes[0, 0].plot(x, mice_auroc, 's--', color=c_mice, label='MICE + LGBM', linewidth=1.8, markersize=6)
axes[0, 0].plot(x, mf_auroc, '^--', color=c_mf, label='MissForest + LGBM', linewidth=1.8, markersize=6)
axes[0, 0].set_title('(a) AUROC (↑)', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('Score', fontsize=11)
axes[0, 0].set_ylim(0.65, 0.735)
axes[0, 0].grid(True)
axes[0, 0].legend(frameon=True, facecolor='white', edgecolor='none', fontsize=9.5, loc='lower left')

# (b) KS Statistic
axes[0, 1].plot(x, ff_ks, '*-', color=c_ff, label='FinFlow-IR (Ours)', linewidth=2.5, markersize=9)
axes[0, 1].plot(x, lgb_ks, 'o--', color=c_lgb, label='LGBM Native', linewidth=1.8, markersize=6)
axes[0, 1].plot(x, mice_ks, 's--', color=c_mice, label='MICE + LGBM', linewidth=1.8, markersize=6)
axes[0, 1].plot(x, mf_ks, '^--', color=c_mf, label='MissForest + LGBM', linewidth=1.8, markersize=6)
axes[0, 1].set_title('(b) KS Statistic (↑)', fontsize=12, fontweight='bold')
axes[0, 1].set_ylim(0.23, 0.35)
axes[0, 1].grid(True)

# (c) Default Recall (带画中画放大 Zoom Inset)
axes[1, 0].plot(x, ff_rec, '*-', color=c_ff, label='FinFlow-IR (Ours)', linewidth=2.5, markersize=9)
axes[1, 0].plot(x, lgb_rec, 'o--', color=c_lgb, label='LGBM Native', linewidth=1.8, markersize=6)
axes[1, 0].plot(x, mice_rec, 's--', color=c_mice, label='MICE + LGBM', linewidth=1.8, markersize=6)
axes[1, 0].plot(x, mf_rec, '^--', color=c_mf, label='MissForest + LGBM', linewidth=1.8, markersize=6)
axes[1, 0].set_title('(c) Default Recall (↑)', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Missingness Protocol ($r_{feat} \,/\, r_{struct}$)', fontsize=11)
axes[1, 0].set_ylabel('Score', fontsize=11)
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(missing_ratios)
axes[1, 0].set_ylim(-0.02, 0.65)  # 🚀 统一纵轴刻度上限至 0.65
axes[1, 0].grid(True)

# (d) Default F1-Score
axes[1, 1].plot(x, ff_f1, '*-', color=c_ff, label='FinFlow-IR (Ours)', linewidth=2.5, markersize=9)
axes[1, 1].plot(x, lgb_f1, 'o--', color=c_lgb, label='LGBM Native', linewidth=1.8, markersize=6)
axes[1, 1].plot(x, mice_f1, 's--', color=c_mice, label='MICE + LGBM', linewidth=1.8, markersize=6)
axes[1, 1].plot(x, mf_f1, '^--', color=c_mf, label='MissForest + LGBM', linewidth=1.8, markersize=6)
axes[1, 1].set_title('(d) Default F1 (↑)', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Missingness Protocol ($r_{feat} \,/\, r_{struct}$)', fontsize=11)
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(missing_ratios)
axes[1, 1].set_ylim(-0.01, 0.30)  # 🚀 统一纵轴刻度上限至 0.30
axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig('robustness_missingness_2x2.pdf', dpi=300, bbox_inches='tight')
plt.savefig('robustness_missingness_2x2.png', dpi=300, bbox_inches='tight')
print("🎉 2x2 高清画中画对比图已成功生成并保存为 robustness_missingness_2x2.pdf 和 .png！")
