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
num_nrmse  = [0.7928, 0.7924, 0.8128, 0.8695]
catf1  = [0.4501, 0.4417, 0.4351, 0.4312]
dtw    = [3.1115, 3.2841, 3.5311, 3.9614]
auroc  = [0.7503, 0.7422, 0.7479, 0.7390]

lgb_num_nrmse  = [0.9246, 0.9191, 0.9229, 0.9182]
lgb_catf1 = [0.2889, 0.2791, 0.2816, 0.2549]
lgb_dtw   = [5.4490, 6.0100, 6.7040, 7.3340]
lgb_auroc = [0.7144, 0.7034, 0.6917, 0.6644]

mice_num_nrmse    = [0.8660, 1.1120, 0.9542, 0.9183]
mice_catf1 = [0.3383, 0.2931, 0.2905, 0.2705]
mice_dtw   = [4.8040, 5.1870, 5.2630, 6.5340]
mice_auroc = [0.7161, 0.7030, 0.6851, 0.6526]

mf_num_nrmse  = [0.8624, 0.8877, 0.9235, 0.9572]
mf_catf1  = [0.4502, 0.4216, 0.4093, 0.3633]
mf_dtw    = [3.8180, 4.2370, 4.2020, 4.7910]
mf_auroc  = [0.7102, 0.7087, 0.6763, 0.6421]

knn_num_nrmse  = [0.9145, 0.9404, 0.9755, 1.0320]
knn_catf1  = [0.3449, 0.3208, 0.3087, 0.2681]
knn_dtw    = [4.2540, 4.5420, 4.9800, 6.1150]
knn_auroc  = [0.7105, 0.7009, 0.6850, 0.6316]

# 2. 创建 2x2 画布
fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True)

# 学术颜色配置
c_ff   = '#d62728'  # 醒目红 (Ours)
c_lgb  = '#1f77b4'  # 科技蓝
c_mice = '#2ca02c'  # 森林绿
c_mf   = '#9467bd'  # 紫色
c_knn = '#ff7f0e'   # 橙色

# (a) num NRMSE Statistic
axes[0, 0].plot(x, num_nrmse, '*-', color=c_ff, label='FinFlow-IR (Ours)', linewidth=2.5, markersize=9)
axes[0, 0].plot(x, lgb_num_nrmse, 'o--', color=c_lgb, label='LGBM Native', linewidth=1.8, markersize=6)
axes[0, 0].plot(x, mice_num_nrmse, 's--', color=c_mice, label='MICE + LGBM', linewidth=1.8, markersize=6)
axes[0, 0].plot(x, mf_num_nrmse, '^--', color=c_mf, label='MissForest + LGBM', linewidth=1.8, markersize=6)
axes[0, 0].plot(x, knn_num_nrmse, 'd--', color=c_knn, label='KNN + LGBM', linewidth=1.8, markersize=6)
axes[0, 0].set_title('(a) Numerical NRMSE (↓)', fontsize=12, fontweight='bold')
axes[0, 0].set_ylim(0.78, 1.15)
axes[0, 0].grid(True)

# (b) cat F1-Score
axes[0, 1].plot(x, catf1, '*-', color=c_ff, label='FinFlow-IR (Ours)', linewidth=2.5, markersize=9)
axes[0, 1].plot(x, lgb_catf1, 'o--', color=c_lgb, label='LGBM Native', linewidth=1.8, markersize=6)
axes[0, 1].plot(x, mice_catf1, 's--', color=c_mice, label='MICE + LGBM', linewidth=1.8, markersize=6)
axes[0, 1].plot(x, mf_catf1, '^--', color=c_mf, label='MissForest + LGBM', linewidth=1.8, markersize=6)
axes[0, 1].plot(x, knn_catf1, 'd--', color=c_knn, label='KNN + LGBM', linewidth=1.8, markersize=6)
axes[0, 1].set_title('(b) Categorical F1 (↑)', fontsize=12, fontweight='bold')
axes[0, 1].set_ylim(0.25, 0.46)
axes[0, 1].grid(True)

# (c) temporal dtw
axes[1, 0].plot(x, dtw, '*-', color=c_ff, label='FinFlow-IR (Ours)', linewidth=2.5, markersize=9)
axes[1, 0].plot(x, lgb_dtw, 'o--', color=c_lgb, label='LGBM Native', linewidth=1.8, markersize=6)
axes[1, 0].plot(x, mice_dtw, 's--', color=c_mice, label='MICE + LGBM', linewidth=1.8, markersize=6)
axes[1, 0].plot(x, mf_dtw, '^--', color=c_mf, label='MissForest + LGBM', linewidth=1.8, markersize=6)
axes[1, 0].plot(x, knn_dtw, 'd--', color=c_knn, label='KNN + LGBM', linewidth=1.8, markersize=6)
axes[1, 0].set_title('(c) Temporal DTW (↓)', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Missingness Protocol ($r_{feat} \,/\, r_{struct}$)', fontsize=11)
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(missing_ratios)
axes[1, 0].set_ylim(3, 7.45)
axes[1, 0].grid(True)

# (d) AUROC
axes[1, 1].plot(x, auroc, '*-', color=c_ff, label='FinFlow-IR (Ours)', linewidth=2.5, markersize=9)
axes[1, 1].plot(x, lgb_auroc, 'o--', color=c_lgb, label='Mean/Mode Imputation +LGBM', linewidth=1.8, markersize=6)
axes[1, 1].plot(x, mice_auroc, 's--', color=c_mice, label='MICE + LGBM', linewidth=1.8, markersize=6)
axes[1, 1].plot(x, mf_auroc, '^--', color=c_mf, label='MissForest + LGBM', linewidth=1.8, markersize=6)
axes[1, 1].plot(x, knn_auroc, 'd--', color=c_knn, label='KNN + LGBM', linewidth=1.8, markersize=6)
axes[1, 1].set_title('(d) AUROC (↑)', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Missingness Protocol ($r_{feat} \,/\, r_{struct}$)', fontsize=11)
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(missing_ratios)
axes[1, 1].set_ylim(0.62, 0.76)
axes[1, 1].grid(True)
axes[1, 1].legend(frameon=True, facecolor='white', edgecolor='none', fontsize=9.5, loc='lower left')

plt.tight_layout()
plt.savefig('robustness_missingness_hc.pdf', dpi=300, bbox_inches='tight')
plt.savefig('robustness_missingness_hc.png', dpi=300, bbox_inches='tight')
print("🎉 2x2 高清画中画对比图已成功生成并保存为 robustness_missingness_hc.pdf 和 .png！")



# fm各模型指标数据
# num_nrmse  = [0.7928, 0.7924, 0.8128, 0.8695]
# catf1  = [0.4819, 0.4706, 0.4757, 0.4522]
# dtw    = [0.3395, 0.4119, 0.4439, 0.5214]
# auroc  = [0.8045, 0.7820, 0.7646, 0.7883]
#
# lgb_num_nrmse  = [0.9999, 1.0000, 1.0000, 1.0000]
# lgb_catf1 = [0.2958, 0.2961, 0.2972, 0.2965]
# lgb_dtw   = [0.5017, 0.5154, 0.6028, 0.6025]
# lgb_auroc = [0.8089, 0.8038, 0.7906, 0.7692]
#
# mice_num_nrmse    = [0.9378, 0.9432, 1.1080, 1.0360]
# mice_catf1 = [0.3490, 0.3438, 0.3512, 0.3429]
# mice_dtw   = [0.1890, 0.1941, 0.2605, 0.2574]
# mice_auroc = [0.8021, 0.7515, 0.7036, 0.6855]
#
# mf_num_nrmse  = [0.9588, 0.9841, 1.0210, 1.0980]
# mf_catf1  = [0.4377, 0.4286, 0.4143, 0.3919]
# mf_dtw    = [0.3624, 0.3663, 0.3713, 0.4297]
# mf_auroc  = [0.7648, 0.7843, 0.6672, 0.6384]
#
# knn_num_nrmse  = [1.0020, 1.0170, 1.0530, 1.0740]
# knn_catf1  = [0.3813, 0.3634, 0.3412, 0.3396]
# knn_dtw    = [0.3949, 0.3964, 0.4229, 0.4891]
# knn_auroc  = [0.8046, 0.7302, 0.7299, 0.8014]

# pv各模型指标数据
# num_nrmse  = [0.7868, 0.7718, 0.8026, 0.7925]
# catf1  = [0.2235, 0.2074, 0.2377, 0.1913]
# dtw    = [4.6825, 4.7449, 4.7021, 4.7948]
# auroc  = [0.7993, 0.8058, 0.8034, 0.8136]
#
# lgb_num_nrmse  = [1.0044, 0.9990, 0.9990, 0.9953]
# lgb_catf1 = [0.1317, 0.1276, 0.1299, 0.1249]
# lgb_dtw   = [4.9223, 5.1430, 5.3510, 5.9727]
# lgb_auroc = [0.8340, 0.8498, 0.8177, 0.8069]
#
# mice_num_nrmse    = [0.7878, 0.9163, 0.9886, 0.9718]
# mice_catf1 = [0.1322, 0.1010, 0.1304, 0.1305]
# mice_dtw   = [4.7725, 4.8898, 5.0550, 5.6092]
# mice_auroc = [0.8405, 0.7921, 0.7797, 0.7654]
#
# mf_num_nrmse  = [0.8663, 0.8421, 0.9414, 1.0123]
# mf_catf1  = [0.2298, 0.1957, 0.1624, 0.2175]
# mf_dtw    = [4.7363, 4.8759, 5.0550, 5.8940]
# mf_auroc  = [0.8229, 0.8309, 0.8188, 0.7695]
#
# knn_num_nrmse  = [0.8584, 0.9013, 0.9799, 1.0030]
# knn_catf1  = [0.1810, 0.1118, 0.1651, 0.1288]
# knn_dtw    = [4.8134, 5.0315, 5.0970, 5.5792]
# knn_auroc  = [0.8273, 0.7302, 0.7732, 0.7784]
