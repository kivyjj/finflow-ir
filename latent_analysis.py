import matplotlib.pyplot as plt
import numpy as np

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

# Home Credit 数据
hc_cka_h0 = [0.58100, 0.51209, 0.58765, 0.60474]
hc_cka_res = [0.75852, 0.79626, 0.77913, 0.74993]

hc_cos_h0 = [0.62830, 0.49258, 0.55732, 0.61980]
hc_cos_res = [0.87833, 0.88151, 0.88079, 0.83211]

hc_l2_h0 = [18.05474, 20.72121, 19.30347, 18.03673]
hc_l2_res = [10.32757, 10.37549, 10.62330, 12.94407]

# # Private Data 数据
# pv_cka_h0 = [0.92421, 0.91951, 0.92005, 0.92339]
# pv_cka_res = [0.92885, 0.92107, 0.91351, 0.89366]
#
# pv_cos_h0 = [0.94530, 0.94174, 0.94041, 0.94003]
# pv_cos_res = [0.94565, 0.94267, 0.93493, 0.91622]
#
# pv_l2_h0 = [6.83647, 7.06281, 7.14222, 7.15892]
# pv_l2_res = [7.03911, 7.48043, 8.67273, 11.74278]

# 2. 创建 2x3 网格画布
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True)

# 颜色配置 (IEEE 经典配色)
color_h0 = '#7f7f7f'      # 灰色表示残缺 h0
color_res = '#1f77b4'     # 科技蓝表示 FinFlow-IR 复原状态

# --- Row 1: Home Credit Benchmark ---
# CKA
axes[0].plot(x, hc_cka_h0, 'o--', color=color_h0, label='Corrupted $h_0$', linewidth=2, markersize=6)
axes[0].plot(x, hc_cka_res, 's-', color=color_res, label='Restored $h_{restore}$ (Ours)', linewidth=2.5, markersize=7)
axes[0].set_title('(a) CKA Topology (↑)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Home Credit Dataset', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Missingness Protocol ($r_{feat} \,/\, r_{struct}$)', fontsize=11)
axes[0].set_xticks(x)
axes[0].set_xticklabels(missing_ratios)
axes[0].grid(True)
axes[0].legend(frameon=True, facecolor='white', edgecolor='none')

# Cosine
axes[1].plot(x, hc_cos_h0, 'o--', color=color_h0, label='Corrupted $h_0$', linewidth=2, markersize=6)
axes[1].plot(x, hc_cos_res, 's-', color=color_res, label='Restored $h_{restore}$ (Ours)', linewidth=2.5, markersize=7)
axes[1].set_title('(b) Cosine Similarity (↑)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Missingness Protocol ($r_{feat} \,/\, r_{struct}$)', fontsize=11)
axes[1].set_xticks(x)
axes[1].set_xticklabels(missing_ratios)
axes[1].grid(True)

# L2 Distance
axes[2].plot(x, hc_l2_h0, 'o--', color=color_h0, label='Corrupted $h_0$', linewidth=2, markersize=6)
axes[2].plot(x, hc_l2_res, 's-', color=color_res, label='Restored $h_{restore}$ (Ours)', linewidth=2.5, markersize=7)
axes[2].set_title('(c) Latent $L_2$ Distance (↓)', fontsize=12, fontweight='bold')
axes[2].set_xlabel('Missingness Protocol ($r_{feat} \,/\, r_{struct}$)', fontsize=11)
axes[2].set_xticks(x)
axes[2].set_xticklabels(missing_ratios)
axes[2].grid(True)

# # --- Row 2: Private Dataset ---
# # CKA
# axes[1, 0].plot(x, pv_cka_h0, 'o--', color=color_h0, label='Corrupted $h_0$', linewidth=2, markersize=6)
# axes[1, 0].plot(x, pv_cka_res, 's-', color=color_res, label='Restored $h_{restore}$ (Ours)', linewidth=2.5, markersize=7)
# axes[1, 0].set_title('(d) CKA Topology (↑)', fontsize=12, fontweight='bold')
# axes[1, 0].set_ylabel('Private Dataset ($N=1,000$)', fontsize=12, fontweight='bold')
# axes[1, 0].set_xlabel('Missingness Protocol (Feature / Modality)', fontsize=11)
# axes[1, 0].set_xticks(x)
# axes[1, 0].set_xticklabels(missing_ratios)
# axes[1, 0].grid(True)
#
# # Cosine
# axes[1, 1].plot(x, pv_cos_h0, 'o--', color=color_h0, label='Corrupted $h_0$', linewidth=2, markersize=6)
# axes[1, 1].plot(x, pv_cos_res, 's-', color=color_res, label='Restored $h_{restore}$ (Ours)', linewidth=2.5, markersize=7)
# axes[1, 1].set_title('(e) Cosine Similarity (↑)', fontsize=12, fontweight='bold')
# axes[1, 1].set_xlabel('Missingness Protocol (Feature / Modality)', fontsize=11)
# axes[1, 1].set_xticks(x)
# axes[1, 1].set_xticklabels(missing_ratios)
# axes[1, 1].grid(True)
#
# # L2 Distance
# axes[1, 2].plot(x, pv_l2_h0, 'o--', color=color_h0, label='Corrupted $h_0$', linewidth=2, markersize=6)
# axes[1, 2].plot(x, pv_l2_res, 's-', color=color_res, label='Restored $h_{restore}$ (Ours)', linewidth=2.5, markersize=7)
# axes[1, 2].set_title('(f) Latent $L_2$ Distance (↓)', fontsize=12, fontweight='bold')
# axes[1, 2].set_xlabel('Missingness Protocol (Feature / Modality)', fontsize=11)
# axes[1, 2].set_xticks(x)
# axes[1, 2].set_xticklabels(missing_ratios)
# axes[1, 2].grid(True)

plt.tight_layout()
plt.savefig('latent_restoration_analysis.pdf', dpi=300, bbox_inches='tight')
plt.savefig('latent_restoration_analysis.png', dpi=300, bbox_inches='tight')
print("🎉 图形已成功生成并保存为 latent_restoration_analysis.pdf 和 .png！")
