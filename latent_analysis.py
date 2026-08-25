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
hc_cka_h0 = [0.8553, 0.7990, 0.6733, 0.5821]
hc_cka_res = [0.8742, 0.8439, 0.8270, 0.7621]

hc_cos_h0 = [0.9709, 0.7248, 0.6589, 0.7261]
hc_cos_res = [0.9749, 0.9107, 0.8862, 0.9187]

hc_l2_h0 = [5.0927, 15.1671, 16.6701, 14.9837]
hc_l2_res = [4.8006, 9.3362, 10.0533, 8.7216]

# Fannie Mae 数据
fm_cka_h0 = [0.9119, 0.9352, 0.8692, 0.7783]
fm_cka_res = [0.9085, 0.9224, 0.8683, 0.8009]

fm_cos_h0 = [0.9880, 0.9784, 0.5239, 0.5786]
fm_cos_res = [0.9883, 0.9823, 0.9209, 0.9298]

fm_l2_h0 = [3.3294, 4.4795, 21.0170, 19.9232]
fm_l2_res = [3.2584, 4.5301, 9.2306, 8.2350]

# Private Data 数据
pv_cka_h0 = [0.9652, 0.9675, 0.9694, 0.9647]
pv_cka_res = [0.9558, 0.9533, 0.9495, 0.9281]

pv_cos_h0 = [0.9805, 0.9843, 0.9848, 0.9800]
pv_cos_res = [0.9788, 0.9808, 0.9774, 0.9561]

pv_l2_h0 = [4.0109, 3.5498, 3.4884, 4.0547]
pv_l2_res = [4.4175, 4.2663, 4.7666, 7.1598]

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
