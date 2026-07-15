import numpy as np
import numpy.linalg as la
import matplotlib.pyplot as plt
import pandas as pd
import os
import random
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import gaussian_kde
from matplotlib.ticker import PercentFormatter

# Set Times New Roman font
plt.rcParams['font.sans-serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

# Create output directory
output_dir = r'output dir'
os.makedirs(output_dir, exist_ok=True)

# Initialize storage
all_rmse, all_r2, all_bias = [], [], []
all_hyper, all_reconstructed = [], []
sample_errors_list, sample_indices_list = [], []
all_underestimated, all_overestimated = [], []

# Wavelength definitions
WVL_FULL = np.arange(400, 2401, 10)
wvl_input = np.array([450, 550, 650, 850, 1650, 2150])

# Load GSV matrix
print("Loading GSV matrix...")
gsv_df = pd.read_csv(
    r'GSV-C/SV csv dir')
GSV = np.vstack([gsv_df.values])

# Load validation data
print("Loading validation data...")
hyper_df = pd.read_csv(
    r'evaluation csv dir')

# Parse wavelengths from validation data
validation_columns = hyper_df.columns[1:]
validation_wavelengths = []
for col in validation_columns:
    if col.endswith('nm'):
        validation_wavelengths.append(float(col.replace('nm', '')))
    else:
        validation_wavelengths.append(float(col))
validation_wavelengths = np.array(validation_wavelengths)

validation_data = hyper_df.iloc[1:, 1:].values.astype(float)
num_samples = len(validation_data)
print(f"Validation set: {len(validation_wavelengths)} bands, {num_samples} samples")
print(f"Band range: {min(validation_wavelengths)} - {max(validation_wavelengths)} nm")

# Preprocess GSV matrix (only need input bands)
gsv = GSV[:, np.in1d(WVL_FULL, wvl_input)]

# 【关键修复1】创建两个掩码：
# 1. valid_mask_full: 在完整波长维度上，标记哪些波长在验证数据中存在（用于提取重建结果）
valid_mask_full = np.in1d(WVL_FULL, validation_wavelengths)

# 2. 【新增】valid_mask_validation: 在验证数据维度上，标记哪些波长在完整波长中存在（用于提取验证数据）
# 实际上，验证数据的所有波段都应该在完整波长中存在（否则无法匹配）
# 但我们只需要确保使用正确的索引
# 对于验证数据，我们直接使用 validation_wavelengths 来匹配

print(f"Processing {num_samples} spectra...")

for idx, spectrum in enumerate(validation_data):
    if idx % 100 == 0:
        print(f"Progress: {idx}/{num_samples}")

    # Get reflectance at input wavelengths
    multi = spectrum[np.in1d(validation_wavelengths, wvl_input)]

    # 【关键修复2】使用 validation_wavelengths 与 WVL_FULL 的匹配关系来提取
    # 找出验证数据中哪些波段在 WVL_FULL 中存在
    # 由于验证数据波段可能不完全在 WVL_FULL 中（比如410nm），需要过滤
    wl_in_full_mask = np.in1d(validation_wavelengths, WVL_FULL)

    # 过滤验证数据，只保留在 WVL_FULL 中存在的波段
    hyper_valid = spectrum[wl_in_full_mask]
    wl_valid_filtered = validation_wavelengths[wl_in_full_mask]

    # 同时需要更新 valid_mask_full 以匹配过滤后的验证数据
    # 实际上，valid_mask_full 已经是正确的，但我们需要确保重建结果也对应过滤后的波长
    # 最简单的方法：使用 wl_valid_filtered 来提取重建结果
    # 但 R_hyper_full 是完整的201个波段，我们需要根据 wl_valid_filtered 提取

    # 重建完整光谱
    C = np.dot(multi, la.pinv(gsv))
    R_hyper_full = np.dot(C, GSV)

    # 【关键修复3】根据过滤后的验证波长提取重建结果
    # 对于每个在 WVL_FULL 中存在的验证波长，找到它在 WVL_FULL 中的位置
    R_hyper_valid = []
    for wl in wl_valid_filtered:
        idx_in_full = np.where(WVL_FULL == wl)[0]
        if len(idx_in_full) > 0:
            R_hyper_valid.append(R_hyper_full[idx_in_full[0]])
    R_hyper_valid = np.array(R_hyper_valid)

    # 现在 hyper_valid 和 R_hyper_valid 的长度一致
    all_hyper.append(hyper_valid)
    all_reconstructed.append(R_hyper_valid)
    sample_indices_list.append(idx)

    # Calculate metrics using only validation wavelengths
    rmse = np.sqrt(mean_squared_error(hyper_valid, R_hyper_valid))
    r2 = r2_score(hyper_valid, R_hyper_valid)
    bias = np.mean(R_hyper_valid - hyper_valid)

    all_rmse.append(rmse)
    all_r2.append(r2)
    all_bias.append(bias)
    sample_errors_list.append(bias)

    # Identify underestimation points (error < -0.01)
    band_errors = R_hyper_valid - hyper_valid
    underest_mask = band_errors < -0.01
    overest_mask = band_errors > 0.01

    for band_idx, is_under in enumerate(underest_mask):
        if is_under:
            all_underestimated.append({
                'sample_idx': idx,
                'wavelength': wl_valid_filtered[band_idx],
                'reference': hyper_valid[band_idx],
                'predicted': R_hyper_valid[band_idx],
                'error': band_errors[band_idx]
            })

    for band_idx, is_over in enumerate(overest_mask):
        if is_over:
            all_overestimated.append({
                'sample_idx': idx,
                'wavelength': wl_valid_filtered[band_idx],
                'reference': hyper_valid[band_idx],
                'predicted': R_hyper_valid[band_idx],
                'error': band_errors[band_idx]
            })

print("Data processing complete!")

# ========== 更新 validation_wavelengths 为过滤后的版本 ==========
# 只保留在 WVL_FULL 中存在的波长
wl_in_full_mask = np.in1d(validation_wavelengths, WVL_FULL)
validation_wavelengths_filtered = validation_wavelengths[wl_in_full_mask]
print(f"Filtered validation bands: {len(validation_wavelengths_filtered)} (from {len(validation_wavelengths)})")

# ========== 1. scatter_density_plot.png ==========
print("Creating reflectance scatter density plot...")
all_hyper_flat = np.concatenate(all_hyper)
all_reconstructed_flat = np.concatenate(all_reconstructed)
mask = (all_hyper_flat <= 1) & (all_reconstructed_flat <= 1) & (all_hyper_flat >= 0) & (all_reconstructed_flat >= 0)
all_hyper_filtered = all_hyper_flat[mask]
all_reconstructed_filtered = all_reconstructed_flat[mask]

global_rmse = np.sqrt(mean_squared_error(all_hyper_filtered, all_reconstructed_filtered))
global_r2 = r2_score(all_hyper_filtered, all_reconstructed_filtered)
global_bias = np.mean(all_reconstructed_filtered - all_hyper_filtered)

if len(all_hyper_filtered) > 10000:
    sample_size = int(len(all_hyper_filtered) * 0.2)
    indices = random.sample(range(len(all_hyper_filtered)), sample_size)
    all_hyper_filtered = all_hyper_filtered[indices]
    all_reconstructed_filtered = all_reconstructed_filtered[indices]

plt.figure(figsize=(10, 8), dpi=150)
xy = np.vstack([all_hyper_filtered, all_reconstructed_filtered])
try:
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    scatter = plt.scatter(all_hyper_filtered[idx], all_reconstructed_filtered[idx],
                          c=z[idx], s=5, alpha=0.7, cmap='jet')
    cbar = plt.colorbar(scatter, shrink=0.8)
    cbar.set_label('Point Density', fontsize=20)
except Exception as e:
    plt.scatter(all_hyper_filtered, all_reconstructed_filtered, s=5, alpha=0.3, color='blue')

plt.plot([0, 1], [0, 1], 'k--', linewidth=2, alpha=0.8)
plt.xlabel('Reference reflectance', fontsize=20)
plt.ylabel('GSV-C simulated reflectance', fontsize=20)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.gca().set_aspect('equal', adjustable='box')
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)

stats_text = (f'R² = {global_r2:.4f}\nBias = {global_bias:.4f}\nRMSE = {global_rmse:.4f}\n------ 1:1 Line')
plt.text(0.05, 0.8, stats_text, fontsize=20, color='black')
plt.legend(loc='upper left', fontsize=20, frameon=False, bbox_to_anchor=(0.02, 0.94))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'scatter_density_plot.png'), dpi=300, bbox_inches='tight')
plt.close()

# ========== 2. metrics_frequency_distribution.png ==========
print("Creating metrics frequency distribution plot...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
hist_kwargs = {'bins': 30, 'alpha': 0.7, 'edgecolor': 'black', 'linewidth': 0.5}

ax1 = axes[0]
r2_data = np.array(all_r2)
r2_filtered = r2_data[(r2_data >= 0) & (r2_data <= 1)]
ax1.hist(r2_filtered, color='gray', **hist_kwargs)
ax1.set_xlabel('R²', fontsize=22)
ax1.set_ylabel('Frequency', fontsize=22)
ax1.set_xlim(0, 1)
ax1.grid(True, alpha=0.3)
ax1.tick_params(axis='both', labelsize=20)
ax1.text(0.02, 0.97, '(a)', transform=ax1.transAxes, fontsize=25, va='top')

ax2 = axes[1]
bias_data = np.array(all_bias)
bias_filtered = bias_data[(bias_data >= -0.02) & (bias_data <= 0.04)]
ax2.hist(bias_filtered, color='gray', **hist_kwargs)
ax2.set_xlabel('Bias', fontsize=22)
ax2.set_ylabel('Frequency', fontsize=22)
ax2.set_xlim(-0.02, 0.04)
ax2.grid(True, alpha=0.3)
ax2.tick_params(axis='both', labelsize=20)
ax2.text(0.02, 0.96, '(b)', transform=ax2.transAxes, fontsize=25, va='top')

ax3 = axes[2]
rmse_data = np.array(all_rmse)
rmse_filtered = rmse_data[rmse_data <= 0.1]
ax3.hist(rmse_filtered, color='gray', **hist_kwargs)
ax3.set_xlabel('RMSE', fontsize=22)
ax3.set_ylabel('Frequency', fontsize=22)
ax3.set_xlim(0.00, 0.10)
ax3.grid(True, alpha=0.3)
ax3.tick_params(axis='both', labelsize=20)
ax3.text(0.02, 0.97, '(c)', transform=ax3.transAxes, fontsize=25, va='top')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'metrics_frequency_distribution.png'), dpi=300, bbox_inches='tight')
plt.close()

# ========== 3. mean_spectra_comparison.png ==========
print("Creating mean spectra comparison plot...")
mean_ref = np.mean(all_hyper, axis=0)
std_ref = np.std(all_hyper, axis=0)
mean_sim = np.mean(all_reconstructed, axis=0)
std_sim = np.std(all_reconstructed, axis=0)

# 使用过滤后的波长
wl_plot = validation_wavelengths_filtered

plt.figure(figsize=(15, 9), dpi=150)
plt.plot(wl_plot, mean_ref, '-', color='blue', linewidth=3, label='Reference Mean', alpha=0.8)
plt.plot(wl_plot, mean_sim, '--', color='deeppink', linewidth=3, label='Simulated Mean', alpha=0.8)
plt.fill_between(wl_plot, mean_ref - std_ref, mean_ref + std_ref, color='blue', alpha=0.2, label='Reference ±1σ')
plt.fill_between(wl_plot, mean_sim - std_sim, mean_sim + std_sim, color='deeppink', alpha=0.2, label='Simulated ±1σ')

for band in wvl_input:
    if band in wl_plot:
        plt.axvline(x=band, color='black', linestyle=':', alpha=0.7, linewidth=1)

plt.xlabel('Wavelength (nm)', fontsize=22)
plt.ylabel('Reflectance', fontsize=22)
plt.xlim(400, 2400)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.grid(True, alpha=0.3)
plt.legend(loc='upper right', fontsize=18)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'mean_spectra_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()

# ========== 4. underestimation_analysis.png ==========
print("Creating underestimation analysis plot...")
sample_errors = np.array(sample_errors_list)
mean_error = np.mean(sample_errors)
std_error = np.std(sample_errors)
threshold_under = mean_error - 1.5 * std_error
threshold_over = mean_error + 1.5 * std_error

underestimated_samples = [i for i, err in enumerate(sample_errors) if err < threshold_under]
overestimated_samples = [i for i, err in enumerate(sample_errors) if err > threshold_over]

band_stats = []
for i, wl in enumerate(wl_plot):
    band_ref = np.array([spec[i] for spec in all_hyper])
    band_sim = np.array([spec[i] for spec in all_reconstructed])
    valid_mask = (band_ref <= 1) & (band_sim <= 1) & (band_ref >= 0) & (band_sim >= 0)
    band_ref_valid = band_ref[valid_mask]
    band_sim_valid = band_sim[valid_mask]
    if len(band_ref_valid) < 10:
        continue
    bias_val = np.mean(band_sim_valid - band_ref_valid)
    underest_count = np.sum(band_sim_valid - band_ref_valid < -0.01)
    underest_ratio = underest_count / len(band_ref_valid)
    band_stats.append({'wavelength': wl, 'bias': bias_val, 'underest_ratio': underest_ratio})

band_stats_df = pd.DataFrame(band_stats)

fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)

ax1 = axes[0, 0]
ax1.hist(sample_errors, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
ax1.axvline(x=threshold_under, color='red', linestyle='--', linewidth=2,
            label=f'Under threshold ({threshold_under:.4f})')
ax1.axvline(x=mean_error, color='green', linestyle='-', linewidth=2, label=f'Mean ({mean_error:.4f})')
ax1.set_xlabel('Bias (Predicted - Reference)', fontsize=14)
ax1.set_ylabel('Frequency', fontsize=14)
ax1.set_title('(a) Sample Bias Distribution', fontsize=14)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

ax2 = axes[0, 1]
ax2.scatter(sample_indices_list, sample_errors, c='gray', alpha=0.5, s=15)
ax2.scatter([sample_indices_list[i] for i in underestimated_samples],
            [sample_errors[i] for i in underestimated_samples], c='red', alpha=0.7, s=30, label='Underestimated')
ax2.scatter([sample_indices_list[i] for i in overestimated_samples],
            [sample_errors[i] for i in overestimated_samples], c='blue', alpha=0.7, s=30, label='Overestimated')
ax2.axhline(y=threshold_under, color='red', linestyle='--', linewidth=1)
ax2.axhline(y=threshold_over, color='blue', linestyle='--', linewidth=1)
ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax2.set_xlabel('Sample Index', fontsize=14)
ax2.set_ylabel('Bias (Predicted - Reference)', fontsize=14)
ax2.set_title('(b) Sample-wise Bias', fontsize=14)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

ax3 = axes[1, 0]
colors = ['red' if x < 0 else 'blue' if x > 0 else 'gray' for x in band_stats_df['bias']]
ax3.bar(band_stats_df['wavelength'], band_stats_df['bias'], width=8, color=colors, alpha=0.7, edgecolor='black')
ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax3.set_xlabel('Wavelength (nm)', fontsize=14)
ax3.set_ylabel('Bias (Predicted - Reference)', fontsize=14)
ax3.set_title('(c) Band-wise Bias', fontsize=14)
ax3.grid(True, alpha=0.3)
for band in wvl_input:
    if band in wl_plot:
        ax3.axvline(x=band, color='green', linestyle=':', alpha=0.7, linewidth=1)

ax4 = axes[1, 1]
ax4.bar(band_stats_df['wavelength'], band_stats_df['underest_ratio'], width=8, color='coral', alpha=0.7,
        edgecolor='black')
ax4.set_xlabel('Wavelength (nm)', fontsize=14)
ax4.set_ylabel('Underestimation Ratio', fontsize=14)
ax4.set_title('(d) Underestimation Ratio by Wavelength', fontsize=14)
ax4.grid(True, alpha=0.3)
for band in wvl_input:
    if band in wl_plot:
        ax4.axvline(x=band, color='green', linestyle=':', alpha=0.7, linewidth=1)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'underestimation_analysis.png'), dpi=300, bbox_inches='tight')
plt.close()

# ========== 5. wavelength_underestimation_analysis.png ==========
print("Creating wavelength underestimation analysis plot...")
discontinuity_ranges = [(1360, 1440), (1810, 2060)]
wavelengths = band_stats_df['wavelength'].values
underest_ratio = band_stats_df['underest_ratio'].values
bias_values = band_stats_df['bias'].values

wavelengths_plot = wavelengths.copy()
underest_ratio_plot = underest_ratio.copy()
bias_plot = bias_values.copy()

discontinuity_indices = []
for start, end in discontinuity_ranges:
    idx_in_range = np.where((wavelengths >= start) & (wavelengths <= end))[0]
    if len(idx_in_range) > 0:
        min_idx = idx_in_range[0]
        max_idx = idx_in_range[-1]
        discontinuity_indices.append((min_idx, max_idx))
        underest_ratio_plot[idx_in_range] = np.nan
        bias_plot[idx_in_range] = np.nan
        if min_idx > 0:
            underest_ratio_plot[min_idx - 1] = np.nan
            bias_plot[min_idx - 1] = np.nan
        if max_idx < len(wavelengths) - 1:
            underest_ratio_plot[max_idx + 1] = np.nan
            bias_plot[max_idx + 1] = np.nan

fig, ax1 = plt.subplots(figsize=(16, 10), dpi=300)
font_properties = {'family': 'Times New Roman', 'size': 32}
legend_font = {'family': 'Times New Roman', 'size': 28}

for min_idx, max_idx in discontinuity_indices:
    start_wl = wavelengths[min_idx - 1] if min_idx > 0 else wavelengths[min_idx]
    end_wl = wavelengths[max_idx + 1] if max_idx < len(wavelengths) - 1 else wavelengths[max_idx]
    ax1.axvspan(start_wl, end_wl, alpha=0.25, color='gray', zorder=0)

ax1.plot(wavelengths_plot, bias_plot, 'k--', linewidth=3, label='Bias')
ax1.set_xlabel('Wavelength (nm)', fontdict=font_properties)
ax1.set_ylabel('Bias', color='k', fontdict=font_properties)
ax1.tick_params(axis='y', labelcolor='k', labelsize=28)
ax1.tick_params(axis='x', labelsize=28)
ax1.set_ylim([-0.4, 0.1])
ax1.set_xlim([380, 2400])
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
for min_idx, max_idx in discontinuity_indices:
    start_wl = wavelengths[min_idx - 1] if min_idx > 0 else wavelengths[min_idx]
    end_wl = wavelengths[max_idx + 1] if max_idx < len(wavelengths) - 1 else wavelengths[max_idx]
    ax2.axvspan(start_wl, end_wl, alpha=0.15, color='gray', zorder=0)

ax2.plot(wavelengths_plot, underest_ratio_plot, 'k-', linewidth=3, label='Underestimation ratio')
ax2.set_ylabel('Underestimation ratio', color='k', fontdict=font_properties)
ax2.tick_params(axis='y', labelcolor='k', labelsize=28)
ax2.set_ylim([0, 1])
ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ordered_lines = [lines1[0], lines2[0]]
ordered_labels = [labels1[0], labels2[0]]
ax1.legend(ordered_lines, ordered_labels, loc='upper center', bbox_to_anchor=(0.5, 1.12),
           ncol=2, prop=legend_font, frameon=False)

ax1.set_xticks(np.arange(400, 2401, 200))
ax1.set_xticklabels([str(x) for x in np.arange(400, 2401, 200)], fontsize=28)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'wavelength_underestimation_analysis.png'), dpi=300, bbox_inches='tight')
plt.close()

# ========== 6. Export reconstructed hyperspectral data to CSV ==========
print("Exporting reconstructed hyperspectral data to CSV...")

# Store full spectra for export
all_hyper_full = []
all_reconstructed_full = []

for idx, spectrum in enumerate(validation_data):
    if idx % 100 == 0:
        print(f"Export progress: {idx}/{num_samples}")

    multi = spectrum[np.in1d(validation_wavelengths, wvl_input)]
    C = np.dot(multi, la.pinv(gsv))
    R_hyper_full = np.dot(C, GSV)

    # Create full reference spectrum with NaN for missing bands
    full_ref = np.full(len(WVL_FULL), np.nan)
    for j, wl in enumerate(validation_wavelengths):
        idx_in_full = np.where(WVL_FULL == wl)[0]
        if len(idx_in_full) > 0:
            full_ref[idx_in_full[0]] = spectrum[j]

    all_hyper_full.append(full_ref)
    all_reconstructed_full.append(R_hyper_full)

hyper_array_full = np.array(all_hyper_full)
reconstructed_array_full = np.array(all_reconstructed_full)

wavelength_cols = [f'{wl}nm' for wl in WVL_FULL]

ref_df = pd.DataFrame(hyper_array_full, columns=wavelength_cols)
ref_df.insert(0, 'Sample_ID', range(1, len(ref_df) + 1))
ref_df.to_csv(os.path.join(output_dir, 'reference_spectra.csv'), index=False, float_format='%.6f')
print(f"  Reference spectra saved: {ref_df.shape[0]} samples")

sim_df = pd.DataFrame(reconstructed_array_full, columns=wavelength_cols)
sim_df.insert(0, 'Sample_ID', range(1, len(sim_df) + 1))
sim_df.to_csv(os.path.join(output_dir, 'simulated_spectra.csv'), index=False, float_format='%.6f')
print(f"  Simulated spectra saved: {sim_df.shape[0]} samples")

# ========== 7. NMF_statistics_report.txt ==========
print("Generating statistics report...")

with open(os.path.join(output_dir, 'NMF_statistics_report.txt'), 'w', encoding='utf-8') as f:
    f.write('=== SPECTRAL VALIDATION RESULTS ===\n\n')
    f.write(f'Validation Set: {len(validation_wavelengths)} bands, {num_samples} samples\n')
    f.write(f'Band range: {min(validation_wavelengths)} - {max(validation_wavelengths)} nm\n')
    f.write(f'Filtered bands (matching WVL_FULL): {len(wl_plot)}\n\n')
    f.write(f'R²: {global_r2:.4f}\n')
    f.write(f'Bias: {global_bias:.4f}\n')
    f.write(f'RMSE: {global_rmse:.4f}\n')
    f.write(f'Total Points: {len(all_hyper_filtered)}\n\n')
    f.write(f'Underestimation Analysis:\n')
    f.write(
        f'Underestimated samples: {len(underestimated_samples)} ({len(underestimated_samples) / num_samples * 100:.2f}%)\n')
    f.write(f'Underestimation threshold: {threshold_under:.4f}\n')
    if len(band_stats_df) > 0:
        f.write(
            f'Most underestimated band: {band_stats_df.loc[band_stats_df["bias"].idxmin(), "wavelength"]:.0f} nm (Bias={band_stats_df["bias"].min():.4f})\n')

print(f"\nAll results saved to: {output_dir}")
print("Processing complete!")