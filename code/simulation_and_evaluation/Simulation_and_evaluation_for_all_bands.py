import numpy as np
import numpy.linalg as la
import matplotlib.pyplot as plt
import pandas as pd
import os
from sklearn.metrics import mean_squared_error, r2_score
import random
from scipy.stats import gaussian_kde

# Set Times New Roman font
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12

# Create output directory
output_dir = r'D:\Programs\GSV-C\example\GSV-C\global_EMIT_PRISMA_20250422\NMF\test'  # change dir
os.makedirs(output_dir, exist_ok=True)

# Initialize storage
all_rmse, all_r2, all_bias, all_hyper, all_reconstructed = [], [], [], [], []

# Wavelength definitions
WVL = np.arange(400, 2401, 10)
wvl = np.array([450, 550, 650, 850, 1650, 2150])

# Load GSV-C matrix
print("Loading GSV-C matrix...")
gsv_df = pd.read_csv(r'D:\Programs\GSV-C\example\GSV-C\global_EMIT_PRISMA_20250422\NMF\Random\NMF_results_4ends\NMF_endmembers_sorted_transposed_usagerank.csv')  # change dir
GSV = np.vstack([gsv_df.values])

# Load test data
print("Loading test data...")
hyper_df = pd.read_csv(r'D:\Programs\GSV-C\example\GSV-C\test\PROSAIL_reflectance_spectra_20251105.csv')  # change dir
hyper = hyper_df.values[1:]

# Preprocess GSV-C matrix
gsv = GSV[:, np.in1d(WVL, wvl)]

num_samples = len(hyper)
print(f"Processing {num_samples} spectra...")

for idx, spectrum in enumerate(hyper):
    if idx % 100 == 0:
        print(f"Progress: {idx}/{num_samples}")

    multi = spectrum[np.in1d(WVL, wvl)]
    hyper_full = spectrum

    C = np.dot(multi, la.pinv(gsv))
    R_hyper = np.dot(C, GSV)

    all_hyper.append(hyper_full)
    all_reconstructed.append(R_hyper)

    rmse = np.sqrt(mean_squared_error(hyper_full, R_hyper))
    r2 = r2_score(hyper_full, R_hyper)
    bias = np.mean(hyper_full - R_hyper)

    all_rmse.append(rmse)
    all_r2.append(r2)
    all_bias.append(bias)

# ==================== 1. mean_spectra_comparison.png ====================
print("Creating mean spectra comparison plot...")
plt.figure(figsize=(15, 9), dpi=150)

mean_ref = np.mean(all_hyper, axis=0)
std_ref = np.std(all_hyper, axis=0)
mean_sim = np.mean(all_reconstructed, axis=0)
std_sim = np.std(all_reconstructed, axis=0)

plt.plot(WVL, mean_ref, '-', color='blue', linewidth=3, label=' Reference Mean', alpha=0.8)
plt.plot(WVL, mean_sim, '--', color='deeppink', linewidth=3, label=' Simulated Mean', alpha=0.8)
plt.fill_between(WVL, mean_ref - std_ref, mean_ref + std_ref, color='blue', alpha=0.2, label='Reference ±1σ')
plt.fill_between(WVL, mean_sim - std_sim, mean_sim + std_sim, color='deeppink', alpha=0.2, label='Simulated ±1σ')

for band in wvl:
    plt.axvline(x=band, color='black', linestyle=':', alpha=0.7, linewidth=1)
    plt.text(band, plt.ylim()[1] * 1.05, f'{band}nm', rotation=90,
             verticalalignment='top', horizontalalignment='right',
             fontsize=18, color='black', alpha=0.7)

plt.xlabel('Wavelength (nm)', fontsize=22)
plt.ylabel('Reflectance', fontsize=22)
plt.xlim(400, 2400)
plt.xticks([400, 800, 1200, 1600, 2000, 2400], fontsize=18)
plt.yticks(fontsize=18)
plt.ylim(0, 0.5)
plt.grid(True, alpha=0.3)

handles, labels = plt.gca().get_legend_handles_labels()
new_order = [1, 0, 3, 2]
plt.legend([handles[i] for i in new_order], [labels[i] for i in new_order],
           loc='upper center', bbox_to_anchor=(0.5, 0.99), ncol=4,
           fontsize=18, frameon=False, prop={'family': 'Times New Roman', 'size': 20})

plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
plt.savefig(os.path.join(output_dir, 'mean_spectra_comparison.png'), bbox_inches='tight', dpi=300)
plt.close()

# ==================== 2. metrics_frequency_distribution.png ====================
print("Creating metrics frequency distribution plot...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
hist_kwargs = {'bins': 30, 'alpha': 0.7, 'edgecolor': 'black', 'linewidth': 1}

ax1 = axes[0]
ax1.hist(all_r2, color='gray', **hist_kwargs)
ax1.set_xlabel(r'R²', fontsize=22)
ax1.set_ylabel('Frequency', fontsize=22)
ax1.set_xlim(0.0, 1.0)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.tick_params(axis='both', labelsize=20)
ax1.xaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
ax1.text(0.02, 0.97, '(a)', transform=ax1.transAxes, fontsize=20, va='top')

ax2 = axes[1]
bias_filtered = np.array(all_bias)[(np.array(all_bias) >= -0.02) & (np.array(all_bias) <= 0.02)]
ax2.hist(bias_filtered, color='gray', **hist_kwargs)
ax2.set_xlabel('Bias', fontsize=22)
ax2.set_ylabel('Frequency', fontsize=22)
ax2.set_xlim(-0.02, 0.02)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.tick_params(axis='both', labelsize=20)
ax2.xaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
ax2.text(0.02, 0.96, '(b)', transform=ax2.transAxes, fontsize=20, va='top')

ax3 = axes[2]
rmse_filtered = np.array(all_rmse)[np.array(all_rmse) <= 0.08]
ax3.hist(rmse_filtered, color='gray', **hist_kwargs)
ax3.set_xlabel('RMSE', fontsize=22)
ax3.set_ylabel('Frequency', fontsize=22)
ax3.set_xlim(0.00, 0.08)
ax3.grid(True, alpha=0.3, linestyle='--')
ax3.tick_params(axis='both', labelsize=20)
ax3.xaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
ax3.text(0.02, 0.97, '(c)', transform=ax3.transAxes, fontsize=20, va='top')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'metrics_frequency_distribution.png'), bbox_inches='tight', dpi=300)
plt.close()

# ==================== 3. scatter_density_plot.png ====================
print("Creating reflectance scatter density plot...")
plt.figure(figsize=(10, 8), dpi=150)

all_hyper_flat = np.concatenate(all_hyper)
all_reconstructed_flat = np.concatenate(all_reconstructed)
mask = (all_hyper_flat <= 1) & (all_reconstructed_flat <= 1)
all_hyper_filtered = all_hyper_flat[mask]
all_reconstructed_filtered = all_reconstructed_flat[mask]

global_rmse = np.sqrt(mean_squared_error(all_hyper_filtered, all_reconstructed_filtered))
global_r2 = r2_score(all_hyper_filtered, all_reconstructed_filtered)
global_bias = np.mean(all_hyper_filtered - all_reconstructed_filtered)

# Downsample
if len(all_hyper_filtered) > 10000:
    sample_size = int(len(all_hyper_filtered) * 0.2)
    indices = random.sample(range(len(all_hyper_filtered)), sample_size)
    all_hyper_filtered = all_hyper_filtered[indices]
    all_reconstructed_filtered = all_reconstructed_filtered[indices]

xy = np.vstack([all_hyper_filtered, all_reconstructed_filtered])
try:
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    scatter = plt.scatter(all_hyper_filtered[idx], all_reconstructed_filtered[idx],
                          c=z[idx], s=5, alpha=0.7, cmap='jet')
    cbar = plt.colorbar(scatter, shrink=0.8, pad=0.03)
    cbar.ax.set_position([0.78, 0.65, 0.03, 0.20])
    cbar.set_label('Point density', fontsize=20)
    cbar.ax.tick_params(labelsize=20)
except Exception as e:
    plt.scatter(all_hyper_filtered, all_reconstructed_filtered, s=5, alpha=0.3, color='blue')

plt.plot([0, 1], [0, 1], 'k--', linewidth=2, alpha=0.8)
plt.xlabel('Reference reflectance', fontsize=20)
plt.ylabel('GSV-C simulated reflectance', fontsize=20)
plt.xlim(0, 1.0)
plt.ylim(0, 1.0)
plt.gca().set_aspect('equal', adjustable='box')
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)

stats_text = (f'R² = {global_r2:.4f}\nBias = {global_bias:.4f}\nRMSE = {global_rmse:.4f}\n------ 1:1 Line')
plt.text(0.05, 0.75, stats_text, fontsize=20, color='black', va='bottom')
plt.legend(loc='upper left', fontsize=20, frameon=False, bbox_to_anchor=(0.02, 0.94))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'scatter_density_plot.png'), bbox_inches='tight', dpi=300)
plt.close()

# ==================== 4. Export reconstructed hyperspectral data to CSV ====================
print("Exporting reconstructed hyperspectral data to CSV...")

# Convert to numpy arrays
hyper_array = np.array(all_hyper)
reconstructed_array = np.array(all_reconstructed)

# Create column names for wavelengths
wavelength_cols = [f'{wl}nm' for wl in WVL]

# Create reference CSV
ref_df = pd.DataFrame(hyper_array, columns=wavelength_cols)
ref_df.insert(0, 'Sample_ID', range(1, len(ref_df) + 1))
ref_df.to_csv(os.path.join(output_dir, 'reference_spectra.csv'), index=False)
print(f"  Reference spectra saved: {ref_df.shape[0]} samples × {ref_df.shape[1]-1} wavelengths")

# Create simulated CSV
sim_df = pd.DataFrame(reconstructed_array, columns=wavelength_cols)
sim_df.insert(0, 'Sample_ID', range(1, len(sim_df) + 1))
sim_df.to_csv(os.path.join(output_dir, 'simulated_spectra.csv'), index=False)
print(f"  Simulated spectra saved: {sim_df.shape[0]} samples × {sim_df.shape[1]-1} wavelengths")

# ==================== 5. statistics_report.txt ====================
print("Generating statistics report...")

with open(os.path.join(output_dir, 'statistics_report.txt'), 'w', encoding='utf-8') as f:
    f.write('=== SPECTRAL VALIDATION RESULTS ===\n\n')
    f.write(f'R²: {global_r2:.4f}\n')
    f.write(f'Bias: {global_bias:.4f}\n')
    f.write(f'RMSE: {global_rmse:.4f}\n')
    f.write(f'Total Points: {len(all_hyper_filtered)}\n')

print("Processing complete!")