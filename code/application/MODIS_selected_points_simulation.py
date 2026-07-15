import numpy as np
import numpy.linalg as la
import matplotlib.pyplot as plt
import pandas as pd
import os
from osgeo import gdal
from sklearn.metrics import r2_score
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 14

# ==================== Configuration Parameters ====================
WVL = np.arange(400, 2401, 10)

# MODIS bands configuration - sorted by wavelength (ascending)
MODIS_BANDS_SORTED = [
    {'name': 'band3', 'center': 469, 'range': (459, 479)},
    {'name': 'band4', 'center': 555, 'range': (545, 565)},
    {'name': 'band1', 'center': 645, 'range': (620, 670)},
    {'name': 'band2', 'center': 860, 'range': (841, 876)},
    {'name': 'band5', 'center': 1240, 'range': (1230, 1250)},
    {'name': 'band6', 'center': 1640, 'range': (1628, 1652)},
    {'name': 'band7', 'center': 2130, 'range': (2105, 2155)}
]

MODIS_CENTERS = [b['center'] for b in MODIS_BANDS_SORTED]
MODIS_WVL_RANGES = [b['range'] for b in MODIS_BANDS_SORTED]

# MODIS band order in TIF file (for reading)
MODIS_TIF_ORDER = {
    'band1': 0,  # 645nm
    'band2': 1,  # 860nm
    'band3': 2,  # 469nm
    'band4': 3,  # 555nm
    'band5': 4,  # 1240nm
    'band6': 5,  # 1640nm
    'band7': 6  # 2130nm
}

CLASS_NAMES = {
    1: 'Evergreen needleleaf forests', 2: 'Evergreen broadleaf forests',
    3: 'Deciduous needleleaf forests', 4: 'Deciduous broadleaf forests',
    5: 'Mixed forests', 6: 'Closed shrublands', 7: 'Open shrublands',
    8: 'Woody savannas', 9: 'Savannas', 10: 'Grasslands',
    11: 'Permanent wetlands', 12: 'Croplands', 13: 'Urban and built-up lands',
    14: 'Cropland/natural vegetation mosaics', 15: 'Permanent snow and ice',
    16: 'Barren', 17: 'Water bodies'
}

CLASS_COLORS = {
    1: '#05450a', 2: '#086a10', 3: '#54a708', 4: '#78d203', 5: '#009900',
    6: '#c6b044', 7: '#dcd159', 8: '#dade48', 9: '#fbff13', 10: '#b6ff05',
    11: '#27ff87', 12: '#c24f44', 13: '#a5a5a5', 14: '#ff6d4c', 15: '#69fff8',
    16: '#f9ffa4', 17: '#1c0dff'
}

# Land cover type groups
GROUP1 = [1, 2, 3, 4, 5]  # Forest types
GROUP2 = [6, 7, 8, 9]  # Shrubland and savanna types
GROUP3 = [10, 12, 14]  # Grassland and cropland types
GROUP4 = [11, 13, 15, 16, 17]  # Wetlands, urban, snow, barren, water

# Line styles
LINE_STYLES = ['-', (0, (7, 1)), '--', '-.', ':', (0, (3, 1, 1, 1))]


def read_modis_window(tif_path, lon, lat, window_size=11, scale_factor=0.0001):
    """
    Extract a window from MODIS multi-band TIF file.
    Returns: (n_pixels, 7) array with bands sorted by wavelength.
    """
    ds = gdal.Open(tif_path)
    transform = ds.GetGeoTransform()
    col = int((lon - transform[0]) / transform[1])
    row = int((lat - transform[3]) / transform[5])

    half = window_size // 2
    col_start = max(0, col - half)
    col_end = min(ds.RasterXSize, col + half + 1)
    row_start = max(0, row - half)
    row_end = min(ds.RasterYSize, row + half + 1)

    data = []
    for i in range(1, ds.RasterCount + 1):
        band = ds.GetRasterBand(i)
        d = band.ReadAsArray(col_start, row_start, col_end - col_start, row_end - row_start)
        data.append(d.astype(np.float32) * scale_factor)

    ds = None
    data = np.array(data)

    # Reorder to wavelength-sorted order
    sorted_data = []
    for band_info in MODIS_BANDS_SORTED:
        tif_idx = MODIS_TIF_ORDER[band_info['name']]
        sorted_data.append(data[tif_idx, :, :])

    sorted_data = np.array(sorted_data)
    return sorted_data.reshape(7, -1).T


def load_spectral_vectors(csv_path):
    """
    Load spectral vectors (endmember spectra).

    IMPORTANT: This function expects the transposed format where:
    - Columns: spectral vectors (4 vectors)
    - Rows: wavelengths (201 rows)

    Returns:
        A: (n_vectors, 7) - spectral vector reflectance at MODIS bands
        H_full: (n_vectors, 201) - full spectral vectors
        wavelengths: (201,) - wavelength array
    """
    df = pd.read_csv(csv_path)
    wavelengths = df.iloc[:, 0].values

    # Get all spectral vectors (each column is a spectral vector)
    # Shape: (201, n_vectors) - 201 wavelengths × 4 vectors
    H_full_original = df.iloc[:, 1:].values.T  # Transpose to (n_vectors, 201)

    print(f"Original H_full shape: {H_full_original.shape}")
    print(f"Number of spectral vectors: {H_full_original.shape[0]}")
    print(f"Number of wavelengths: {H_full_original.shape[1]}")

    # Extract MODIS bands from the full spectra
    used_indices = []
    print("\nMODIS band matching results:")
    for band_info in MODIS_BANDS_SORTED:
        modis_wl = band_info['center']
        idx = np.argmin(np.abs(wavelengths - modis_wl))
        used_indices.append(idx)
        print(f"  {band_info['name']}: {modis_wl}nm -> {wavelengths[idx]}nm")

    # A: (n_vectors, 7) - spectral vector reflectance at MODIS bands
    A = H_full_original[:, used_indices]  # Shape: (n_vectors, 7)
    print(f"\nSpectral vector matrix A shape: {A.shape} (vectors × MODIS_bands)")

    # H_full: (n_vectors, 201) - full spectral vectors
    H_full = H_full_original  # Shape: (n_vectors, 201)

    return A, H_full, wavelengths


def calculate_coefficients(modis_reflectance, A):
    """
    Calculate coefficients using least squares method.

    Args:
        modis_reflectance: (n_pixels, 7) - MODIS reflectances
        A: (n_vectors, 7) - spectral vector reflectances at MODIS bands

    Returns:
        coefficients: (n_pixels, n_vectors)
        r2_scores: (n_pixels,)
    """
    n_pixels = modis_reflectance.shape[0]
    n_vectors = A.shape[0]
    coefficients = np.zeros((n_pixels, n_vectors))
    r2_scores = np.zeros(n_pixels)

    # Transpose A for least squares: we want to solve A^T * coeff = b
    # A is (n_vectors, 7), so A.T is (7, n_vectors)
    A_T = A.T  # Shape: (7, n_vectors)

    for i in range(n_pixels):
        b = modis_reflectance[i, :]  # Shape: (7,)
        if np.any(np.isnan(b)):
            coefficients[i, :] = np.nan
            r2_scores[i] = np.nan
            continue

        try:
            # Solve A_T @ coeff = b
            coeff, _, _, _ = np.linalg.lstsq(A_T, b, rcond=None)
            coefficients[i, :] = coeff

            # Calculate R²
            reconstructed = A_T @ coeff
            ss_res = np.sum((b - reconstructed) ** 2)
            ss_tot = np.sum((b - np.mean(b)) ** 2)
            r2_scores[i] = 1 - (ss_res / ss_tot) if ss_tot > 1e-10 else 0
        except:
            coefficients[i, :] = np.nan
            r2_scores[i] = np.nan

    return coefficients, r2_scores


def simulate_hyperspectral(coefficients, H_full):
    """
    Simulate hyperspectral reflectance from coefficients.

    Args:
        coefficients: (n_pixels, n_vectors) - abundance coefficients
        H_full: (n_vectors, 201) - full spectral vectors

    Returns:
        simulated: (n_pixels, 201) - simulated hyperspectral spectra
    """
    return np.dot(coefficients, H_full)


def load_coordinates_from_csv(csv_path, lon_col='lon', lat_col='lat', class_col='class_id'):
    """Load coordinates from CSV file."""
    df = pd.read_csv(csv_path)
    coordinate_list = []
    for _, row in df.iterrows():
        lon = float(row[lon_col])
        lat = float(row[lat_col])
        class_id = int(row[class_col])
        if class_id in CLASS_NAMES:
            coordinate_list.append((lon, lat, class_id))
    print(f"Loaded {len(coordinate_list)} coordinate points from CSV file")
    return coordinate_list


def process_all_classes(coordinate_list, A, H_full, modis_tif_path, output_dir):
    """Process all land cover classes."""
    os.makedirs(output_dir, exist_ok=True)

    class_results = {}
    all_hyper_spectra = []  # Store for CSV export
    all_coords = []  # Store coordinates
    all_class_ids = []  # Store class IDs

    for lon, lat, class_id in coordinate_list:
        print(f"\nProcessing: {CLASS_NAMES[class_id]} ({lon}, {lat})")

        try:
            modis_data = read_modis_window(modis_tif_path, lon, lat, 11)
            coeffs, r2_pixel = calculate_coefficients(modis_data, A)
            hyper = simulate_hyperspectral(coeffs, H_full)

            mean_hyper = np.mean(hyper, axis=0)
            std_hyper = np.std(hyper, axis=0)
            mean_modis = np.mean(modis_data, axis=0)
            std_modis = np.std(modis_data, axis=0)
            mean_r2 = np.mean(r2_pixel)

            # Store for CSV export
            all_hyper_spectra.append(mean_hyper)
            all_coords.append((lon, lat))
            all_class_ids.append(class_id)

            if class_id not in class_results:
                class_results[class_id] = {
                    'mean_hyper': [], 'std_hyper': [],
                    'mean_modis': [], 'std_modis': [],
                    'r2': []
                }

            class_results[class_id]['mean_hyper'].append(mean_hyper)
            class_results[class_id]['std_hyper'].append(std_hyper)
            class_results[class_id]['mean_modis'].append(mean_modis)
            class_results[class_id]['std_modis'].append(std_modis)
            class_results[class_id]['r2'].append(mean_r2)

            print(f"  ✓ Successfully processed, R²={mean_r2:.4f}")

        except Exception as e:
            print(f"  ✗ Processing failed: {e}")
            continue

    # Export simulated hyperspectral spectra to CSV
    export_hyperspectral_csv(all_hyper_spectra, all_coords, all_class_ids, output_dir)

    final_results = {}
    for class_id, results in class_results.items():
        if len(results['mean_hyper']) > 0:
            final_results[class_id] = {
                'mean_hyper': np.mean(results['mean_hyper'], axis=0),
                'std_hyper': np.mean(results['std_hyper'], axis=0),
                'mean_modis': np.mean(results['mean_modis'], axis=0),
                'std_modis': np.mean(results['std_modis'], axis=0),
                'mean_r2': np.mean(results['r2']),
                'n_samples': len(results['mean_hyper'])
            }
            print(f"\n{class_id}: {CLASS_NAMES[class_id]}")
            print(f"  Number of samples: {final_results[class_id]['n_samples']}")
            print(f"  Mean R²: {final_results[class_id]['mean_r2']:.4f}")

    return final_results


def export_hyperspectral_csv(all_hyper_spectra, all_coords, all_class_ids, output_dir):
    """
    Export simulated hyperspectral spectra to CSV file.
    """
    if len(all_hyper_spectra) == 0:
        print("No hyperspectral spectra to export.")
        return

    # Create column names for wavelengths
    wavelength_cols = [f'{wl}nm' for wl in WVL]

    # Build DataFrame
    data_dict = {
        'Sample_ID': range(1, len(all_hyper_spectra) + 1),
        'Class_ID': all_class_ids,
        'Class_Name': [CLASS_NAMES[cid] for cid in all_class_ids],
        'Longitude': [coord[0] for coord in all_coords],
        'Latitude': [coord[1] for coord in all_coords],
    }

    # Add reflectance columns
    for i, wl in enumerate(WVL):
        data_dict[f'{wl}nm'] = [spec[i] for spec in all_hyper_spectra]

    df = pd.DataFrame(data_dict)
    df.to_csv(os.path.join(output_dir, 'simulated_hyperspectral_spectra.csv'), index=False)
    print(f"\nExported {len(all_hyper_spectra)} simulated spectra to: {output_dir}/simulated_hyperspectral_spectra.csv")
    print(f"  Shape: {df.shape[0]} samples × {df.shape[1]} columns (including metadata)")


def plot_grouped_results(final_results, output_dir):
    """Plot grouped results in four subplots."""
    groups = [
        {'name': 'Forest Types', 'classes': GROUP1, 'title': 'Forest Types', 'ymax': 0.6},
        {'name': 'Shrubland & Savanna', 'classes': GROUP2, 'title': 'Shrubland & Savanna', 'ymax': 0.8},
        {'name': 'Grassland & Cropland', 'classes': GROUP3, 'title': 'Grassland & Cropland', 'ymax': 0.8},
        {'name': 'Other Types', 'classes': GROUP4, 'title': 'Wetlands, Urban, Snow, Barren, Water', 'ymax': 1.0}
    ]

    fig, axes = plt.subplots(2, 2, figsize=(18, 14), dpi=150)
    axes = axes.flatten()

    xticks = [400, 900, 1400, 1900, 2400]
    xticklabels = ['400', '900', '1400', '1900', '2400']

    for idx, group in enumerate(groups):
        ax = axes[idx]

        available_classes = [c for c in group['classes'] if c in final_results]

        if not available_classes:
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes, fontsize=16)
            ax.set_title(group['title'], fontsize=16, fontweight='bold')
            ax.set_xlim(400, 2400)
            ax.set_ylim(0, group['ymax'])
            ax.set_xticks(xticks)
            ax.set_xticklabels(xticklabels, fontsize=18)
            continue

        for i, class_id in enumerate(available_classes):
            results = final_results[class_id]
            color = CLASS_COLORS[class_id]
            line_style = LINE_STYLES[i % len(LINE_STYLES)]

            ax.plot(WVL, results['mean_hyper'],
                    color=color,
                    linestyle=line_style,
                    linewidth=2.5,
                    alpha=0.9,
                    label=f"{CLASS_NAMES[class_id]}")

            ax.fill_between(WVL,
                            results['mean_hyper'] - results['std_hyper'],
                            results['mean_hyper'] + results['std_hyper'],
                            color=color, alpha=0.15)

            for j, center in enumerate(MODIS_CENTERS):
                if j < len(results['mean_modis']):
                    ax.scatter(center, results['mean_modis'][j],
                               marker='o', s=50, c=color, edgecolors='black',
                               linewidths=1.2, zorder=5, alpha=0.8)
                    ax.errorbar(center, results['mean_modis'][j],
                                yerr=results['std_modis'][j],
                                fmt='none', ecolor='black', capsize=3,
                                capthick=1.2, alpha=0.6)

        ax.set_xlabel('Wavelength (nm)', fontsize=18)
        ax.set_ylabel('Reflectance', fontsize=18)
        ax.set_xlim(400, 2400)
        ax.set_ylim(0, group['ymax'])
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels, fontsize=18)
        ax.tick_params(axis='y', labelsize=18)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='upper right', fontsize=18, framealpha=0.9, ncol=1)

        for wvl_range in MODIS_WVL_RANGES:
            ax.axvspan(wvl_range[0], wvl_range[1], alpha=0.15, color='gray')

    plt.suptitle('High Spectral Reflectance Simulation by Land Cover Type',
                 fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, 'reflectance_comparison_grouped.png'),
                dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'reflectance_comparison_grouped.pdf'),
                bbox_inches='tight')
    plt.close()
    print(f"\nGrouped comparison plot saved to: {output_dir}")


def save_detailed_results(final_results, output_dir):
    """Save detailed results to CSV files."""
    for class_id, results in final_results.items():
        hyper_df = pd.DataFrame({
            'Wavelength': WVL,
            'Mean_Reflectance': results['mean_hyper'],
            'Std_Reflectance': results['std_hyper']
        })
        safe_name = CLASS_NAMES[class_id].replace(' ', '_').replace('/', '_')
        hyper_df.to_csv(os.path.join(output_dir, f'{class_id:02d}_{safe_name}_hyper.csv'), index=False)

    r2_summary = []
    for class_id, results in final_results.items():
        r2_summary.append({
            'Class_ID': class_id,
            'Class_Name': CLASS_NAMES[class_id],
            'Mean_R2': results['mean_r2'],
            'N_Samples': results['n_samples']
        })
    r2_df = pd.DataFrame(r2_summary)
    r2_df.to_csv(os.path.join(output_dir, 'r2_summary.csv'), index=False)

    print(f"\nDetailed results saved to: {output_dir}")


if __name__ == "__main__":
    coordinates_csv = r'MODIS_selected_points csv dir'
    spectral_vectors_csv = r'GSV-C/SV csv dir'
    modis_tif_path = r'MODIS mosaic tif dir'
    output_dir = r'output dir'

    print("=" * 60)
    print("Loading spectral vectors...")
    print("=" * 60)
    A, H_full, wavelengths = load_spectral_vectors(spectral_vectors_csv)

    print("\n" + "=" * 60)
    print("Loading coordinate points...")
    print("=" * 60)
    coordinate_list = load_coordinates_from_csv(
        coordinates_csv,
        lon_col='longitude',
        lat_col='latitude',
        class_col='ID'
    )

    if len(coordinate_list) == 0:
        print("Error: No valid coordinate points to process!")
        exit(1)

    print("\n" + "=" * 60)
    print("Processing land cover data...")
    print("=" * 60)
    final_results = process_all_classes(
        coordinate_list, A, H_full, modis_tif_path, output_dir
    )

    if len(final_results) == 0:
        print("Error: No land cover classes were successfully processed!")
        exit(1)

    print("\n" + "=" * 60)
    print("Generating grouped comparison plot...")
    print("=" * 60)
    plot_grouped_results(final_results, output_dir)

    save_detailed_results(final_results, output_dir)

    print("\n" + "=" * 60)
    print("Processing complete!")
    print(f"Results saved to: {output_dir}")
    print("=" * 60)