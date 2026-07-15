import h5py
import numpy as np
import os
import re
from scipy.interpolate import interp1d


def PRISMA_process(folder_path, output_file):
    # Define spectral parameters
    original_wavelengths = np.linspace(400, 2500, 239)
    target_wavelengths = np.arange(400, 2401, 10)
    target_wavelengths_nm = target_wavelengths  # Save wavelengths for header

    # Create valid band mask (400-2400nm)
    valid_bands = (original_wavelengths >= 400) & (original_wavelengths <= 2400)
    filtered_wavelengths = original_wavelengths[valid_bands]

    all_spectra = []
    all_coordinates = []  # Store longitude and latitude
    all_years_months = []  # Store year and month

    # Process each HE5 file
    for filename in sorted(os.listdir(folder_path)):
        if filename.endswith('.he5'):
            file_path = os.path.join(folder_path, filename)
            print(f"\nProcessing file: {filename}")

            # Extract year and month from filename
            # Filename example: PRS_L2D_STD_20210702032730_20210702032735_0001
            date_match = re.search(r'(\d{4})(\d{2})(\d{2})', filename)
            if date_match:
                year = date_match.group(1)  # Year: 2021
                month = date_match.group(2)  # Month: 07
            else:
                year = "0000"
                month = "00"
                print(f"Warning: Unable to extract date from filename {filename}")

            year_int = int(year)
            month_int = int(month)
            print(f"Year: {year}, Month: {month}")

            try:
                with h5py.File(file_path, 'r') as hf:
                    # Read data and normalize
                    vnir = hf['HDFEOS/SWATHS/PRS_L2D_HCO/Data Fields/VNIR_Cube'][:] / 65535.0
                    swir = hf['HDFEOS/SWATHS/PRS_L2D_HCO/Data Fields/SWIR_Cube'][:] / 65535.0

                    # Read latitude and longitude data
                    latitude = hf['HDFEOS/SWATHS/PRS_L2D_HCO/Geolocation Fields/Latitude'][:]
                    longitude = hf['HDFEOS/SWATHS/PRS_L2D_HCO/Geolocation Fields/Longitude'][:]

                    # Transpose and combine (bands × rows × columns)
                    vnir = np.flip(vnir.transpose(1, 0, 2), axis=0)
                    swir = np.flip(swir.transpose(1, 0, 2), axis=0)
                    combined = np.concatenate((vnir, swir), axis=0)

                    # Process latitude and longitude data similarly
                    latitude = np.flip(latitude.transpose(1, 0), axis=0)
                    longitude = np.flip(longitude.transpose(1, 0), axis=0)

                    # Filter valid bands (400-2400nm)
                    combined = combined[valid_bands, :, :]

                    # Convert to 2D (bands × pixels)
                    combined_2d = combined.reshape(combined.shape[0], -1)
                    print(f"Original data shape: {combined_2d.shape}")

                    # 1. Remove all-zero columns (invalid pixels)
                    col_mask = np.any(combined_2d > 0.0001, axis=0)
                    combined_2d = combined_2d[:, col_mask]

                    # Process latitude and longitude similarly
                    lat_2d = latitude.reshape(-1)
                    lon_2d = longitude.reshape(-1)
                    lat_2d = lat_2d[col_mask]
                    lon_2d = lon_2d[col_mask]

                    # 2. Remove all-zero rows (invalid bands) before interpolation
                    row_mask = np.any(combined_2d > 0.0001, axis=1)
                    valid_spectra = combined_2d[row_mask, :]
                    valid_wavelengths = filtered_wavelengths[row_mask]

                    print(f"Valid bands: {len(valid_wavelengths)}/{len(filtered_wavelengths)}")

                    if len(valid_wavelengths) < 10:
                        print("Warning: Insufficient valid bands, skipping this file")
                        continue

                    # Spatial sampling parameters
                    submatrix_size = 201
                    height, width = combined.shape[1], combined.shape[2]
                    sampled_spectra = []
                    sampled_coords = []  # Store sampled longitude and latitude
                    sampled_years_months = []  # Store sampled year and month

                    for i in range(0, height, submatrix_size):
                        for j in range(0, width, submatrix_size):
                            if i + submatrix_size <= height and j + submatrix_size <= width:
                                # Extract center pixel of subregion
                                center_i = i + submatrix_size // 2
                                center_j = j + submatrix_size // 2

                                spectrum = combined[:, center_i, center_j]
                                lat_val = latitude[center_i, center_j]
                                lon_val = longitude[center_i, center_j]

                                # Use valid band data
                                valid_spectrum = spectrum[row_mask]

                                # Only process spectra with valid data
                                if np.any(valid_spectrum > 0.0001):
                                    # Spectral resampling
                                    interp_func = interp1d(
                                        valid_wavelengths,
                                        valid_spectrum,
                                        kind='linear',
                                        fill_value="extrapolate",
                                        bounds_error=False
                                    )
                                    resampled = interp_func(target_wavelengths)

                                    if len(resampled) == len(target_wavelengths):
                                        sampled_spectra.append(resampled)
                                        sampled_coords.append([lon_val, lat_val])  # Longitude, Latitude
                                        sampled_years_months.append([year_int, month_int])  # Year, Month

                    if sampled_spectra:
                        sampled_array = np.array(sampled_spectra)
                        coords_array = np.array(sampled_coords)
                        years_months_array = np.array(sampled_years_months)
                        print(f"Collected valid spectra: {sampled_array.shape}, Coordinates: {coords_array.shape}")
                        all_spectra.append(sampled_array)
                        all_coordinates.append(coords_array)
                        all_years_months.append(years_months_array)

            except Exception as e:
                print(f"Processing error: {str(e)}")
                continue

    # Merge final results
    if all_spectra:
        final_data = np.vstack(all_spectra)
        final_coords = np.vstack(all_coordinates)
        final_years_months = np.vstack(all_years_months)

        print(f"\nMerged spectra shape: {final_data.shape}")
        print(f"Merged coordinates shape: {final_coords.shape}")
        print(f"Merged year-month shape: {final_years_months.shape}")

        # Final quality control
        final_data = np.clip(final_data, 0, 1)

        # Remove possible all-zero rows
        valid_rows = np.any(final_data > 0.0001, axis=1)
        final_data = final_data[valid_rows, :]
        final_coords = final_coords[valid_rows, :]
        final_years_months = final_years_months[valid_rows, :]

        print(f"Final valid spectra count: {final_data.shape[0]}")

        # Merge year, month, longitude, latitude and spectral data (first two columns are year and month, next two are longitude and latitude)
        combined_output = np.column_stack([final_years_months, final_coords, final_data])

        # Create column names (Year, Month, Longitude, Latitude, then each wavelength)
        header_cols = ['Year', 'Month', 'Longitude', 'Latitude']
        wavelength_cols = [f'{wvl}nm' for wvl in target_wavelengths_nm]
        all_columns = header_cols + wavelength_cols
        header = ','.join(all_columns)

        np.savetxt(output_file, combined_output, fmt='%.6f', delimiter=',', header=header, comments='')
        print(f"Data saved to {output_file}")
        print(f"Output format: first two columns are [Year, Month], next two are [Longitude, Latitude], remaining columns are spectral reflectance")
        print(f"Header: {header}")
    else:
        print("Warning: No valid data found")


# Usage example
PRISMA_process(r"Your filedir",
               r"Output csv dir")