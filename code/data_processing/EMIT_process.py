#
# import netCDF4 as nc
# import glob
# import numpy as np
# import os
# from scipy.interpolate import interp1d
# import re
#
#
# def NETCDF4_process_streaming(filedir, outfile):
#     ref_files = glob.glob(filedir + '*EMIT_L2A_RFL_*')
#     mask_files = filedir + '*EMIT_L2A_MASK_*'
#     refuncert_files = filedir + '*EMIT_L2A_RFLUNCERT_*'
#
#     # wavelength
#     original_wavelengths = np.linspace(381, 2493, 285)
#     target_wavelengths = np.arange(400, 2401, 10)
#     valid_bands = (original_wavelengths >= 400) & (original_wavelengths <= 2400)
#     filtered_wavelengths = original_wavelengths[valid_bands]
#
#     first_file = True
#     total_spectra = 0
#
#     for ref_file in ref_files:
#         with nc.Dataset(ref_file) as ref_nc:
#             ref_matrix = ref_nc.variables['reflectance'][:]
#             location_group = ref_nc.groups['location']
#             lat_matrix = location_group.variables['lat'][:]
#             lon_matrix = location_group.variables['lon'][:]
#
#             # extract date
#             filename = os.path.basename(ref_file)
#             date_match = re.search(r'(\d{4})(\d{2})(\d{2})T', filename)
#             if date_match:
#                 year = int(date_match.group(1))
#                 month = int(date_match.group(2))
#             else:
#                 year, month = 0, 0
#
#             print(f"processing: {filename}, shape: {ref_matrix.shape}")
#
#             # Transform to 2D
#             ref_2d = ref_matrix.reshape(-1, 285)
#             lat_2d = lat_matrix.reshape(-1, 1)
#             lon_2d = lon_matrix.reshape(-1, 1)
#
#             ref_filtered = ref_2d[:, valid_bands]
#             ref_clipped = np.clip(ref_filtered, 0, 1)
#
#             file_id = ref_file[-30:]
#
#             # 找匹配文件
#             mask_file = None
#             for f in glob.glob(mask_files):
#                 if f[-30:] == file_id:
#                     mask_file = f
#                     break
#
#             uncert_file = None
#             for f in glob.glob(refuncert_files):
#                 if f[-30:] == file_id:
#                     uncert_file = f
#                     break
#
#             if mask_file is None or uncert_file is None:
#                 print(f"  跳过: 找不到匹配的mask或uncert文件")
#                 continue
#
#             with nc.Dataset(mask_file) as mask_nc:
#                 mask_data = mask_nc.variables['mask'][:]
#                 mask_2d = mask_data.reshape(-1, 8)
#
#             with nc.Dataset(uncert_file) as uncert_nc:
#                 uncert_data = uncert_nc.variables['reflectance_uncertainty'][:]
#                 uncert_2d = uncert_data.reshape(-1, 285)
#                 uncert_filtered = uncert_2d[:, valid_bands]
#
#             # merge
#             year_col = np.full((lat_2d.shape[0], 1), year)
#             month_col = np.full((lat_2d.shape[0], 1), month)
#             combined = np.hstack([year_col, month_col, lat_2d, lon_2d, mask_2d, uncert_filtered, ref_clipped])
#
#             height, width = uncert_data.shape[0], uncert_data.shape[1]
#             combined_3d = combined.reshape(height, width, -1)
#
#             # sample
#             submatrix_size = 201
#             center_idx = submatrix_size // 2
#             sampled_spectra = []
#
#             for i in range(0, height, submatrix_size):
#                 for j in range(0, width, submatrix_size):
#                     if i + submatrix_size <= height and j + submatrix_size <= width:
#                         patch = combined_3d[i:i + submatrix_size, j:j + submatrix_size, :]
#                         center_pixel = patch[center_idx, center_idx, :]
#                         year_month_lat_lon = center_pixel[:4]
#                         spectrum = center_pixel[4 + 8 + uncert_filtered.shape[1]:]
#
#                         interp_func = interp1d(filtered_wavelengths, spectrum, kind='linear',
#                                                fill_value='extrapolate', bounds_error=False)
#                         resampled = interp_func(target_wavelengths)
#                         full_spectrum = np.concatenate([year_month_lat_lon, resampled])
#                         sampled_spectra.append(full_spectrum)
#
#             if sampled_spectra:
#                 sampled_array = np.array(sampled_spectra)
#                 # write
#                 mode = 'w' if first_file else 'a'
#                 header = 'Year,Month,Latitude,Longitude,' + ','.join(
#                     [f'{wvl}nm' for wvl in target_wavelengths]) if first_file else ''
#                 with open(outfile, mode) as f:
#                     if header:
#                         f.write(header + '\n')
#                     np.savetxt(f, sampled_array, fmt='%.5f', delimiter=',')
#                 first_file = False
#                 total_spectra += len(sampled_spectra)
#                 print(f"  sample {len(sampled_spectra)} spectra， {total_spectra} in total")
#
#     print(f"Done! {total_spectra} spectra in total. Saved to {outfile}")
#
#
# if __name__ == '__main__':
#     NETCDF4_process_streaming(r"your file directory",
#                               r'output csv directory')
import netCDF4 as nc
import glob
import numpy as np
import os
from scipy.interpolate import interp1d
import re


def NETCDF4_process_streaming(filedir, outfile):
    ref_files = glob.glob(filedir + '*EMIT_L2A_RFL_*')

    # wavelength
    original_wavelengths = np.linspace(381, 2493, 285)
    target_wavelengths = np.arange(400, 2401, 10)
    valid_bands = (original_wavelengths >= 400) & (original_wavelengths <= 2400)
    filtered_wavelengths = original_wavelengths[valid_bands]

    first_file = True
    total_spectra = 0

    for ref_file in ref_files:
        with nc.Dataset(ref_file) as ref_nc:
            ref_matrix = ref_nc.variables['reflectance'][:]
            location_group = ref_nc.groups['location']
            lat_matrix = location_group.variables['lat'][:]
            lon_matrix = location_group.variables['lon'][:]

            # extract date
            filename = os.path.basename(ref_file)
            date_match = re.search(r'(\d{4})(\d{2})(\d{2})T', filename)
            if date_match:
                year = int(date_match.group(1))
                month = int(date_match.group(2))
            else:
                year, month = 0, 0

            print(f"processing: {filename}, shape: {ref_matrix.shape}")

            # Transform to 2D
            ref_2d = ref_matrix.reshape(-1, 285)
            lat_2d = lat_matrix.reshape(-1, 1)
            lon_2d = lon_matrix.reshape(-1, 1)

            ref_filtered = ref_2d[:, valid_bands]
            ref_clipped = np.clip(ref_filtered, 0, 1)

            # merge
            year_col = np.full((lat_2d.shape[0], 1), year)
            month_col = np.full((lat_2d.shape[0], 1), month)
            combined = np.hstack([year_col, month_col, lat_2d, lon_2d, ref_clipped])

            height, width = ref_matrix.shape[0], ref_matrix.shape[1]
            combined_3d = combined.reshape(height, width, -1)

            # sample
            submatrix_size = 201
            center_idx = submatrix_size // 2
            sampled_spectra = []

            for i in range(0, height, submatrix_size):
                for j in range(0, width, submatrix_size):
                    if i + submatrix_size <= height and j + submatrix_size <= width:
                        patch = combined_3d[i:i + submatrix_size, j:j + submatrix_size, :]
                        center_pixel = patch[center_idx, center_idx, :]
                        year_month_lat_lon = center_pixel[:4]
                        spectrum = center_pixel[4:]

                        interp_func = interp1d(filtered_wavelengths, spectrum, kind='linear',
                                               fill_value='extrapolate', bounds_error=False)
                        resampled = interp_func(target_wavelengths)
                        full_spectrum = np.concatenate([year_month_lat_lon, resampled])
                        sampled_spectra.append(full_spectrum)

            if sampled_spectra:
                sampled_array = np.array(sampled_spectra)
                # write
                mode = 'w' if first_file else 'a'
                header = 'Year,Month,Latitude,Longitude,' + ','.join(
                    [f'{wvl}nm' for wvl in target_wavelengths]) if first_file else ''
                with open(outfile, mode) as f:
                    if header:
                        f.write(header + '\n')
                    np.savetxt(f, sampled_array, fmt='%.5f', delimiter=',')
                first_file = False
                total_spectra += len(sampled_spectra)
                print(f"  sample {len(sampled_spectra)} spectra， {total_spectra} in total")

    print(f"Done! {total_spectra} spectra in total. Saved to {outfile}")


if __name__ == '__main__':
    NETCDF4_process_streaming(r"Your filedir",
                              r'Output csv dir')