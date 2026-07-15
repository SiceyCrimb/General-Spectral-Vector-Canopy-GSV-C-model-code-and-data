# # !/usr/bin/env python
# # -*- coding: utf-8 -*-
## The processing is divided into three steps: convert hdf to tif files, reproject tif files to WGS84, and merge tif files. When running each step, comment out the other two parts, and pay attention to modifying the input and output paths of the files.

#1. Run this step first to convert all to tif
import os
import glob
from osgeo import gdal, osr

# ==================== Set your paths directly here ====================
# Set input folder path (location of .hdf files)
INPUT_FOLDER = r"Your hdf filedir"  # Modify to your actual path

# Set output folder path (location for generated tif files)
OUTPUT_FOLDER = r"output tif dir"  # Modify to your desired save location

# Whether to enable LZW compression
ENABLE_COMPRESS = True


# ==============================================================

def extract_modis_bands(hdf_file, output_tif, compress=True):
    """
    Extract B01-B07 bands from a single MOD09A1 HDF file and save as a multi-band GeoTIFF

    Parameters:
        hdf_file: Input .hdf file path
        output_tif: Output .tif file path
        compress: Whether to enable compression
    """
    try:
        print(f"\nProcessing file: {os.path.basename(hdf_file)}")

        # Open HDF file
        ds = gdal.Open(hdf_file)
        if not ds:
            print(f"  Error: Unable to open file")
            return False

        # Get all subdatasets
        subdatasets = ds.GetSubDatasets()
        ds = None

        # Find all reflectance bands (B01-B07)
        band_datasets = []
        for band_num in range(1, 8):  # B01 to B07
            band_str = f'sur_refl_b0{band_num}'
            found = False

            for name, desc in subdatasets:
                if band_str in name:
                    band_datasets.append(name)
                    found = True
                    print(f"  Found band B0{band_num}: {os.path.basename(name)}")
                    break

            if not found:
                print(f"  Warning: Band B0{band_num} not found")
                return False

        # Open the first band to get projection and geotransform information
        first_band = gdal.Open(band_datasets[0])
        projection = first_band.GetProjection()
        geotransform = first_band.GetGeoTransform()
        first_band = None

        # If no projection information, add Sinusoidal projection
        if not projection:
            sin_srs = osr.SpatialReference()
            proj4_str = '+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +a=6371007.181 +b=6371007.181 +units=m +no_defs'
            sin_srs.ImportFromProj4(proj4_str)
            projection = sin_srs.ExportToWkt()
            print(f"  Adding Sinusoidal projection information")

        # Prepare to create output file
        cols = 2400  # Standard size for MOD09A1
        rows = 2400
        bands = 7

        # Set creation options
        creation_options = []
        if compress:
            creation_options = ['COMPRESS=LZW', 'TILED=YES', 'PREDICTOR=2']
        else:
            creation_options = ['TILED=YES']

        # Create output GeoTIFF file
        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(output_tif, cols, rows, bands, gdal.GDT_UInt16, creation_options)

        # Set projection and geotransform
        out_ds.SetProjection(projection)
        out_ds.SetGeoTransform(geotransform)

        # Read each band and write to output file
        for i, band_path in enumerate(band_datasets, 1):
            print(f"  Reading band B0{i}...")

            # Open band dataset
            band_ds = gdal.Open(band_path)
            if not band_ds:
                print(f"  Error: Unable to open band B0{i}")
                out_ds = None
                return False

            # Read data
            band_data = band_ds.ReadAsArray()
            band_ds = None

            # Write to output file
            out_band = out_ds.GetRasterBand(i)
            out_band.WriteArray(band_data)

            # Set band metadata
            out_band.SetDescription(f'Band0{i} Reflectance')

            # Set invalid value (if any)
            out_band.SetNoDataValue(-28672)  # MODIS standard fill value

            out_band = None

            print(f"  Band B0{i} write completed")

        # Close output file
        out_ds = None

        print(f"✓ Successfully generated: {os.path.basename(output_tif)} (size: {cols}x{rows}, {bands} bands)")

        # Get file size
        file_size = os.path.getsize(output_tif) / (1024 * 1024)  # MB
        print(f"  File size: {file_size:.2f} MB")

        return True

    except Exception as e:
        print(f"  Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def batch_extract_modis(input_folder, output_folder, compress=True):
    """
    Batch process all HDF files
    """
    # Check input folder
    if not os.path.exists(input_folder):
        print(f"Error: Input folder does not exist: {input_folder}")
        return False

    # Create output folder
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output folder: {output_folder}")

    # Find all .hdf files
    hdf_files = glob.glob(os.path.join(input_folder, "*.hdf"))
    if not hdf_files:
        hdf_files = glob.glob(os.path.join(input_folder, "*.HDF"))

    if not hdf_files:
        print(f"Error: No .hdf or .HDF files found in folder {input_folder}")
        return False

    print(f"\nFound {len(hdf_files)} HDF files")
    print(f"Output folder: {output_folder}")
    print(f"Compression: {'Enabled' if compress else 'Disabled'}")
    print("=" * 60)

    # Statistics of processing results
    success_count = 0
    fail_count = 0

    # Process files one by one
    for i, hdf_file in enumerate(hdf_files, 1):
        # Generate output filename (replace .hdf with .tif)
        base_name = os.path.basename(hdf_file)
        tif_name = base_name.replace('.hdf', '.tif').replace('.HDF', '.tif')
        output_tif = os.path.join(output_folder, tif_name)

        print(f"\n[{i}/{len(hdf_files)}] Processing: {base_name}")

        # Extract and save
        if extract_modis_bands(hdf_file, output_tif, compress):
            success_count += 1
        else:
            fail_count += 1

    # Output summary
    print("\n" + "=" * 60)
    print("Processing completed!")
    print(f"Success: {success_count} files")
    print(f"Failed: {fail_count} files")
    print(f"Output location: {output_folder}")

    return success_count > 0


def test_single_file():
    """
    Test single file processing (for debugging)
    """
    # Find a test file
    hdf_files = glob.glob(os.path.join(INPUT_FOLDER, "*.hdf"))
    if not hdf_files:
        hdf_files = glob.glob(os.path.join(INPUT_FOLDER, "*.HDF"))

    if not hdf_files:
        print("No HDF files found for testing")
        return False

    test_file = hdf_files[0]
    test_output = os.path.join(OUTPUT_FOLDER, "test_output.tif")

    print("=" * 60)
    print("Test mode: Processing single file")
    print("=" * 60)

    return extract_modis_bands(test_file, test_output, ENABLE_COMPRESS)


if __name__ == "__main__":
    print("=" * 60)
    print("MODIS MOD09A1 Band Extraction Tool")
    print("=" * 60)
    print(f"Input folder: {INPUT_FOLDER}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    print("=" * 60)

    # Ask whether to test first
    print("\nOptions:")
    print("1. Batch process all files")
    print("2. Test single file first")
    choice = input("Please select (1 or 2): ").strip()

    if choice == '2':
        print("\nStarting test...")
        if test_single_file():
            print("\n✓ Test successful! You can run batch processing now.")
        else:
            print("\n✗ Test failed, please check error messages.")
    else:
        print("\nStarting batch processing...")
        batch_extract_modis(INPUT_FOLDER, OUTPUT_FOLDER, ENABLE_COMPRESS)


#
# ==============================================================
# #
# 2. Then use this step to reproject to WGS84
#
#
import os
import subprocess
from pathlib import Path


def batch_convert_recursive(input_folder, output_folder=None, recursive=True):
    """
    Batch convert TIFF to WGS84, supporting recursive subdirectory processing

    Parameters:
        input_folder: Input folder path
        output_folder: Output folder path
        recursive: Whether to process subdirectories recursively
    """
    input_path = Path(input_folder)

    if output_folder is None:
        base_output = input_path / "wgs84_output"
    else:
        base_output = Path(output_folder)

    # Collect all tif files
    if recursive:
        tif_files = list(input_path.rglob("*.tif")) + list(input_path.rglob("*.tiff"))
    else:
        tif_files = list(input_path.glob("*.tif")) + list(input_path.glob("*.tiff"))

    if not tif_files:
        print(f"No TIFF files found in {input_folder}")
        return

    print(f"Found {len(tif_files)} TIFF files")

    success_count = 0
    fail_count = 0

    for i, tif_file in enumerate(tif_files, 1):
        # Maintain relative directory structure
        rel_path = tif_file.relative_to(input_path)
        output_file = base_output / rel_path.parent / f"{tif_file.stem}_wgs84.tif"

        # Create output directory
        output_file.parent.mkdir(parents=True, exist_ok=True)

        print(f"\n[{i}/{len(tif_files)}] Processing: {rel_path}")

        # Build gdalwarp command (includes more parameter options)
        cmd = [
            "gdalwarp",
            "-t_srs", "EPSG:4326",
            "-r", "bilinear",  # Resampling method: near, bilinear, cubic, etc.
            # "-tr", "0.0001", "0.0001",  # Optional: set output resolution (degrees)
            "-co", "COMPRESS=LZW",
            "-co", "TILED=YES",
            "-co", "BIGTIFF=IF_SAFER",  # Handle large files
            "-overwrite",
            str(tif_file),
            str(output_file)
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"✓ Conversion successful: {output_file.name}")
            success_count += 1
        except subprocess.CalledProcessError as e:
            print(f"✗ Conversion failed: {tif_file.name}")
            print(f"Error message: {e.stderr}")
            fail_count += 1

    print(f"\n{'=' * 50}")
    print(f"Processing completed!")
    print(f"Success: {success_count} files")
    print(f"Failed: {fail_count} files")
    print(f"Output directory: {base_output}")


# Usage example
if __name__ == "__main__":
    input_dir = r"tif dir"

    # You can choose different methods
    # Method 1: Basic version
    # batch_convert_to_wgs84(input_dir)

    # Method 2: Recursive version
    batch_convert_recursive(input_dir, recursive=True)


 # ==============================================================


# 3. Use this step to merge
import os
import subprocess
from pathlib import Path
import glob


def mosaic_tifs_with_gdal(input_folder, output_tif, input_pattern="*_wgs84.tif"):
    """
    Use GDAL command line to mosaic multiple TIFF files, overlapping areas with values overwrite 0 values

    Parameters:
        input_folder: Folder path containing TIFF files to be mosaicked
        output_tif: Output file path
        input_pattern: Input file matching pattern, default "_wgs84.tif"
    """
    input_path = Path(input_folder)

    # Get all tif files to be mosaicked
    tif_files = list(input_path.glob(input_pattern))

    if not tif_files:
        print(f"No files matching {input_pattern} found in {input_folder}")
        return False

    print(f"Found {len(tif_files)} TIFF files to mosaic")
    for f in tif_files:
        print(f"  - {f.name}")

    # Create temporary VRT file (virtual raster)
    vrt_file = input_path / "temp_mosaic.vrt"

    # Step 1: Build VRT
    cmd_buildvrt = [
                       "gdalbuildvrt",
                       "-overwrite",
                       "-resolution", "highest",  # Use highest resolution
                       "-srcnodata", "0",  # Set 0 in source data as NoData
                       "-vrtnodata", "0",  # Set NoData value in VRT
                       str(vrt_file)
                   ] + [str(f) for f in tif_files]

    try:
        print("\nStep 1: Creating virtual raster file...")
        result = subprocess.run(cmd_buildvrt, capture_output=True, text=True, check=True)
        print("✓ VRT file created successfully")
    except subprocess.CalledProcessError as e:
        print(f"✗ VRT creation failed: {e.stderr}")
        return False

    # Step 2: Use gdal_translate to convert VRT to TIFF (handle NoData)
    # Note: gdalwarp's -nodata parameter ensures 0 values are handled correctly
    cmd_warp = [
        "gdalwarp",
        "-overwrite",
        "-srcnodata", "0",  # 0 in source data is NoData
        "-dstnodata", "0",  # 0 in destination data is NoData
        "-co", "COMPRESS=LZW",  # Compression
        "-co", "TILED=YES",  # Tiled
        "-co", "BIGTIFF=IF_SAFER",  # Large file support
        "-multi",  # Multi-threaded
        "-wo", "NUM_THREADS=ALL_CPUS",  # Use all CPU cores
        str(vrt_file),
        str(output_tif)
    ]

    try:
        print("\nStep 2: Mosaicking to generate final TIFF file...")
        result = subprocess.run(cmd_warp, capture_output=True, text=True, check=True)
        print(f"✓ Mosaicking successful: {output_tif}")

        # Clean up temporary files
        if vrt_file.exists():
            vrt_file.unlink()
            print("Temporary files cleaned up")

        return True

    except subprocess.CalledProcessError as e:
        print(f"✗ Mosaicking failed: {e.stderr}")
        if vrt_file.exists():
            vrt_file.unlink()
        return False


def mosaic_tifs_priority(input_folder, output_tif, input_pattern="*_wgs84.tif"):
    """
    Use gdalwarp advanced options to ensure valid values overwrite NoData values
    """
    input_path = Path(input_folder)
    tif_files = list(input_path.glob(input_pattern))

    if not tif_files:
        print(f"No files matching {input_pattern} found in {input_folder}")
        return False

    print(f"Found {len(tif_files)} TIFF files to mosaic")

    # Directly use gdalwarp for mosaicking, set NoData handling
    cmd = [
              "gdalwarp",
              "-overwrite",
              "-srcnodata", "0",  # Treat 0 as NoData
              "-dstnodata", "0",  # Treat 0 as NoData in output as well
              "-r", "near",  # Resampling method
              "-co", "COMPRESS=LZW",
              "-co", "TILED=YES",
              "-co", "BIGTIFF=IF_SAFER",
              "-multi",
              "-wo", "NUM_THREADS=ALL_CPUS",
              "-wo", "INIT_DEST=0",  # Initialize destination to 0
              "-wo", "OPTIMIZE_SIZE=TRUE",  # Optimize size
          ] + [str(f) for f in tif_files] + [str(output_tif)]

    try:
        print("Mosaicking imagery (values overwrite 0 values)...")
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"✓ Mosaicking successful: {output_tif}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Mosaicking failed: {e.stderr}")
        return False


# Usage example
if __name__ == "__main__":
    # Set parameters
    input_folder = r"tif wgs84_output dir"  # Folder containing converted tif files
    output_tif = r"output mosaic tif dir"  # Path to save mosaicking result

    # Method 1: Use VRT approach
    mosaic_tifs_with_gdal(input_folder, output_tif, "*_wgs84.tif")

    # Or Method 2: Direct mosaicking
    # mosaic_tifs_priority(input_folder, output_tif)