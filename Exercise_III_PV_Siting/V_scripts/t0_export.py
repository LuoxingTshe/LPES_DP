"""Stage 0 – export the rasters of the file geodatabase to GeoTIFF (one-off format conversion).

Why: pip wheels of rasterio ship a reduced GDAL without the OpenFileGDB raster driver, so the
analysis stages read GeoTIFFs instead. This stage calls the gdal_translate command of a full GDAL
installation (e.g. `brew install gdal`, GDAL >= 3.7). It only converts the format: grid, CRS and
NoData stay unchanged. Existing GeoTIFFs are skipped, so the stage is safe to rerun.
"""
import shutil
import subprocess

RASTERS = ["snap_raster", "canton_mask", "dem", "biodiversity_index_sdm",
           "wildnis_map", "openspaces_map", "acceptance_map", "are_pruefenswerte_gebiete"]


def run(cfg):
    gdb = cfg["paths"]["raw"] / cfg["files"]["gdb"]
    out_dir = cfg["paths"]["processed"]

    gdal_translate = shutil.which("gdal_translate")
    if gdal_translate is None:
        raise RuntimeError("gdal_translate not found – install a full GDAL first (macOS: brew install gdal)")

    for name in RASTERS:
        out = out_dir / ("T0_" + name + ".tif")
        if out.exists():
            print("  skip (exists):", out.name)
            continue
        cmd = [gdal_translate, "-q", "-of", "GTiff", "-co", "COMPRESS=LZW",
               "OpenFileGDB:" + str(gdb) + ":" + name, str(out)]
        subprocess.run(cmd, check=True)
        print("  wrote:", out.name)
