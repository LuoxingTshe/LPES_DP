"""Raster I/O helpers shared by all stages (reference-raster pattern: the grid is read from the GeoTIFF profile)."""
import numpy as np
import rasterio
from rasterio.transform import from_origin


def grid_transform(meta):
    """Affine transform from grid parameters: x = xmin + col * res, y = ymax - row * res."""
    return from_origin(meta["xmin"], meta["ymax"], meta["res"], meta["res"])


def new_profile(meta):
    """Blank GeoTIFF profile for the first rasters written in Task 1 (dtype and nodata are set when saving)."""
    profile = {
        "driver": "GTiff",
        "height": meta["nrow"],
        "width": meta["ncol"],
        "count": 1,
        "crs": meta["crs"],
        "transform": grid_transform(meta),
        "compress": "lzw",
    }
    return profile


def read_tif(path):
    """Read band 1 of a GeoTIFF; return (array, profile)."""
    with rasterio.open(path) as src:
        array = src.read(1)
        profile = src.profile
    return array, profile


def save_tif(array, path, profile, nodata=None):
    """Write a 2-D array as a single-band GeoTIFF on the grid described by profile."""
    expected_shape = (profile["height"], profile["width"])
    if array.shape != expected_shape:
        raise ValueError("array shape " + str(array.shape) + " does not match grid " + str(expected_shape))

    out_profile = profile.copy()       # do not modify the caller's profile
    out_profile.update(dtype=array.dtype, nodata=nodata, count=1, driver="GTiff", compress="lzw")

    # write to a local temp file, then copy over the target (overwriting works without deleting the old file)
    import shutil
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / Path(path).name
        with rasterio.open(tmp_path, "w", **out_profile) as dst:
            dst.write(array, 1)
        shutil.copyfile(tmp_path, path)


def save_vector(gdf, path):
    """Write a GeoPackage via a local temp folder, then copy it (SQLite cannot lock files on some synced/mounted folders)."""
    import shutil
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / Path(path).name
        gdf.to_file(tmp_path, driver="GPKG")
        shutil.copyfile(tmp_path, path)


def burn(geometries, profile, all_touched=False):
    """
    Rasterise geometries onto the grid of profile -> boolean array (True = covered).
    all_touched=False: a cell is covered if its centre lies inside (polygons).
    all_touched=True: every cell the geometry touches (lines, points).
    """
    from rasterio.features import rasterize
    shape = (profile["height"], profile["width"])
    geometries = [g for g in geometries if g is not None and not g.is_empty]
    if len(geometries) == 0:
        return np.zeros(shape, dtype=bool)
    burned = rasterize(geometries, out_shape=shape, transform=profile["transform"],
                       fill=0, default_value=1, dtype="uint8", all_touched=all_touched)
    return burned == 1


def distance_to(mask, res):
    """Euclidean distance (m) from every cell to the nearest True cell of mask."""
    from scipy import ndimage
    return ndimage.distance_transform_edt(np.logical_not(mask)) * res
