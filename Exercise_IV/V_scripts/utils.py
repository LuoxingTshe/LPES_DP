"""Helpers shared by all stages: the 2 m grid, raster / vector I/O, map decorations."""
import shutil
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


# ---------------------------------------------------------------- grid
def grid(cfg):
    """Grid of the study window: transform, shape and cell-centre coordinates."""
    xmin, ymin, xmax, ymax = cfg["grid"]["window"]
    res = cfg["grid"]["res"]
    ncol = int(round((xmax - xmin) / res))
    nrow = int(round((ymax - ymin) / res))
    transform = from_origin(xmin, ymax, res, res)
    xs = xmin + res * (np.arange(ncol) + 0.5)      # x of each column centre
    ys = ymax - res * (np.arange(nrow) + 0.5)      # y of each row centre
    return {"transform": transform, "shape": (nrow, ncol), "res": res, "xs": xs, "ys": ys,
            "extent": (xmin, xmax, ymin, ymax), "crs": cfg["grid"]["crs"]}


def profile(g):
    """GeoTIFF profile for the study grid (dtype / nodata are set when saving)."""
    return {"driver": "GTiff", "height": g["shape"][0], "width": g["shape"][1], "count": 1,
            "crs": g["crs"], "transform": g["transform"], "compress": "lzw"}


# ---------------------------------------------------------------- raster I/O
def read_tif(path):
    """Band 1 of a GeoTIFF -> (array, profile)."""
    with rasterio.open(path) as src:
        return src.read(1), src.profile


def save_tif(array, path, prof, nodata=None):
    """Write a 2-D array as a single-band GeoTIFF (via a temp file, so overwriting works on mounted folders)."""
    out = prof.copy()
    out.update(dtype=array.dtype, nodata=nodata, count=1)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / Path(path).name
        with rasterio.open(tmp_path, "w", **out) as dst:
            dst.write(array, 1)
        shutil.copyfile(tmp_path, path)


def save_vector(gdf, path):
    """Write a GeoPackage via a temp folder (SQLite cannot lock files on some synced/mounted folders)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / Path(path).name
        gdf.to_file(tmp_path, driver="GPKG")
        shutil.copyfile(tmp_path, path)


# ---------------------------------------------------------------- maps
# one colour per model class (used by all maps and legends)
CLASS_STYLE = {
    9: ("Forest (1)", "#1f5e2e"),
    1: ("Parks (1)", "#3f9b3f"),
    4: ("Gardens (1)", "#a6d38a"),
    2: ("Grassland / sports lawns (5)", "#e3efb9"),
    3: ("Hedges / wooded (15)", "#6fbf73"),
    5: ("Minor roads, pavements (60)", "#d6d6d6"),
    7: ("Buildings / sealed (100)", "#9a9a9a"),
    6: ("Major roads, railways (1000)", "#d9534f"),
    8: ("Water (1000)", "#7fb3d9"),
}


def decorate(ax, g, title=None, scalebar_loc="lower right"):
    """Scale bar, north arrow, LV95 ticks and window extent on a map axis."""
    from matplotlib_scalebar.scalebar import ScaleBar
    xmin, xmax, ymin, ymax = g["extent"]
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("E (LV95, m)", fontsize=8)
    ax.set_ylabel("N (LV95, m)", fontsize=8)
    ax.add_artist(ScaleBar(1, units="m", location=scalebar_loc, box_alpha=0.8))
    ax.annotate("N", xy=(0.965, 0.95), xytext=(0.965, 0.87), xycoords="axes fraction",
                ha="center", va="center", fontsize=11, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5))
    if title:
        ax.set_title(title, fontsize=10)


def class_rgb(classes):
    """Model-class raster -> RGB image with CLASS_STYLE colours (white where no class)."""
    from matplotlib.colors import to_rgb
    rgb = np.ones(classes.shape + (3,))
    for k, (_, colour) in CLASS_STYLE.items():
        rgb[classes == k] = to_rgb(colour)
    return rgb


def class_legend(ax, loc="upper left", extra=None):
    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=l) for l, c in CLASS_STYLE.values()]
    if extra:
        handles += extra
    ax.legend(handles=handles, loc=loc, fontsize=7, framealpha=0.9, title="Land cover (resistance)", title_fontsize=7)
