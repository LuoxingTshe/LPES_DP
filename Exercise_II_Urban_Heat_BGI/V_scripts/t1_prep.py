"""Stage 1 – prepare the InVEST inputs for the current situation in Basel-Stadt.

Outputs (IV_data_processed):
    T1_lulc_current_2m_BS.tif   merged land cover, 11 classes, uint8
    T1_aoi_municipalities_BS.gpkg   AOI / reporting units (Basel, Riehen, Bettingen)
    T1_et0_BS.tif               ET0 clipped to the AOI (original 765 m cells)
    T1_stations_BS.gpkg         temperature stations in LV95, inside the AOI
    T1_biophysical_table.csv    biophysical table for InVEST (values from cfg.yaml)
Outputs (VI_outputs):
    tables/T1_lulc_classes.csv  vector vs. raster area per class (rasterisation check)
    tables/T1_stations_BS.csv   station coordinates and observed temperature
    maps/T1_lulc_current_BS.png quick-look map
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds
import shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from V_scripts import utils

CRS = "EPSG:2056"  # CH1903+ / LV95
CANTON_BS = 12

# quick-look colours, in lucode order 1..11
COLOURS = ["#5a5a5a", "#9e9e9e", "#c8c8c8", "#8c6d5a", "#2e7d32", "#1b5e20",
           "#66a066", "#9ccc65", "#d4e157", "#f0e68c", "#4fa3e0"]


def class_lookup(cfg):
    """Map every original 'landcover' string to its merged lucode."""
    lookup = {}
    for lucode, (name, originals) in cfg["classes"].items():
        for original in originals:
            if original in lookup:
                raise ValueError(original + " is assigned to two classes")
            lookup[original] = int(lucode)
    return lookup


def load_landcover(cfg):
    path = cfg["paths"]["raw"] / cfg["files"]["landcover"]
    print("  reading land cover:", path.name)
    # a few source rings are not closed; on_invalid="fix" closes them instead of failing
    lc = gpd.read_file(path, columns=["landcover"], on_invalid="fix")
    invalid = ~lc.is_valid
    if invalid.any():
        print("  repairing invalid polygons:", int(invalid.sum()))
        lc.loc[invalid, "geometry"] = shapely.make_valid(lc.loc[invalid].geometry.values)
    lookup = class_lookup(cfg)
    missing = sorted(set(lc["landcover"]) - set(lookup))
    if missing:
        raise ValueError("classes without a lucode in cfg.yaml: " + ", ".join(missing))
    lc["lucode"] = lc["landcover"].map(lookup).astype("uint8")
    print("  polygons:", len(lc))
    return lc


def load_aoi(cfg):
    """Municipalities of Basel-Stadt as 2-D polygons (InVEST reports statistics per feature)."""
    path = cfg["paths"]["raw"] / cfg["files"]["municipalities"]
    gdf = gpd.read_file(path, columns=["NAME", "BFS_NUMMER", "KANTONSNUM", "EINWOHNERZ"])
    gdf = gdf[(gdf["KANTONSNUM"] == CANTON_BS) & gdf["NAME"].isin(cfg["municipalities"])]
    gdf = gdf.dissolve(by="NAME", as_index=False)          # one feature per municipality
    gdf["geometry"] = shapely.force_2d(gdf.geometry.values)  # drop Z
    gdf = gdf.to_crs(CRS)
    gdf = gdf[["NAME", "BFS_NUMMER", "EINWOHNERZ", "geometry"]]
    print("  AOI units:", list(gdf["NAME"]))
    return gdf


def build_grid_meta(lc, res):
    """Grid on whole multiples of res that covers all land-cover polygons."""
    xmin, ymin, xmax, ymax = lc.total_bounds
    xmin = np.floor(xmin / res) * res
    ymin = np.floor(ymin / res) * res
    xmax = np.ceil(xmax / res) * res
    ymax = np.ceil(ymax / res) * res
    meta = {
        "xmin": xmin,
        "ymax": ymax,
        "res": res,
        "ncol": int(round((xmax - xmin) / res)),
        "nrow": int(round((ymax - ymin) / res)),
        "crs": CRS,
    }
    print("  grid:", meta["ncol"], "x", meta["nrow"], "cells at", res, "m")
    return meta


def rasterize_landcover(lc, meta, nodata):
    """Cell takes the class of the polygon that contains its centre (rasterio default)."""
    shapes = zip(lc.geometry, lc["lucode"])
    lulc = rasterize(
        shapes,
        out_shape=(meta["nrow"], meta["ncol"]),
        transform=utils.grid_transform(meta),
        fill=nodata,
        dtype="uint8",
    )
    return lulc


def class_table(cfg, lc, lulc):
    """Compare polygon area and raster area per class; small trees are the class most at risk."""
    cell_area = cfg["res"] ** 2
    rows = []
    for lucode, (name, originals) in cfg["classes"].items():
        vector_m2 = lc.loc[lc["lucode"] == int(lucode)].area.sum()
        raster_m2 = np.count_nonzero(lulc == int(lucode)) * cell_area
        rows.append({
            "lucode": int(lucode),
            "name": name,
            "n_polygons": int((lc["lucode"] == int(lucode)).sum()),
            "vector_ha": round(vector_m2 / 1e4, 2),
            "raster_ha": round(raster_m2 / 1e4, 2),
            "raster_vs_vector_pct": round(100 * raster_m2 / vector_m2, 1),
            "share_of_area_pct": None,
            "original_classes": "; ".join(originals),
        })
    table = pd.DataFrame(rows)
    table["share_of_area_pct"] = (100 * table["raster_ha"] / table["raster_ha"].sum()).round(2)
    return table


def tree_survival(lc, lulc, meta):
    """Share of individual tree polygons that keep at least one cell after rasterisation."""
    trees = lc[lc["lucode"] == 5]
    ids = np.arange(1, len(trees) + 1, dtype="int32")
    id_raster = rasterize(zip(trees.geometry, ids), out_shape=lulc.shape,
                          transform=utils.grid_transform(meta), fill=0, dtype="int32")
    kept = np.unique(id_raster[id_raster > 0]).size
    print("  tree polygons kept as >= 1 cell:", kept, "of", len(trees),
          "(" + str(round(100 * kept / len(trees), 1)) + " %)")


def prepare_stations(cfg, aoi):
    path = cfg["paths"]["raw"] / cfg["files"]["stations"]
    st = gpd.read_file(path).to_crs(CRS)
    st = st[["Station_ID", "Name", "mean_temp", "geometry"]]   # lon/lat attribute columns are corrupt; use the geometry
    inside = st.within(aoi.union_all())
    print("  stations:", len(st), "total,", int(inside.sum()), "inside the AOI")
    st = st[inside].copy()
    st["x"] = st.geometry.x.round(1)
    st["y"] = st.geometry.y.round(1)
    return st


def clip_et0(cfg, aoi):
    path = cfg["paths"]["raw"] / cfg["files"]["et0"]
    buf = cfg["et0_buffer_m"]
    xmin, ymin, xmax, ymax = aoi.total_bounds
    with rasterio.open(path) as src:
        window = from_bounds(xmin - buf, ymin - buf, xmax + buf, ymax + buf, src.transform)
        window = window.round_offsets().round_lengths()
        et0 = src.read(1, window=window)
        profile = src.profile.copy()
        profile.update(height=et0.shape[0], width=et0.shape[1],
                       transform=src.window_transform(window))
    valid = et0[et0 != profile["nodata"]] if profile["nodata"] is not None else et0
    print("  ET0 cells:", et0.shape, "range", round(float(valid.min()), 1), "-", round(float(valid.max()), 1))
    return et0, profile


def biophysical_table(cfg):
    """InVEST biophysical table: one row per lucode, columns lucode, shade, kc, albedo, green_area."""
    rows = []
    for lucode in sorted(cfg["classes"]):
        if lucode not in cfg["biophysical"]:
            raise ValueError("no biophysical values for lucode " + str(lucode))
        shade, kc, albedo, green_area = cfg["biophysical"][lucode]
        rows.append({"lucode": int(lucode), "shade": shade, "kc": kc,
                     "albedo": albedo, "green_area": int(green_area)})
    return pd.DataFrame(rows)


def quicklook(cfg, lulc, aoi, meta, path):
    data = np.ma.masked_equal(lulc, cfg["nodata"])
    names = [cfg["classes"][k][0] for k in sorted(cfg["classes"])]
    extent = [meta["xmin"], meta["xmin"] + meta["ncol"] * meta["res"],
              meta["ymax"] - meta["nrow"] * meta["res"], meta["ymax"]]
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(data, cmap=ListedColormap(COLOURS), vmin=0.5, vmax=11.5,
              extent=extent, interpolation="nearest")
    aoi.boundary.plot(ax=ax, color="black", linewidth=0.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLOURS]
    ax.legend(handles, [str(i + 1) + " " + n for i, n in enumerate(names)],
              loc="lower left", fontsize=8, frameon=True)
    ax.set_title("Current land cover, Basel-Stadt (" + str(meta["res"]) + " m)")
    ax.set_axis_off()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(cfg):
    out = cfg["paths"]["processed"]
    tables = cfg["paths"]["tables"]
    nodata = cfg["nodata"]

    lc = load_landcover(cfg)
    aoi = load_aoi(cfg)
    utils.save_vector(aoi, out / "T1_aoi_municipalities_BS.gpkg")

    meta = build_grid_meta(lc, cfg["res"])
    lulc = rasterize_landcover(lc, meta, nodata)
    utils.save_tif(lulc, out / "T1_lulc_current_2m_BS.tif", utils.new_profile(meta), nodata=nodata)

    table = class_table(cfg, lc, lulc)
    table.to_csv(tables / "T1_lulc_classes.csv", index=False)
    print(table[["lucode", "name", "vector_ha", "raster_ha", "raster_vs_vector_pct", "share_of_area_pct"]].to_string(index=False))
    tree_survival(lc, lulc, meta)

    st = prepare_stations(cfg, aoi)
    utils.save_vector(st, out / "T1_stations_BS.gpkg")
    st.drop(columns="geometry").to_csv(tables / "T1_stations_BS.csv", index=False)

    et0, et0_profile = clip_et0(cfg, aoi)
    utils.save_tif(et0, out / "T1_et0_BS.tif", et0_profile, nodata=et0_profile["nodata"])

    bio = biophysical_table(cfg)
    bio.to_csv(out / "T1_biophysical_table.csv", index=False)
    print(bio.to_string(index=False))

    quicklook(cfg, lulc, aoi, meta, cfg["paths"]["maps"] / "T1_lulc_current_BS.png")
    print("  done")
