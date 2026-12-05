"""Stage 1 – bring all inputs onto one analysis window of the 50 m snap grid.

The window is the bounding box of the canton plus window_margin cells (= extent of the dem). It is a
cut-out of snap_raster, so every cell keeps the snap-grid origin and size.

Outputs (IV_data_processed, all on the window, float32 NoData = -9999 unless noted):
    T1_canton.tif                 1 = canton, 0 = outside (uint8)
    T1_dem.tif                    elevation (m)
    T1_slope_deg.tif              slope (deg)
    T1_aspect_deg.tif             aspect, azimuth clockwise from north (deg), -1 = flat
    T1_pv_winter_kwhkwp.tif       specific PV production Oct-Mar at 75° tilt (kWh/kWp), BFE
    T1_gcr.tif                    ground cover ratio, ARE Table 2 interpolated
    T1_yield_winter_gwh_ha.tif    winter production per ha (GWh/ha), ARE ch. 2.1.4
    T1_dist_access_main_m.tif     distance to roads >= 3 m with hard surface (m)
    T1_dist_access_alt_m.tif      distance to roads >= 2 m, any surface (m)
    T1_access_remote.tif          1 = beyond both access distances (ARE Table 3: unsuitable), uint8
    T1_dist_substation_m.tif      distance to the nearest grid connection point (m)
    T1_<layer>.tif                the Stage 0 rasters cut to the window (biodiversity, wildnis, ...)
Outputs (VI_outputs):
    tables/T1_inputs_check.csv    value range and coverage of every T1 raster inside the canton
"""
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.windows import Window
from scipy.interpolate import RegularGridInterpolator

from V_scripts import utils

NODATA = -9999.0
RES = 50

# Stage 0 rasters that are only cut to the window (no other change)
CUT_RASTERS = ["dem", "biodiversity_index_sdm", "wildnis_map", "openspaces_map",
               "acceptance_map", "are_pruefenswerte_gebiete"]

# ARE Table 2: ground cover ratio for 75° module tilt and 15° shading angle.
# Rows: terrain slope 0-40°. Columns: deviation of the terrain aspect from south, 0° (south) to 180° (north);
# east and west are symmetric. The table in the report runs from -180 (north) to 0 (south); here it is reversed.
GCR_SLOPES = [0, 10, 20, 30, 40]
GCR_DEVIATIONS = list(range(0, 181, 10))
GCR_TABLE = np.array([
    [0.259] * 19,
    [0.423, 0.42, 0.413, 0.402, 0.386, 0.366, 0.343, 0.316, 0.288, 0.259,
     0.229, 0.2, 0.173, 0.148, 0.127, 0.11, 0.097, 0.09, 0.087],
    [0.574, 0.57, 0.557, 0.537, 0.509, 0.472, 0.428, 0.376, 0.319, 0.259,
     0.197, 0.138, 0.082, 0.032, 0, 0, 0, 0, 0],
    [0.707, 0.702, 0.688, 0.663, 0.627, 0.579, 0.517, 0.441, 0.354, 0.259,
     0.161, 0.067, 0, 0, 0, 0, 0, 0, 0],
    [0.75, 0.75, 0.75, 0.75, 0.74, 0.686, 0.612, 0.515, 0.395, 0.259,
     0.117, 0, 0, 0, 0, 0, 0, 0, 0],
])


def analysis_window(cfg):
    """Window = bounding box of canton_mask plus window_margin cells, on the full snap grid."""
    with rasterio.open(cfg["paths"]["processed"] / "T0_canton_mask.tif") as src:
        canton = src.read(1, masked=True)
    rows = np.where(np.any(~canton.mask, axis=1))[0]
    cols = np.where(np.any(~canton.mask, axis=0))[0]
    m = cfg["window_margin"]
    window = Window(cols.min() - m, rows.min() - m,
                    cols.max() - cols.min() + 1 + 2 * m, rows.max() - rows.min() + 1 + 2 * m)
    return window


def cut(name, window, cfg):
    """Read a Stage 0 GeoTIFF inside the window -> (float32 array with NaN for NoData, window profile)."""
    with rasterio.open(cfg["paths"]["processed"] / ("T0_" + name + ".tif")) as src:
        data = src.read(1, window=window, masked=True)
        profile = src.profile
        profile.update(height=window.height, width=window.width,
                       transform=src.window_transform(window))
    for key in ["blockxsize", "blockysize", "tiled", "interleave"]:
        profile.pop(key, None)
    return data.astype("float32").filled(np.nan), profile


def save_float(array, name, profile, cfg):
    out = np.where(np.isnan(array), NODATA, array).astype("float32")
    utils.save_tif(out, cfg["paths"]["processed"] / name, profile, nodata=NODATA)


def slope_aspect(dem):
    """
    Slope (deg) and aspect (azimuth of the downslope direction, clockwise from north) from the dem,
    with centred differences as in Appendix C of the data dictionary. Row index grows southwards,
    so the northward gradient is the negative row gradient.
    """
    d_row, d_col = np.gradient(dem, RES)
    dz_east = d_col
    dz_north = -d_row
    slope = np.degrees(np.arctan(np.hypot(dz_east, dz_north)))
    aspect = np.degrees(np.arctan2(-dz_east, -dz_north)) % 360.0
    aspect[slope == 0] = -1.0
    return slope.astype("float32"), aspect.astype("float32")


def ground_cover_ratio(slope, aspect):
    """GCR by bilinear interpolation in ARE Table 2. Slopes above 40° use the 40° row (they are excluded anyway)."""
    deviation = np.abs(aspect - 180.0)       # azimuth 180 (south) -> 0, 90 / 270 (east / west) -> 90, 0 (north) -> 180
    deviation[aspect < 0] = 0.0              # flat: aspect does not matter
    interpolator = RegularGridInterpolator((GCR_SLOPES, GCR_DEVIATIONS), GCR_TABLE)
    points = np.column_stack([np.clip(slope, 0, 40).ravel(), deviation.ravel()])
    valid = ~np.isnan(points).any(axis=1)
    gcr = np.full(slope.size, np.nan, dtype="float32")
    gcr[valid] = interpolator(points[valid])
    return gcr.reshape(slope.shape)


def pv_winter(profile, cfg):
    """
    BFE specific PV production Oct-Mar at 75° tilt. The GeoPackage has one 50 m polygon per cell and the
    cell centre in the fields x / y, so the geometry is not read: x / y give row and column directly.
    """
    path = cfg["paths"]["raw"] / cfg["files"]["irradiation_75"]
    t = profile["transform"]
    xmin, ymax = t.c, t.f
    xmax = xmin + profile["width"] * RES
    ymin = ymax - profile["height"] * RES
    print("  reading", path.name, "(window only)")
    df = pyogrio.read_dataframe(path, columns=["x", "y", "PVProduktion_Wintersumme_kWhkWp"],
                                bbox=(xmin, ymin, xmax, ymax), read_geometry=False)
    cols = np.floor((df["x"].to_numpy() - xmin) / RES).astype(int)
    rows = np.floor((ymax - df["y"].to_numpy()) / RES).astype(int)
    inside = (rows >= 0) & (rows < profile["height"]) & (cols >= 0) & (cols < profile["width"])
    grid = np.full((profile["height"], profile["width"]), np.nan, dtype="float32")
    grid[rows[inside], cols[inside]] = df["PVProduktion_Wintersumme_kWhkWp"].to_numpy()[inside]
    print("  cells with production values:", int(inside.sum()))
    return grid


def read_layer(layer, cfg, where=None):
    """Read one layer of the geodatabase (2-D geometries)."""
    gdb = cfg["paths"]["raw"] / cfg["files"]["gdb"]
    return pyogrio.read_dataframe(gdb, layer=layer, where=where, force_2d=True)


def access(profile, cfg):
    """Distances to main and alternative access roads (ARE ch. 2.4); tunnels give no access."""
    a = cfg["access"]
    tunnel = cfg["road_tunnel"]
    main_codes = ", ".join(str(c) for c in a["main_codes"])
    alt_codes = ", ".join(str(c) for c in a["alt_codes"])
    main = read_layer("tlm_strasse", cfg,
                      "OBJEKTART IN (" + main_codes + ") AND BELAGSART = 100 AND KUNSTBAUTE <> " + str(tunnel))
    alt = read_layer("tlm_strasse", cfg, "OBJEKTART IN (" + alt_codes + ") AND KUNSTBAUTE <> " + str(tunnel))
    print("  access roads: main", len(main), "/ alternative", len(alt))
    dist_main = utils.distance_to(utils.burn(main.geometry, profile, all_touched=True), RES)
    dist_alt = utils.distance_to(utils.burn(alt.geometry, profile, all_touched=True), RES)
    remote = (dist_main > a["main_max_m"]) & (dist_alt > a["alt_max_m"])
    return dist_main.astype("float32"), dist_alt.astype("float32"), remote


def check_table(rasters, canton):
    """Range and coverage inside the canton for every float raster (sanity check)."""
    rows = []
    n = int(canton.sum())
    for name, array in rasters.items():
        values = array[canton]
        valid = values[~np.isnan(values)]
        row = {"raster": name, "coverage_pct": round(100.0 * valid.size / n, 2)}
        if valid.size > 0:
            row.update(min=float(valid.min()), p50=float(np.median(valid)), max=float(valid.max()))
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def run(cfg):
    processed = cfg["paths"]["processed"]
    window = analysis_window(cfg)
    canton_raw, profile = cut("canton_mask", window, cfg)
    canton = canton_raw == 1
    print("  window:", window.width, "x", window.height, "cells; canton cells:", int(canton.sum()))
    utils.save_tif(canton.astype("uint8"), processed / "T1_canton.tif", profile)

    cut_arrays = {}
    for name in CUT_RASTERS:
        array, _ = cut(name, window, cfg)
        cut_arrays[name] = array
        save_float(array, "T1_" + name + ".tif", profile, cfg)

    slope, aspect = slope_aspect(cut_arrays["dem"])
    save_float(slope, "T1_slope_deg.tif", profile, cfg)
    save_float(aspect, "T1_aspect_deg.tif", profile, cfg)

    pv = pv_winter(profile, cfg)
    save_float(pv, "T1_pv_winter_kwhkwp.tif", profile, cfg)

    gcr = ground_cover_ratio(slope, aspect)
    yield_ha = pv * cfg["yield"]["efficiency"] * gcr / np.cos(np.radians(slope)) / 100.0
    save_float(gcr, "T1_gcr.tif", profile, cfg)
    save_float(yield_ha, "T1_yield_winter_gwh_ha.tif", profile, cfg)

    dist_main, dist_alt, remote = access(profile, cfg)
    save_float(dist_main, "T1_dist_access_main_m.tif", profile, cfg)
    save_float(dist_alt, "T1_dist_access_alt_m.tif", profile, cfg)
    utils.save_tif(remote.astype("uint8"), processed / "T1_access_remote.tif", profile)

    stations = read_layer("grid_infrastructure", cfg)
    dist_sub = utils.distance_to(utils.burn(stations.geometry, profile, all_touched=True), RES)
    save_float(dist_sub.astype("float32"), "T1_dist_substation_m.tif", profile, cfg)

    checks = {"slope_deg": slope, "pv_winter_kwhkwp": pv, "gcr": gcr,
              "yield_winter_gwh_ha": yield_ha, "dist_access_main_m": dist_main,
              "dist_access_alt_m": dist_alt, "dist_substation_m": dist_sub}
    for name in CUT_RASTERS:
        checks[name] = cut_arrays[name]
    table = check_table(checks, canton)
    table.to_csv(cfg["paths"]["tables"] / "T1_inputs_check.csv", index=False)
    print(table.to_string(index=False))
    print("  remote (no access) share of canton: %.1f %%" % (100.0 * remote[canton].mean()))
