"""Stage 5 – Task 2: bivariate map of cooling deficit (InVEST) and residents aged 65+ (STATPOP).

Spatial unit: STATPOP hectare cells (100 m, LV95) inside the AOI with residents.
Heat axis: mean of the InVEST output over the 2 m cells of each hectare (default 1 − HM, see cfg).
Classification: terciles of each variable over the residential hectares -> 3 x 3 classes.

Outputs:
    IV_data_processed/T2_hectares_BS.gpkg     hectare polygons with both variables and classes
    VI_outputs/tables/T2_class_breaks.csv     tercile break values
    VI_outputs/tables/T2_bivariate_classes.csv cells, residents 65+ and mean values per class
    VI_outputs/maps/T2_bivariate_BS.png       bivariate map with 3 x 3 legend
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from shapely.geometry import box
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from V_scripts import utils, plotting
from V_scripts.t1_calibration import workspace

HA = 100      # STATPOP cell size (m); E_KOORD/N_KOORD = south-west corner
BLOCK = 500   # rows per block when aggregating the 2 m InVEST raster
# 3 x 3 bivariate palette (Stevens), index = 3 * elderly_class + heat_class, classes 0 = low .. 2 = high
PALETTE = ["#e8e8e8", "#e4acac", "#c85a5a",
           "#b0d5df", "#ad9ea5", "#985356",
           "#64acbe", "#627f8c", "#574249"]


def load_statpop(cfg, aoi):
    """Hectares with residents whose centre lies inside the AOI; non-geocoded (NOLOC = 1) records dropped."""
    path = cfg["paths"]["raw"] / cfg["files"]["statpop"]
    cols = ["E_KOORD", "N_KOORD", "NOLOC", "BBTOT"] + cfg["task2"]["elderly_columns"]
    df = pd.read_csv(path, sep=";", usecols=cols)
    xmin, ymin, xmax, ymax = aoi.total_bounds
    df = df[df["E_KOORD"].between(xmin - HA, xmax) & df["N_KOORD"].between(ymin - HA, ymax)]
    n_noloc = int((df["NOLOC"] == 1).sum())
    df = df[df["NOLOC"] == 0].copy()
    # data protection: true values 1-2 are published as 3 -> replace each 3 by its expected true value
    groups = df[cfg["task2"]["elderly_columns"]]
    n_protected = int((groups == cfg["task2"]["protected_value"]).to_numpy().sum())
    groups = groups.mask(groups == cfg["task2"]["protected_value"], cfg["task2"]["protected_replacement"])
    df["elderly"] = groups.sum(axis=1)
    centres = gpd.points_from_xy(df["E_KOORD"] + HA / 2, df["N_KOORD"] + HA / 2, crs=aoi.crs)
    inside = gpd.GeoSeries(centres).within(aoi.union_all()).to_numpy()
    df = df[inside].reset_index(drop=True)
    print("  STATPOP hectares in AOI:", len(df), "(dropped", n_noloc, "NOLOC records) | residents:",
          int(df["BBTOT"].sum()), "| aged 65+ (corrected):", int(df["elderly"].sum()),
          "| protected age-sex groups in the bbox:", n_protected)
    return df[["E_KOORD", "N_KOORD", "BBTOT", "elderly"]]


def hectare_means(raster_path, nodata_min=None):
    """Mean of a 2 m raster per LV95 hectare; returns dict {(E_KOORD, N_KOORD): mean}."""
    sums = {}
    counts = {}
    with rasterio.open(raster_path) as src:
        t = src.transform
        res = t.a
        cols = np.arange(src.width)
        e_idx = np.floor((t.c + (cols + 0.5) * res) / HA).astype(np.int64)
        for row in range(0, src.height, BLOCK):
            h = min(BLOCK, src.height - row)
            v = src.read(1, window=Window(0, row, src.width, h)).astype(np.float64)
            rows = np.arange(row, row + h)
            n_idx = np.floor((t.f - (rows + 0.5) * res) / HA).astype(np.int64)
            valid = np.isfinite(v) & ~np.isclose(v, src.nodata) & (v > -1e30)
            if nodata_min is not None:
                valid &= v >= nodata_min
            ee = np.broadcast_to(e_idx, v.shape)[valid]
            nn = np.broadcast_to(n_idx[:, None], v.shape)[valid]
            key = ee * 100000 + nn
            uniq, inv = np.unique(key, return_inverse=True)
            s = np.bincount(inv, weights=v[valid])
            c = np.bincount(inv)
            for k, si, ci in zip(uniq, s, c):
                sums[k] = sums.get(k, 0.0) + si
                counts[k] = counts.get(k, 0) + ci
    return {(int(k // 100000) * HA, int(k % 100000) * HA): sums[k] / counts[k] for k in sums}


def tercile_classes(values, n):
    breaks = np.quantile(values, np.linspace(0, 1, n + 1)[1:-1])
    return np.searchsorted(breaks, values, side="right"), breaks


def draw_map(gdf, aoi, breaks_heat, breaks_old, heat_label, path):
    fig, ax = plt.subplots(figsize=(10, 8.5))
    gdf.plot(ax=ax, color=[PALETTE[c] for c in gdf["biv_class"]], edgecolor="none")
    aoi.boundary.plot(ax=ax, color="#2c2c2a", linewidth=0.7)
    plotting.add_map_furniture(ax, corner="lower right")
    ax.set_title("Cooling deficit and older residents, Basel-Stadt", loc="left", fontsize=12)
    plotting.add_note(ax, "Residential hectares (BFS STATPOP 2025); cooling deficit = 1 − heat mitigation index "
                      "(InVEST Urban Cooling, 2 m, mean per hectare). Tercile classes. LV95.")
    ax.set_axis_off()

    # 3 x 3 legend
    leg = ax.inset_axes([0.64, 0.20, 0.15, 0.15])   # empty area south-east of Basel
    for j in range(3):
        for i in range(3):
            leg.add_patch(plt.Rectangle((i, j), 1, 1, color=PALETTE[3 * j + i], ec="white", lw=1))
    leg.set_xlim(0, 3)
    leg.set_ylim(0, 3)
    leg.set_xticks([1, 2])
    leg.set_xticklabels([f"{b:.2f}" for b in breaks_heat], fontsize=7)
    leg.set_yticks([1, 2])
    leg.set_yticklabels([f"{b:.0f}" for b in breaks_old], fontsize=7)
    leg.set_xlabel(heat_label + " →", fontsize=8)
    leg.set_ylabel("residents 65+ per ha →", fontsize=8)
    leg.tick_params(length=0)
    for s in leg.spines.values():
        s.set_visible(False)
    leg.set_aspect("equal")
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def run(cfg):
    ws = workspace(cfg)
    suffix = "_r" + str(cfg["invest"]["air_blending_selected"])
    aoi = gpd.read_file(cfg["paths"]["processed"] / "T1_aoi_municipalities_BS.gpkg")
    df = load_statpop(cfg, aoi)

    heat_var = cfg["task2"]["heat_variable"]
    if heat_var == "hm":
        means = hectare_means(ws / ("hm" + suffix + ".tif"), nodata_min=0)
        df["heat"] = [1 - means.get((e, n), np.nan) for e, n in zip(df["E_KOORD"], df["N_KOORD"])]
        heat_label = "cooling deficit 1 − HM"
    else:
        means = hectare_means(ws / ("T_air" + suffix + ".tif"))
        df["heat"] = [means.get((e, n), np.nan) for e, n in zip(df["E_KOORD"], df["N_KOORD"])]
        heat_label = "air temperature (°C)"
    tair = hectare_means(ws / ("T_air" + suffix + ".tif"))
    df["tair"] = [tair.get((e, n), np.nan) for e, n in zip(df["E_KOORD"], df["N_KOORD"])]
    missing = int(df["heat"].isna().sum())
    df = df.dropna(subset=["heat"]).reset_index(drop=True)
    print("  hectares without InVEST values (dropped):", missing)

    n = cfg["task2"]["n_classes"]
    df["heat_class"], breaks_heat = tercile_classes(df["heat"].to_numpy(), n)
    df["old_class"], breaks_old = tercile_classes(df["elderly"].to_numpy(), n)
    df["biv_class"] = 3 * df["old_class"] + df["heat_class"]

    pd.DataFrame({"variable": [heat_label] * (n - 1) + ["residents 65+ per ha"] * (n - 1),
                  "break": list(breaks_heat) + list(breaks_old)}).round(3).to_csv(
        cfg["paths"]["tables"] / "T2_class_breaks.csv", index=False)
    print("  breaks", heat_label, np.round(breaks_heat, 3), "| 65+:", breaks_old)

    summary = df.groupby(["old_class", "heat_class"]).agg(
        hectares=("elderly", "size"), residents_65plus=("elderly", "sum"),
        mean_heat=("heat", "mean"), mean_tair=("tair", "mean")).reset_index().round(3)
    summary.to_csv(cfg["paths"]["tables"] / "T2_bivariate_classes.csv", index=False)
    print(summary.to_string(index=False))

    geoms = [box(e, n_, e + HA, n_ + HA) for e, n_ in zip(df["E_KOORD"], df["N_KOORD"])]
    gdf = gpd.GeoDataFrame(df, geometry=geoms, crs=aoi.crs)
    utils.save_vector(gdf, cfg["paths"]["processed"] / "T2_hectares_BS.gpkg")
    draw_map(gdf, aoi, breaks_heat, breaks_old, heat_label, cfg["paths"]["maps"] / "T2_bivariate_BS.png")
