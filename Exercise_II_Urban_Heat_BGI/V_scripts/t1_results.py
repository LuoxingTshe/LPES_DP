"""Stage 4 – Task 1 results for the selected air-blending distance.

Outputs (VI_outputs):
    maps/T1_tair_current_BS.png        air temperature map (legend, scale bar, north arrow)
    maps/T1_hm_current_BS.png          heat mitigation index map
    tables/T1_stats_by_class.csv       mean cc, hm, Tair per land-cover class (contribution of land-cover types)
    tables/T1_stats_by_municipality.csv InVEST AOI statistics per municipality
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from rasterio.features import geometry_mask
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from V_scripts import plotting
from V_scripts.t1_calibration import workspace

# single-hue sequential ramps, light -> dark (warm for temperature, green for mitigation)
TAIR_CMAP = LinearSegmentedColormap.from_list("tair", ["#fdf1e9", "#f6b892", "#eb6834", "#b8431a", "#6e2410"])
HM_CMAP = LinearSegmentedColormap.from_list("hm", ["#f3f7ee", "#b9d99a", "#5fa83a", "#2c6e1b", "#123d0b"])
DISPLAY_FACTOR = 5          # 2 m cells averaged to 10 m for display only
BLOCK = 512                 # rows per block for the full-resolution statistics


def read_display(path, factor, aoi):
    """Raster averaged to a coarser grid for plotting, masked outside the AOI; returns masked array and extent."""
    with rasterio.open(path) as src:
        shape = (src.height // factor, src.width // factor)
        data = src.read(1, out_shape=shape, resampling=Resampling.average, masked=True)
        b = src.bounds
        transform = src.transform * src.transform.scale(src.width / shape[1], src.height / shape[0])
    outside = geometry_mask(aoi.geometry, out_shape=shape, transform=transform)
    data = np.ma.array(data, mask=np.ma.getmaskarray(data) | outside)
    data = np.ma.masked_less(data, -1e30)
    data = np.ma.masked_less(data, 0) if data.min() < 0 and data.max() <= 1 else data   # hm/cc nodata = -1
    return data, [b.left, b.right, b.bottom, b.top]


def draw_map(data, extent, aoi, cmap, vmin, vmax, label, title, path):
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
    aoi.boundary.plot(ax=ax, color="#2c2c2a", linewidth=0.7)
    for _, row in aoi.iterrows():
        p = row.geometry.representative_point()
        ax.annotate(row["NAME"], (p.x, p.y), fontsize=9, ha="center", color="#2c2c2a",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))
    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label(label)
    cbar.outline.set_visible(False)
    plotting.add_map_furniture(ax, corner="lower right")
    ax.set_title(title, loc="left", fontsize=12)
    plotting.add_note(ax, "InVEST Urban Cooling 3.20.2, factors method, 2 m LULC (AV Basel-Stadt), "
                      "air-blending distance 500 m. Displayed at 10 m. LV95.")
    ax.set_axis_off()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def stats_by_class(cfg, lulc_path, rasters, aoi):
    """Mean of each raster per land-cover class, read in blocks at full 2 m resolution.
    InVEST clips its outputs to the AOI bounding box, so the LULC window is offset by coordinates."""
    codes = sorted(int(k) for k in cfg["classes"])
    n = len(codes)
    sums = {name: np.zeros(n) for name in rasters}
    counts = np.zeros(n)
    srcs = {name: rasterio.open(p) for name, p in rasters.items()}
    ref = srcs["tair"]
    with rasterio.open(lulc_path) as lulc_src:
        col_off = int(round((ref.transform.c - lulc_src.transform.c) / cfg["res"]))
        row_off = int(round((lulc_src.transform.f - ref.transform.f) / cfg["res"]))
        for row in range(0, ref.height, BLOCK):
            height = min(BLOCK, ref.height - row)
            lulc = lulc_src.read(1, window=Window(col_off, row_off + row, ref.width, height))
            block_transform = ref.window_transform(Window(0, row, ref.width, height))
            inside = ~geometry_mask(aoi.geometry, out_shape=lulc.shape, transform=block_transform)
            valid = (lulc != cfg["nodata"]) & inside
            values = {}
            for name, src in srcs.items():
                v = src.read(1, window=Window(0, row, ref.width, height))
                valid &= np.isfinite(v) & ~np.isclose(v, src.nodata)
                values[name] = v
            idx = np.searchsorted(codes, lulc[valid])
            counts += np.bincount(idx, minlength=n)[:n]
            for name, v in values.items():
                sums[name] += np.bincount(idx, weights=v[valid], minlength=n)[:n]
    for src in srcs.values():
        src.close()
    table = pd.DataFrame({
        "lucode": codes,
        "name": [cfg["classes"][c][0] for c in codes],
        "area_ha": counts * cfg["res"] ** 2 / 1e4,
        "share_pct": 100 * counts / counts.sum(),
    })
    for name in rasters:
        table["mean_" + name] = sums[name] / counts
    return table.round(3)


def run(cfg):
    ws = workspace(cfg)
    d = cfg["invest"]["air_blending_selected"]
    suffix = "_r" + str(d)
    rasters = {
        "cc": ws / ("cc" + suffix + ".tif"),
        "hm": ws / ("hm" + suffix + ".tif"),
        "tair": ws / ("T_air" + suffix + ".tif"),
    }
    aoi = gpd.read_file(cfg["paths"]["processed"] / "T1_aoi_municipalities_BS.gpkg")

    tair, extent = read_display(rasters["tair"], DISPLAY_FACTOR, aoi)
    lo, hi = np.percentile(tair.compressed(), [1, 99])
    print("  Tair (10 m display) 1st-99th percentile:", round(lo, 2), "-", round(hi, 2))
    draw_map(tair, extent, aoi, TAIR_CMAP, np.floor(lo * 2) / 2, np.ceil(hi * 2) / 2, "air temperature Tair (°C)",
             "Modelled air temperature, current land cover, Basel-Stadt",
             cfg["paths"]["maps"] / "T1_tair_current_BS.png")

    hm, extent = read_display(rasters["hm"], DISPLAY_FACTOR, aoi)
    draw_map(hm, extent, aoi, HM_CMAP, 0, 1, "heat mitigation index HM (–)",
             "Heat mitigation index, current land cover, Basel-Stadt",
             cfg["paths"]["maps"] / "T1_hm_current_BS.png")

    by_class = stats_by_class(cfg, cfg["paths"]["processed"] / "T1_lulc_current_2m_BS.tif", rasters, aoi)
    by_class.to_csv(cfg["paths"]["tables"] / "T1_stats_by_class.csv", index=False)
    print(by_class.to_string(index=False))

    uhi = gpd.read_file(ws / ("uhi_results" + suffix + ".shp"))
    by_mun = uhi[["NAME", "EINWOHNERZ", "avg_cc", "avg_tmp_v", "avg_tmp_an"]].rename(columns={
        "EINWOHNERZ": "residents", "avg_cc": "mean_cc", "avg_tmp_v": "mean_tair_C", "avg_tmp_an": "mean_anomaly_C"})
    by_mun = by_mun.round(3)
    by_mun.to_csv(cfg["paths"]["tables"] / "T1_stats_by_municipality.csv", index=False)
    print(by_mun.to_string(index=False))
