"""Stage 9 – Task 3 evaluation: modelled cooling benefit of the scenario and its sensitivity to the air-blending distance.

For each air-blending distance in cfg["scenario"]["air_blending_runs"] (runs that are not done are skipped):
    dTair = Tair(scenario) − Tair(current)   [°C, negative = cooling]
Answers the four evaluation questions of the script with numbers:
    1 where / how much / how far:  dTair inside the courtyards, in the Wohnviertel, by distance from the intervention
    2 beneficiaries:               dTair in priority hectares, residents 65+ by cooling threshold
    3 objective:                   change of the cooling deficit (1 − HM) in priority hectares (HM is independent of r)
Outputs:
    VI_outputs/tables/T3_<name>_benefit_summary.csv     one row per distance
    VI_outputs/tables/T3_<name>_benefit_distance.csv    mean dTair by distance band and air-blending distance
    VI_outputs/tables/T3_<name>_benefit_hectares.csv    residential hectares of the Wohnviertel and surroundings
    VI_outputs/maps/T3_<name>_dTair_r<d>.png            change map (main distance)
    VI_outputs/figures/T3_<name>_sensitivity.png        dTair vs distance from the intervention, per air-blending distance
"""
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds
from rasterio.features import rasterize
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from V_scripts.t1_calibration import workspace
from V_scripts import plotting

MARGIN = 1500                       # m around the Wohnviertel analysed
BANDS = [0, 2, 50, 100, 250, 500, 1000, 1500]   # distance bands from changed cells (m); 0-2 = the changed cells
THRESHOLDS = [0.05, 0.1, 0.25, 0.5]              # cooling thresholds (°C) for residents 65+
COOL_CMAP = LinearSegmentedColormap.from_list("cool", ["#0d366b", "#3987e5", "#b7d3f6", "#f5f5f3"])
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#73726c"


def ws_dir(path_str):
    p = Path(path_str).expanduser()
    return p if p.exists() else Path.home() / "mnt" / "InVEST" / p.name


def read_window(path, bounds):
    with rasterio.open(path) as src:
        w = from_bounds(*bounds, src.transform).round_offsets().round_lengths()
        a = src.read(1, window=w).astype(np.float64)
        t = src.window_transform(w)
        a[~np.isfinite(a) | np.isclose(a, src.nodata) | (a < -1e30)] = np.nan
    return a, t


def hectare_mean(arr, transform, hect):
    """Mean of a window array per STATPOP hectare (cell centres inside the hectare)."""
    rows, cols = np.indices(arr.shape)
    x = transform.c + (cols + 0.5) * transform.a
    y = transform.f + (rows + 0.5) * transform.e
    e = (np.floor(x / 100) * 100).astype(np.int64)
    n = (np.floor(y / 100) * 100).astype(np.int64)
    df = pd.DataFrame({"E_KOORD": e.ravel(), "N_KOORD": n.ravel(), "v": arr.ravel()}).dropna()
    m = df.groupby(["E_KOORD", "N_KOORD"])["v"].mean()
    return hect.join(m, on=["E_KOORD", "N_KOORD"])["v"].to_numpy()


def run(cfg):
    sc = cfg["scenario"]
    name = sc["name"]
    base_ws = workspace(cfg)
    scen_ws = ws_dir(sc["workspace"])
    proc = cfg["paths"]["processed"]
    wv = gpd.read_file(cfg["paths"]["raw"] / cfg["files"]["wohnviertel"]).to_crs("EPSG:2056")
    site = wv[wv["wov_id"] == sc["wov_id"]]
    b = site.total_bounds
    bounds = (b[0] - MARGIN, b[1] - MARGIN, b[2] + MARGIN, b[3] + MARGIN)

    lulc_now, t = read_window(proc / "T1_lulc_current_2m_BS.tif", bounds)
    lulc_scn, _ = read_window(proc / ("T3_" + name + "_lulc_2m_BS.tif"), bounds)
    changed = (lulc_now != lulc_scn) & np.isfinite(lulc_now)
    dist = ndimage.distance_transform_edt(~changed) * cfg["res"]
    site_mask = rasterize([(site.union_all(), 1)], out_shape=changed.shape, transform=t, fill=0, dtype="uint8") == 1
    print("  changed cells:", int(changed.sum()), "=", round(changed.sum() * cfg["res"] ** 2 / 1e4, 2), "ha")

    hect = gpd.read_file(proc / "T2_hectares_BS.gpkg", bbox=bounds)
    hect = hect[hect.geometry.centroid.within(gpd.GeoSeries.from_xy([0], [0]).buffer(1e9).iloc[0])]
    hect["in_site"] = hect.geometry.centroid.within(site.union_all()).to_numpy()
    hect["priority"] = (hect["biv_class"] == cfg["task3"]["priority_class"]).to_numpy()

    # objective metric: cooling deficit (1 − HM) – HM does not depend on the air-blending distance
    hm_now, _ = read_window(base_ws / "hm_r500.tif", bounds)
    hm_scn, _ = read_window(scen_ws / ("hm_" + name + "_r500.tif"), bounds)
    hm_now[hm_now < 0] = np.nan
    hm_scn[hm_scn < 0] = np.nan
    hect["deficit_scn"] = 1 - hectare_mean(hm_scn, t, hect)
    hect["deficit_now"] = 1 - hectare_mean(hm_now, t, hect)
    high_break = pd.read_csv(cfg["paths"]["tables"] / "T2_class_breaks.csv")["break"].iloc[1]

    summary, bands_rows = [], []
    main = sc["air_blending_runs"][0]
    for d in sc["air_blending_runs"]:
        f_now = base_ws / ("T_air_r" + str(d) + ".tif")
        f_scn = scen_ws / ("T_air_" + name + "_r" + str(d) + ".tif")
        if not (f_now.exists() and f_scn.exists()):
            print("  not run yet: r", d)
            continue
        try:
            t_now, _ = read_window(f_now, bounds)
            t_scn, _ = read_window(f_scn, bounds)
        except rasterio.errors.RasterioIOError:
            print("  could not read r", d, "(still being written?)")
            continue
        dt = t_scn - t_now
        if np.isnan(dt).all():
            print("  r", d, "has no valid values yet (still being written?)")
            continue
        hect["dT_r" + str(d)] = hectare_mean(dt, t, hect)
        pri_site = hect[hect["priority"] & hect["in_site"]]
        old_site = hect[hect["in_site"]]
        row = {
            "air_blending_m": d,
            "dT_mean_changed_cells": np.nanmean(dt[changed]),
            "dT_min_anywhere": np.nanmin(dt),
            "dT_mean_wohnviertel": np.nanmean(dt[site_mask]),
            "dT_mean_priority_ha_in_site": pri_site["dT_r" + str(d)].mean(),
            "dT_mean_65plus_weighted_site": np.average(old_site["dT_r" + str(d)], weights=old_site["elderly"]),
            "area_ha_cooled_0.05": np.sum(dt <= -0.05) * cfg["res"] ** 2 / 1e4,
            "area_ha_cooled_0.1": np.sum(dt <= -0.1) * cfg["res"] ** 2 / 1e4,
        }
        allh = hect.dropna(subset=["dT_r" + str(d)])
        for th in THRESHOLDS:
            row["residents65_cooled_" + str(th)] = int(allh.loc[allh["dT_r" + str(d)] <= -th, "elderly"].sum())
        summary.append(row)
        for lo, hi in zip(BANDS[:-1], BANDS[1:]):
            m = (dist >= lo) & (dist < hi) & np.isfinite(dt)
            bands_rows.append({"air_blending_m": d, "band": f"{lo}-{hi} m", "band_mid": (lo + hi) / 2,
                               "dT_mean": np.nanmean(dt[m])})
        if d == main:
            draw_map(dt, t, site, changed, hect, cfg, name, d)

    if not summary:
        print("  no scenario results found")
        return
    s = pd.DataFrame(summary).round(4)
    s.to_csv(cfg["paths"]["tables"] / ("T3_" + name + "_benefit_summary.csv"), index=False)
    print(s.T.to_string(header=False))
    bd = pd.DataFrame(bands_rows).round(4)
    bd.to_csv(cfg["paths"]["tables"] / ("T3_" + name + "_benefit_distance.csv"), index=False)
    print(bd.pivot(index="band", columns="air_blending_m", values="dT_mean").reindex(
        [f"{lo}-{hi} m" for lo, hi in zip(BANDS[:-1], BANDS[1:])]).to_string())

    p_site = hect[hect["priority"] & hect["in_site"]]
    print("  objective: mean cooling deficit in priority hectares of the site", round(p_site["deficit_now"].mean(), 3),
          "->", round(p_site["deficit_scn"].mean(), 3), "| hectares still above the high-deficit break",
          round(high_break, 3), ":", int((p_site["deficit_scn"] > high_break).sum()), "of", len(p_site))
    keep = ["E_KOORD", "N_KOORD", "BBTOT", "elderly", "biv_class", "in_site", "priority", "deficit_now", "deficit_scn"] + \
           [c for c in hect.columns if c.startswith("dT_r")]
    hect[keep].round(4).to_csv(cfg["paths"]["tables"] / ("T3_" + name + "_benefit_hectares.csv"), index=False)
    draw_sensitivity(bd, cfg, name)


def draw_map(dt, t, site, changed, hect, cfg, name, d):
    extent = [t.c, t.c + dt.shape[1] * t.a, t.f + dt.shape[0] * t.e, t.f]
    fig, ax = plt.subplots(figsize=(10, 9))
    lim = np.nanpercentile(dt, 0.1)
    im = ax.imshow(np.ma.masked_invalid(dt), cmap=COOL_CMAP, vmin=lim, vmax=0, extent=extent, interpolation="nearest")
    hect[hect["priority"]].boundary.plot(ax=ax, color="#7a1f5c", linewidth=0.5)
    site.boundary.plot(ax=ax, color="#2c2c2a", linewidth=1.4, linestyle="--")
    design = gpd.read_file(cfg["paths"]["processed"] / ("T3_" + name + "_design.gpkg"))
    design.dissolve().plot(ax=ax, facecolor="#1b5e20", edgecolor="#1b5e20", linewidth=0.4)
    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("ΔTair scenario − current (°C)")
    cbar.outline.set_visible(False)
    ax.legend(handles=[Patch(color="#1b5e20", label="de-sealed courtyards (scenario S1)"),
                       Patch(facecolor="none", edgecolor="#7a1f5c", label="priority hectare (Task 2)"),
                       Patch(facecolor="none", edgecolor="#2c2c2a", ls="--", label="Wohnviertel " + site["wov_name"].iloc[0])],
              loc="lower left", fontsize=8, frameon=True)
    plotting.add_map_furniture(ax, corner="lower right")
    plotting.add_note(ax, f"ΔTair = Tair(scenario S1) − Tair(current), InVEST Urban Cooling 3.20.2, 2 m, "
                      f"air-blending distance {d} m. LV95.")
    ax.set_title(f"Modelled cooling of courtyard de-sealing (air-blending distance {d} m)", loc="left", fontsize=12)
    ax.set_axis_off()
    fig.savefig(cfg["paths"]["maps"] / f"T3_{name}_dTair_r{d}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_sensitivity(bd, cfg, name):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    styles = {500: (BLUE, "-o"), 200: (ORANGE, "-s"), 1000: (GREY, "-^")}
    for d, g in bd.groupby("air_blending_m"):
        c, st = styles.get(d, ("#000000", "-"))
        ax.plot(g["band"], g["dT_mean"], st, color=c, linewidth=2, markersize=6, label=f"{d} m")
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_xlabel("distance from de-sealed courtyards")
    ax.set_ylabel("mean ΔTair (°C)")
    ax.set_title("Cooling vs distance, by air-blending distance", loc="left", fontsize=11)
    ax.legend(title="air-blending distance", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e5e0", linewidth=0.6)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(cfg["paths"]["figures"] / f"T3_{name}_sensitivity.png", dpi=200)
    plt.close(fig)
