"""Stage 3 – compare modelled and observed air temperature for each calibration run (Task 1).

Reads T_air_r{distance}.tif from the InVEST workspace, samples it at the AOI stations
and computes Pearson r, RMSE, MAE and mean bias per air-blending distance.
Runs that are not done yet are skipped, so the stage can be rerun as results come in.

Outputs (VI_outputs):
    tables/T1_calibration_metrics.csv     one row per run
    tables/T1_calibration_stations.csv    observed and modelled Tair per station and run
    figures/T1_calibration.png            metrics vs. distance + scatter at the selected distance
"""
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def workspace(cfg):
    """InVEST workspace from cfg; falls back to the mounted copy when run from Claude's shell."""
    path = Path(cfg["invest"]["workspace"]).expanduser()
    if not path.exists():
        path = Path.home() / "mnt" / "InVEST" / path.name
    return path


def load_stations(cfg):
    st = gpd.read_file(cfg["paths"]["processed"] / "T1_stations_BS.gpkg")
    excluded = st["Name"].isin(cfg["invest"]["exclude_stations"])
    print("  stations:", len(st), "- excluded:", list(st.loc[excluded, "Name"]))
    return st[~excluded].reset_index(drop=True)


def sample(raster_path, stations):
    """Modelled value at each station point (cell containing the point)."""
    coords = list(zip(stations.geometry.x, stations.geometry.y))
    with rasterio.open(raster_path) as src:
        values = np.array([v[0] for v in src.sample(coords, masked=True)], dtype=float)
        nodata = src.nodata
    if nodata is not None:
        values[np.isclose(values, nodata)] = np.nan
    values[values < -1e30] = np.nan          # float32 nodata written by InVEST
    return values


def metrics(observed, modelled):
    ok = ~np.isnan(modelled)
    o = observed[ok]
    m = modelled[ok]
    diff = m - o
    return {
        "n": int(ok.sum()),
        "r": np.corrcoef(o, m)[0, 1],
        "spearman": pd.Series(o).corr(pd.Series(m), method="spearman"),
        "rmse": np.sqrt(np.mean(diff ** 2)),
        "mae": np.mean(np.abs(diff)),
        "bias": np.mean(diff),
    }


def aggregate(per_station, column, cell):
    """Mean observed and modelled Tair per square grid cell (LV95 multiples of `cell` m)."""
    d = per_station[["x", "y", "mean_temp", column]].dropna().copy()
    d["cx"] = np.floor(d["x"] / cell).astype(int)
    d["cy"] = np.floor(d["y"] / cell).astype(int)
    g = d.groupby(["cx", "cy"])[["mean_temp", column]].mean()
    return g["mean_temp"].to_numpy(), g[column].to_numpy()


BLUE = "#2a78d6"     # categorical slot 1
ORANGE = "#eb6834"   # categorical slot 2
GREY = "#73726c"


def plot(table, per_station, selected, path):
    """(a) correlation vs distance, (b) error vs distance, (c) observed vs modelled at the selected distance.
    One y-axis per panel; the selected distance is marked in (a) and (b)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    x = table["distance_m"]

    ax = axes[0]
    ax.plot(x, table["r"], "-o", color=BLUE, linewidth=2, markersize=6, label="Pearson r")
    ax.plot(x, table["spearman"], "-s", color=ORANGE, linewidth=2, markersize=6, label="Spearman ρ")
    ax.axhline(0.25, color=GREY, linewidth=0.8, linestyle=":")
    ax.text(x.max(), 0.26, "p = 0.05 (n = 62)", ha="right", va="bottom", fontsize=8, color=GREY)
    ax.set_ylim(-0.1, 0.4)
    ax.set_ylabel("correlation with observed Tair")
    ax.set_title("(a) Agreement with stations", loc="left", fontsize=11)

    ax = axes[1]
    ax.plot(x, table["rmse"], "-o", color=BLUE, linewidth=2, markersize=6, label="RMSE")
    ax.plot(x, table["bias"], "-s", color=ORANGE, linewidth=2, markersize=6, label="mean bias (model − obs.)")
    ax.set_ylim(0, 5.5)
    ax.set_ylabel("°C")
    ax.set_title("(b) Error", loc="left", fontsize=11)

    for ax in axes[:2]:
        ax.axvline(selected, color=GREY, linewidth=0.8, linestyle="--")
        ax.text(selected, ax.get_ylim()[1], " selected", ha="left", va="top", fontsize=8, color=GREY)
        ax.set_xlabel("air-blending distance (m)")
        ax.legend(fontsize=8, frameon=False, loc="lower right")

    ax = axes[2]
    column = "tair_r" + str(selected)
    ax.scatter(per_station["mean_temp"], per_station[column], s=22, color=BLUE,
               edgecolor="white", linewidth=0.6)
    lo = min(per_station["mean_temp"].min(), per_station[column].min()) - 0.5
    hi = max(per_station["mean_temp"].max(), per_station[column].max()) + 0.5
    ax.plot([lo, hi], [lo, hi], color=GREY, linewidth=0.8)
    ax.text(hi - 0.2, hi - 0.6, "1:1", ha="right", fontsize=8, color=GREY)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("observed Tair (°C)")
    ax.set_ylabel("modelled Tair (°C)")
    ax.set_title("(c) Stations at " + str(selected) + " m", loc="left", fontsize=11)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e6e5e0", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run(cfg):
    ws = workspace(cfg)
    stations = load_stations(cfg)
    observed = stations["mean_temp"].to_numpy()
    per_station = stations[["Station_ID", "Name", "x", "y", "mean_temp"]].copy()

    rows = []
    for distance in cfg["invest"]["air_blending_candidates"]:
        path = ws / ("T_air_r" + str(distance) + ".tif")
        if not path.exists():
            print("  not run yet:", path.name)
            continue
        modelled = sample(path, stations)
        column = "tair_r" + str(distance)
        per_station[column] = modelled.round(3)
        # level "station": every station; "grid_500m"/"grid_1000m": cell means, damps single-sensor noise
        for level, cell in [("station", None), ("grid_500m", 500), ("grid_1000m", 1000)]:
            if cell is None:
                o, m = observed, modelled
            else:
                o, m = aggregate(per_station, column, cell)
            row = {"distance_m": distance, "level": level}
            row.update(metrics(o, m))
            rows.append(row)

    if not rows:
        print("  no results found in", ws)
        return
    table = pd.DataFrame(rows).round(3)
    print(table.to_string(index=False))
    stations_only = table[table["level"] == "station"].reset_index(drop=True)
    best = int(stations_only.loc[stations_only["r"].idxmax(), "distance_m"])
    selected = int(cfg["invest"]["air_blending_selected"])
    print("  highest station-level r:", best, "m (not significant); selected:", selected, "m")

    table.to_csv(cfg["paths"]["tables"] / "T1_calibration_metrics.csv", index=False)
    per_station.to_csv(cfg["paths"]["tables"] / "T1_calibration_stations.csv", index=False)
    plot(stations_only, per_station, selected, cfg["paths"]["figures"] / "T1_calibration.png")
