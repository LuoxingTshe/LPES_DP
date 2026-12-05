"""Stage 4 – site delineation, ranking and comparison of the scenarios (Task 4).

The same chain runs for every scenario; only the suitability surface (i.e. the weights) differs:
    threshold (P90 of the scenario's suitability in the candidate area)
    -> regions of connected cells (D8)
    -> drop regions < 5 ha (20 cells)
    -> mean suitability per site -> rank -> top 50
Winter production per site = sum of the cells' GWh/ha (ARE ch. 2.1.4) x 0.25 ha.

Outputs (IV_data_processed, on the Stage 1 window):
    T4_sites_<scenario>.tif      rank 1-50 of the top sites, 0 = no site (uint16)
    T4_convergence.tif           which scenarios select a cell: A = 1, B = 2, C = 4, summed (uint8, 0-7)
    T4_final_sites.tif           top 50 of the recommended scenario (only if sites.recommended is set)
Outputs (VI_outputs):
    tables/T4_sites_<scenario>.csv   the 50 sites: area, mean score, criterion means, production, centre
    tables/T4_summary.csv            one row per scenario (threshold, areas, production, criterion means)
    tables/T4_compare.csv            pairwise overlap: shared area, Jaccard index, shared sites
    maps/T4_sites_quicklook.png
"""
import numpy as np
import pandas as pd
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from V_scripts import utils

NODATA = -9999.0
CELL_HA = 0.25
SCENARIO_BIT = {"A": 1, "B": 2, "C": 4}


def read_float(name, cfg):
    array, _ = utils.read_tif(cfg["paths"]["processed"] / name)
    array = array.astype("float64")
    array[array == NODATA] = np.nan
    return array


def structure(cfg):
    if cfg["sites"]["connectivity"] == 4:
        return ndimage.generate_binary_structure(2, 1)
    return ndimage.generate_binary_structure(2, 2)


def delineate(suit, candidate, cfg):
    """Threshold -> connected regions -> keep regions >= min_cells. Returns (labels, kept ids, threshold)."""
    threshold = float(np.percentile(suit[candidate], cfg["sites"]["threshold_pct"]))
    selected = candidate & (suit >= threshold)
    labels, n = ndimage.label(selected, structure=structure(cfg))
    sizes = np.bincount(labels.ravel())
    kept = np.where(sizes >= cfg["sites"]["min_cells"])[0]
    kept = kept[kept != 0]                      # label 0 = background
    return labels, kept, threshold


def site_table(labels, ids, suit, scores, yield_ha, are, profile, cfg):
    """One row per site: size, mean suitability, criterion means, winter production, share in ARE areas."""
    t = profile["transform"]
    rows_idx, cols_idx = np.indices(labels.shape)
    table = pd.DataFrame({"label": ids})
    table["cells"] = ndimage.sum(np.ones(labels.shape), labels, ids)
    table["area_ha"] = table["cells"] * CELL_HA
    table["mean_suit"] = ndimage.mean(np.nan_to_num(suit), labels, ids)
    for name, score in scores.items():
        table[name] = ndimage.mean(np.nan_to_num(score), labels, ids)
    table["winter_gwh"] = ndimage.sum(np.nan_to_num(yield_ha), labels, ids) * CELL_HA
    table["gwh_per_ha"] = table["winter_gwh"] / table["area_ha"]
    table["national_interest"] = table["winter_gwh"] >= cfg["sites"]["national_interest_gwh"]
    table["in_are_pct"] = 100.0 * ndimage.mean(are.astype(float), labels, ids)
    centre_row = ndimage.mean(rows_idx, labels, ids)
    centre_col = ndimage.mean(cols_idx, labels, ids)
    table["E"] = (t.c + (centre_col + 0.5) * t.a).round(0)
    table["N"] = (t.f + (centre_row + 0.5) * t.e).round(0)
    table = table.sort_values("mean_suit", ascending=False).reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table


def rank_raster(labels, top):
    """Raster with the rank (1-50) of each top site, 0 elsewhere."""
    lookup = np.zeros(labels.max() + 1, dtype="uint16")
    lookup[top["label"].to_numpy()] = top["rank"].to_numpy()
    return lookup[labels]


def compare(site_rasters, labels_by_scenario, top_by_scenario):
    """Pairwise: shared area (ha), Jaccard index, and how many of X's sites overlap a site of Y."""
    keys = list(site_rasters)
    rows = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            in_a = site_rasters[a] > 0
            in_b = site_rasters[b] > 0
            shared = in_a & in_b
            union = in_a | in_b
            # sites of a that share at least one cell with a site of b, and vice versa
            shared_sites_a = len(np.unique(site_rasters[a][shared]))
            shared_sites_b = len(np.unique(site_rasters[b][shared]))
            rows.append({
                "pair": a + "-" + b,
                "area_a_ha": in_a.sum() * CELL_HA,
                "area_b_ha": in_b.sum() * CELL_HA,
                "shared_ha": shared.sum() * CELL_HA,
                "jaccard": shared.sum() / union.sum(),
                "sites_a_overlapping_b": shared_sites_a,
                "sites_b_overlapping_a": shared_sites_b,
            })
    in_all = np.ones(next(iter(site_rasters.values())).shape, dtype=bool)
    for r in site_rasters.values():
        in_all = in_all & (r > 0)
    rows.append({"pair": "all", "shared_ha": in_all.sum() * CELL_HA})
    return pd.DataFrame(rows).round(3)


def summary_row(key, cfg, threshold, n_sites, top):
    row = {
        "scenario": key,
        "name": cfg["scenarios"][key]["name"],
        "threshold": threshold,
        "sites_ge_5ha": n_sites,
        "top_area_ha": top["area_ha"].sum(),
        "top_median_area_ha": top["area_ha"].median(),
        "top_mean_suit": top["mean_suit"].mean(),
        "top_min_suit": top["mean_suit"].min(),
        "top_winter_gwh": top["winter_gwh"].sum(),
        "top_gwh_per_ha": top["winter_gwh"].sum() / top["area_ha"].sum(),
        "top_national_interest": int(top["national_interest"].sum()),
        "top_in_are_pct": (top["in_are_pct"] * top["area_ha"]).sum() / top["area_ha"].sum(),
    }
    for name in cfg["criteria"]:
        row["mean_" + name] = (top[name] * top["area_ha"]).sum() / top["area_ha"].sum()
    return row


def quicklook(site_rasters, convergence, candidate, canton, profile, cfg):
    t = profile["transform"]
    extent = [t.c, t.c + profile["width"] * t.a, t.f + profile["height"] * t.e, t.f]
    background = np.where(canton, np.where(candidate, 1, 0), np.nan)
    keys = list(site_rasters)
    fig, axes = plt.subplots(1, len(keys) + 1, figsize=(5.2 * (len(keys) + 1), 5.4))
    for ax, key in zip(axes, keys):
        ax.imshow(background, cmap=ListedColormap(["#eeeeee", "#c9c9c9"]), extent=extent,
                  interpolation="nearest")
        sites = np.ma.masked_equal(site_rasters[key], 0)
        ax.imshow(sites > 0, cmap=ListedColormap(["#d7191c"]), extent=extent, interpolation="nearest")
        ax.set_title(key + ": " + cfg["scenarios"][key]["name"], fontsize=9)
    # convergence: how many scenarios select the cell
    count = np.zeros(convergence.shape, dtype="uint8")
    for bit in SCENARIO_BIT.values():
        count = count + ((convergence & bit) > 0).astype("uint8")
    colours = ["#fdae61", "#2b83ba", "#1a1a1a"]
    axes[-1].imshow(background, cmap=ListedColormap(["#eeeeee", "#c9c9c9"]), extent=extent,
                    interpolation="nearest")
    axes[-1].imshow(np.ma.masked_equal(count, 0), cmap=ListedColormap(colours), vmin=0.5, vmax=3.5,
                    extent=extent, interpolation="nearest")
    axes[-1].legend(handles=[Patch(color=c, label=str(i + 1) + " scenario(s)") for i, c in enumerate(colours)],
                    loc="lower left", fontsize=8)
    axes[-1].set_title("Convergence of the top 50 sites", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(cfg["paths"]["maps"] / "T4_sites_quicklook.png", dpi=120)
    plt.close(fig)


def run(cfg):
    processed = cfg["paths"]["processed"]
    tables = cfg["paths"]["tables"]
    canton_raw, profile = utils.read_tif(processed / "T1_canton.tif")
    canton = canton_raw == 1
    candidate_raw, _ = utils.read_tif(processed / "T2_candidate.tif")
    candidate = candidate_raw == 1
    are_raw, _ = utils.read_tif(processed / "T1_are_pruefenswerte_gebiete.tif")
    are = are_raw == 1
    yield_ha = read_float("T1_yield_winter_gwh_ha.tif", cfg)
    scores = {name: read_float("T3_" + name + ".tif", cfg) for name in cfg["criteria"]}

    top_n = cfg["sites"]["top_n"]
    site_rasters = {}
    labels_by_scenario = {}
    top_by_scenario = {}
    summary = []
    convergence = np.zeros(canton.shape, dtype="uint8")
    for key in cfg["scenarios"]:
        suit = read_float("T3_suit_" + key + ".tif", cfg)
        labels, ids, threshold = delineate(suit, candidate, cfg)
        sites = site_table(labels, ids, suit, scores, yield_ha, are, profile, cfg)
        if len(sites) < top_n:
            print("  WARNING: scenario", key, "has only", len(sites), "sites >= 5 ha")
        top = sites.head(top_n).copy()
        top.drop(columns="label").round(3).to_csv(tables / ("T4_sites_" + key + ".csv"), index=False)

        site_rasters[key] = rank_raster(labels, top)
        utils.save_tif(site_rasters[key], processed / ("T4_sites_" + key + ".tif"), profile, nodata=0)
        convergence = convergence + np.where(site_rasters[key] > 0, SCENARIO_BIT[key], 0).astype("uint8")
        labels_by_scenario[key] = labels
        top_by_scenario[key] = top
        summary.append(summary_row(key, cfg, threshold, len(sites), top))
        print("  %s: threshold %.3f, %d sites >= 5 ha, top %d: %.0f ha, %.1f GWh winter, %d reach %g GWh"
              % (key, threshold, len(sites), top_n, top["area_ha"].sum(), top["winter_gwh"].sum(),
                 top["national_interest"].sum(), cfg["sites"]["national_interest_gwh"]))

    utils.save_tif(convergence, processed / "T4_convergence.tif", profile, nodata=0)
    summary = pd.DataFrame(summary).round(3)
    summary.to_csv(tables / "T4_summary.csv", index=False)
    comparison = compare(site_rasters, labels_by_scenario, top_by_scenario)
    comparison.to_csv(tables / "T4_compare.csv", index=False)
    print(summary.drop(columns="name").T.to_string())
    print(comparison.to_string(index=False))

    recommended = cfg["sites"].get("recommended")
    if recommended:
        utils.save_tif(site_rasters[recommended], processed / "T4_final_sites.tif", profile, nodata=0)
        print("  final site raster: scenario", recommended)

    quicklook(site_rasters, convergence, candidate, canton, profile, cfg)
