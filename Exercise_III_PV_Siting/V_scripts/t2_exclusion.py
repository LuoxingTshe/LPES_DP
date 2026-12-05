"""Stage 2 – exclusion raster, key figures and comparison with the ARE areas worth examining (Task 2).

Every rule in cfg.yaml (exclusion.rules) gives one boolean mask. A cell is excluded by the first group
(1 -> 4) that hits it, so each excluded cell has exactly one reason group.

Outputs (IV_data_processed, on the Stage 1 window, uint8, 255 = outside the canton):
    T2_exclusion.tif        0 = candidate, 1-4 = exclusion group
    T2_candidate.tif        1 = candidate, 0 = excluded
    T2_vs_are.tif           1 = candidate inside ARE areas, 2 = only our candidate area,
                            3 = ARE area that we exclude, 4 = excluded by both
Outputs (VI_outputs):
    tables/T2_exclusion_rules.csv   area per rule (total and unique) in ha and % of the canton
    tables/T2_exclusion_groups.csv  area per group (first group that hits a cell)
    tables/T2_are_overlap.csv       ARE areas: which of our groups excludes them (first group)
    tables/T2_are_overlap_rules.csv ARE areas hit by each rule (a cell can be hit by several)
    tables/T2_key_figures.csv       values for portfolio page 3
    maps/T2_exclusion_quicklook.png
"""
import numpy as np
import pandas as pd
import pyogrio
import shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from V_scripts import utils

CELL_HA = 0.25          # 50 m x 50 m
OUTSIDE = 255

GROUP_COLOURS = ["#f2efe6", "#9e9e9e", "#7b3294", "#c2a5cf", "#e08214"]   # candidate, groups 1-4
VS_ARE_COLOURS = ["#1a9641", "#a6d96a", "#d7191c", "#e8e8e8"]            # classes 1-4
VS_ARE_NAMES = ["candidate inside ARE areas", "only our candidate area",
                "ARE area that we exclude", "excluded by both"]


def vector_mask(rule, profile, cfg):
    """Read the rule's layer (with its SQL filter), buffer if asked, and burn it onto the grid."""
    gdb = cfg["paths"]["raw"] / cfg["files"]["gdb"]
    gdf = pyogrio.read_dataframe(gdb, layer=rule["layer"], where=rule.get("where"), force_2d=True)

    geoms = gdf.geometry.values
    if rule.get("hectare", False):
        # STATPOP points are the south-west corners of inhabited hectares -> 100 m squares
        x = gdf["E_KOORD"].to_numpy(dtype=float)
        y = gdf["N_KOORD"].to_numpy(dtype=float)
        geoms = shapely.box(x, y, x + 100.0, y + 100.0)

    buffer_m = rule.get("buffer_m", 0)
    if buffer_m > 0:
        geoms = shapely.buffer(geoms, buffer_m)

    # polygons: cell centre inside; lines and points: every touched cell
    types = set(shapely.get_type_id(geoms))
    is_polygon = types <= {3, 6}       # 3 = Polygon, 6 = MultiPolygon
    mask = utils.burn(list(geoms), profile, all_touched=not is_polygon)
    return mask, len(gdf)


def raster_mask(rule, cfg):
    """Compare a Stage 1 raster with the rule's value. NoData never excludes."""
    array, _ = utils.read_tif(cfg["paths"]["processed"] / rule["raster"])
    array = array.astype("float64")
    array[array == -9999.0] = np.nan
    value = rule["value"]
    op = rule["op"]
    with np.errstate(invalid="ignore"):
        if op == ">":
            mask = array > value
        elif op == "<":
            mask = array < value
        elif op == "==":
            mask = array == value
        else:
            raise ValueError("unknown op " + op)
    return mask


def build_masks(profile, cfg):
    masks = {}
    for rule in cfg["exclusion"]["rules"]:
        if "raster" in rule:
            masks[rule["name"]] = raster_mask(rule, cfg)
            print("  %-26s raster %s %s %s" % (rule["name"], rule["raster"], rule["op"], rule["value"]))
        else:
            mask, n = vector_mask(rule, profile, cfg)
            masks[rule["name"]] = mask
            print("  %-26s %-38s features %6d" % (rule["name"], rule["layer"], n))
    return masks


def exclusion_raster(masks, canton, cfg):
    """0 = candidate, else the first group (1 -> 4) whose rules hit the cell; 255 outside the canton."""
    result = np.zeros(canton.shape, dtype="uint8")
    for group in sorted(cfg["exclusion"]["groups"]):
        hit = np.zeros(canton.shape, dtype=bool)
        for rule in cfg["exclusion"]["rules"]:
            if rule["group"] == group:
                hit = hit | masks[rule["name"]]
        result[hit & (result == 0)] = group
    result[~canton] = OUTSIDE
    return result


def rule_table(masks, canton, cfg):
    """Area of every rule inside the canton, and the area that no other rule excludes (unique)."""
    count = np.zeros(canton.shape, dtype="uint8")
    for mask in masks.values():
        count = count + mask.astype("uint8")

    n_canton = int(canton.sum())
    rows = []
    for rule in cfg["exclusion"]["rules"]:
        mask = masks[rule["name"]] & canton
        unique = mask & (count == 1)
        rows.append({
            "group": rule["group"],
            "rule": rule["name"],
            "source": rule.get("layer", rule.get("raster")),
            "filter": rule.get("where", "") if "layer" in rule else rule["op"] + " " + str(rule["value"]),
            "buffer_m": rule.get("buffer_m", 0),
            "area_ha": mask.sum() * CELL_HA,
            "pct_canton": 100.0 * mask.sum() / n_canton,
            "unique_ha": unique.sum() * CELL_HA,
            "note": rule.get("note", ""),
        })
    return pd.DataFrame(rows).round(2)


def group_table(exclusion, canton, cfg):
    n_canton = int(canton.sum())
    rows = []
    for group, name in sorted(cfg["exclusion"]["groups"].items()):
        n = int(np.sum(exclusion == group))
        rows.append({"group": group, "name": name, "area_ha": n * CELL_HA, "pct_canton": 100.0 * n / n_canton})
    n = int(np.sum(exclusion == 0))
    rows.append({"group": 0, "name": "candidate area", "area_ha": n * CELL_HA, "pct_canton": 100.0 * n / n_canton})
    return pd.DataFrame(rows).round(2)


def compare_are(candidate, are, canton):
    """Four classes for the portfolio map (page 3)."""
    classes = np.full(canton.shape, OUTSIDE, dtype="uint8")
    classes[canton & candidate & are] = 1
    classes[canton & candidate & ~are] = 2
    classes[canton & ~candidate & are] = 3
    classes[canton & ~candidate & ~are] = 4
    return classes


def key_figures(exclusion, are, canton):
    n_canton = int(canton.sum())
    candidate = exclusion == 0
    excluded = canton & ~candidate
    are_in = canton & are
    rows = [
        ("Canton area", n_canton),
        ("Excluded area", int(excluded.sum())),
        ("Remaining candidate area", int(candidate.sum())),
        ("ARE areas worth examining", int(are_in.sum())),
        ("Candidate area inside ARE areas", int(np.sum(candidate & are_in))),
        ("ARE areas that we exclude", int(np.sum(excluded & are_in))),
    ]
    table = pd.DataFrame(rows, columns=["key_figure", "cells"])
    table["ha"] = table["cells"] * CELL_HA
    table["pct_canton"] = 100.0 * table["cells"] / n_canton
    n_cand = int(candidate.sum())
    n_are = int(are_in.sum())
    table["pct_of_candidate"] = np.nan
    table["pct_of_are"] = np.nan
    table.loc[table["key_figure"] == "Candidate area inside ARE areas", "pct_of_candidate"] = \
        100.0 * np.sum(candidate & are_in) / n_cand
    table.loc[table["key_figure"] == "Candidate area inside ARE areas", "pct_of_are"] = \
        100.0 * np.sum(candidate & are_in) / n_are
    table.loc[table["key_figure"] == "ARE areas that we exclude", "pct_of_are"] = \
        100.0 * np.sum(excluded & are_in) / n_are
    return table.round(2)


def are_overlap(exclusion, are, canton, cfg):
    """Which of our exclusion groups removes the ARE areas (first group that hits)."""
    are_in = canton & are
    n_are = int(are_in.sum())
    rows = []
    for group, name in sorted(cfg["exclusion"]["groups"].items()):
        n = int(np.sum(are_in & (exclusion == group)))
        rows.append({"group": group, "name": name, "area_ha": n * CELL_HA, "pct_of_are": 100.0 * n / n_are})
    return pd.DataFrame(rows).round(2)


def are_overlap_by_rule(masks, exclusion, are, canton, cfg):
    """ARE cells hit by each rule (a cell can be hit by several rules)."""
    are_in = canton & are
    n_are = int(are_in.sum())
    rows = []
    for rule in cfg["exclusion"]["rules"]:
        n = int(np.sum(are_in & masks[rule["name"]]))
        if n > 0:
            rows.append({"rule": rule["name"], "group": rule["group"], "are_ha_hit": n * CELL_HA,
                         "pct_of_are": 100.0 * n / n_are})
    return pd.DataFrame(rows).sort_values("are_ha_hit", ascending=False).round(2)


def quicklook(exclusion, vs_are, profile, cfg):
    t = profile["transform"]
    extent = [t.c, t.c + profile["width"] * t.a, t.f + profile["height"] * t.e, t.f]
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    shown = np.ma.masked_equal(exclusion, OUTSIDE)
    axes[0].imshow(shown, cmap=ListedColormap(GROUP_COLOURS), vmin=-0.5, vmax=4.5,
                   extent=extent, interpolation="nearest")
    names = ["candidate area"] + [str(g) + " " + n for g, n in sorted(cfg["exclusion"]["groups"].items())]
    axes[0].legend(handles=[Patch(color=c, label=n) for c, n in zip(GROUP_COLOURS, names)],
                   loc="lower left", fontsize=8)
    axes[0].set_title("Exclusion (first group that hits a cell)")

    shown = np.ma.masked_equal(vs_are, OUTSIDE)
    axes[1].imshow(shown, cmap=ListedColormap(VS_ARE_COLOURS), vmin=0.5, vmax=4.5,
                   extent=extent, interpolation="nearest")
    axes[1].legend(handles=[Patch(color=c, label=n) for c, n in zip(VS_ARE_COLOURS, VS_ARE_NAMES)],
                   loc="lower left", fontsize=8)
    axes[1].set_title("Candidate area vs. ARE areas worth examining")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(cfg["paths"]["maps"] / "T2_exclusion_quicklook.png", dpi=130)
    plt.close(fig)


def run(cfg):
    processed = cfg["paths"]["processed"]
    tables = cfg["paths"]["tables"]
    canton_raw, profile = utils.read_tif(processed / "T1_canton.tif")
    canton = canton_raw == 1

    masks = build_masks(profile, cfg)
    exclusion = exclusion_raster(masks, canton, cfg)
    candidate = exclusion == 0

    are_raw, _ = utils.read_tif(processed / "T1_are_pruefenswerte_gebiete.tif")
    are = are_raw == 1
    vs_are = compare_are(candidate, are, canton)

    utils.save_tif(exclusion, processed / "T2_exclusion.tif", profile, nodata=OUTSIDE)
    cand_out = np.where(canton, candidate.astype("uint8"), OUTSIDE).astype("uint8")
    utils.save_tif(cand_out, processed / "T2_candidate.tif", profile, nodata=OUTSIDE)
    utils.save_tif(vs_are, processed / "T2_vs_are.tif", profile, nodata=OUTSIDE)

    rules = rule_table(masks, canton, cfg)
    rules.to_csv(tables / "T2_exclusion_rules.csv", index=False)
    groups = group_table(exclusion, canton, cfg)
    groups.to_csv(tables / "T2_exclusion_groups.csv", index=False)
    overlap = are_overlap(exclusion, are, canton, cfg)
    overlap.to_csv(tables / "T2_are_overlap.csv", index=False)
    overlap_rules = are_overlap_by_rule(masks, exclusion, are, canton, cfg)
    overlap_rules.to_csv(tables / "T2_are_overlap_rules.csv", index=False)
    figures = key_figures(exclusion, are, canton)
    figures.to_csv(tables / "T2_key_figures.csv", index=False)

    quicklook(exclusion, vs_are, profile, cfg)
    print(groups.to_string(index=False))
    print(figures.to_string(index=False))
