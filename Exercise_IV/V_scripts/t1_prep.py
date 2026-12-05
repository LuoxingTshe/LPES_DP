"""Stage 1 – land cover -> resistance raster and source habitat patches (Task 2, first bullet).

Steps
    1. read the course land cover inside the study window and clip it
    2. model class = course class, except sports lawns -> grassland (cfg reclass_by_artzh)
    3. resistance per polygon from the cfg table (stored as a column, so NbS scenarios only edit this column)
    4. rasterise at 2 m: polygons are burnt in ascending resistance, so where several polygons share a cell
       the highest resistance wins; barriers (>= 1000) are burnt again with all_touched=True so that a
       diagonal move can never slip through a one-cell-wide road, railway or stream (Rothley 2005)
    5. habitat patches: habitat cells (parks, gardens, forest) + footpaths / pavements / forest roads that lie
       inside habitat; 8-neighbour patches; keep patches >= min_patch_ha

Outputs (IV_data_processed)
    T1_lulc_model.gpkg      clipped polygons with columns lulc_id, artzh, model_class, resistance
    T1_class.tif            model class per cell (uint8, 0 = no polygon)
    T1_resistance.tif       resistance per cell (float32)
    T1_patches.tif          source patch id per cell (int32, 0 = not a source patch)
Outputs (VI_outputs)
    tables/T1_patches.csv   one row per source patch: area, centroid, share of parks / gardens / forest
    tables/T1_class_shares.csv   area per model class in the window
    maps/T1_resistance.png  land cover / resistance map with the source patches
"""
import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from scipy import ndimage

from V_scripts import utils


def load_landcover(cfg):
    """Steps 1–3: clipped polygons with model class and resistance."""
    xmin, ymin, xmax, ymax = cfg["grid"]["window"]
    path = cfg["paths"]["raw"] / cfg["files"]["lulc"]
    gdf = gpd.read_file(path, bbox=(xmin, ymin, xmax, ymax), columns=["lulc_id", "artzh", "road_w_m"])
    gdf = gpd.clip(gdf, (xmin, ymin, xmax, ymax))
    gdf = gdf[~gdf.geometry.is_empty].reset_index(drop=True)

    gdf["model_class"] = gdf["lulc_id"]
    for artzh, new_class in cfg["reclass_by_artzh"].items():
        gdf.loc[gdf["artzh"] == artzh, "model_class"] = new_class

    gdf["resistance"] = gdf["model_class"].map(cfg["resistance"]).astype(float)
    if gdf["resistance"].isna().any():
        raise ValueError("model classes without resistance: " + str(gdf.loc[gdf.resistance.isna(), "model_class"].unique()))
    return gdf


def burn_values(gdf, column, g, fill, dtype, barrier_min):
    """Step 4: rasterise one column; highest resistance wins; barriers burnt again with all_touched."""
    ordered = gdf.sort_values("resistance")                      # low first, high last -> high wins
    shapes = zip(ordered.geometry, ordered[column])
    out = rasterize(shapes, out_shape=g["shape"], transform=g["transform"], fill=fill, dtype=dtype)

    barriers = ordered[ordered["resistance"] >= barrier_min]
    shapes = zip(barriers.geometry, barriers[column])
    touched = rasterize(shapes, out_shape=g["shape"], transform=g["transform"], fill=0, dtype=dtype,
                        all_touched=True)
    out[touched != 0] = touched[touched != 0]
    return out


def inside_habitat_paths(gdf, cfg):
    """Footpaths / pavements / forest roads whose outline mostly touches habitat polygons."""
    hab_cfg = cfg["habitat"]
    habitat = gdf[gdf["model_class"].isin(hab_cfg["classes"])].geometry.union_all()
    paths = gdf[gdf["artzh"].isin(hab_cfg["merge_paths"])].copy()
    outline = paths.geometry.boundary
    touching = outline.intersection(habitat.buffer(0.5))       # part of the outline that touches habitat
    paths["share"] = touching.length / outline.length
    return paths[paths["share"] >= hab_cfg["merge_min_share"]]


def source_patches(classes, gdf, cfg, g):
    """Step 5: label habitat (+ inside paths) into patches and keep the ones >= min_patch_ha."""
    hab_cfg = cfg["habitat"]
    habitat = np.isin(classes, hab_cfg["classes"])
    paths = inside_habitat_paths(gdf, cfg)
    on_path = rasterize(((geom, 1) for geom in paths.geometry), out_shape=g["shape"],
                        transform=g["transform"], fill=0, dtype="uint8") == 1
    candidate = habitat | (on_path & (classes != 6) & (classes != 8))   # never merge across a barrier cell

    structure = np.ones((3, 3)) if hab_cfg["connectivity"] == 8 else None
    labels, n = ndimage.label(candidate, structure=structure)
    cell_ha = g["res"] ** 2 / 1e4
    area_ha = ndimage.sum(habitat, labels, index=np.arange(1, n + 1)) * cell_ha   # habitat cells only
    keep = np.where(area_ha >= hab_cfg["min_patch_ha"])[0] + 1                    # label ids to keep

    patches = np.zeros(classes.shape, dtype="int32")
    for new_id, old_id in enumerate(keep, start=1):
        patches[labels == old_id] = new_id
    print(f"   habitat components: {n}, kept >= {hab_cfg['min_patch_ha']} ha: {len(keep)}; "
          f"paths merged into habitat: {len(paths)}")
    return patches


def patch_table(patches, classes, g):
    ids = np.arange(1, patches.max() + 1)
    cell_ha = g["res"] ** 2 / 1e4
    rows, cols = np.nonzero(patches)
    pid = patches[rows, cols]
    table = pd.DataFrame({"patch": ids})
    table["area_ha"] = np.bincount(pid, minlength=len(ids) + 1)[1:] * cell_ha
    table["E"] = np.bincount(pid, weights=g["xs"][cols], minlength=len(ids) + 1)[1:] / np.bincount(pid)[1:]
    table["N"] = np.bincount(pid, weights=g["ys"][rows], minlength=len(ids) + 1)[1:] / np.bincount(pid)[1:]
    for k, name in [(1, "park"), (4, "garden"), (9, "forest")]:
        hits = np.bincount(pid, weights=(classes[rows, cols] == k), minlength=len(ids) + 1)[1:]
        table["share_" + name] = hits / np.bincount(pid)[1:]
    return table.round({"area_ha": 2, "E": 0, "N": 0, "share_park": 2, "share_garden": 2, "share_forest": 2})


def plot_map(classes, patches, g, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(11, 11), dpi=150)
    ax.imshow(utils.class_rgb(classes), extent=g["extent"], interpolation="nearest")
    ax.contour(g["xs"], g["ys"], patches > 0, levels=[0.5], colors="#2b2bd9", linewidths=0.6)
    utils.class_legend(ax, extra=[Line2D([], [], color="#2b2bd9", lw=1.2, label="Source patch (habitat ≥ 1 ha)")])
    utils.decorate(ax, g, "Baseline land cover and resistance (2 m), Zürich-Oerlikon")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg):
    g = utils.grid(cfg)
    prof = utils.profile(g)
    processed, tables, maps = cfg["paths"]["processed"], cfg["paths"]["tables"], cfg["paths"]["maps"]
    barrier_min = cfg["barrier_min_resistance"]

    gdf = load_landcover(cfg)
    print(f"   polygons in window: {len(gdf)}")
    utils.save_vector(gdf, processed / "T1_lulc_model.gpkg")

    classes = burn_values(gdf, "model_class", g, fill=0, dtype="uint8", barrier_min=barrier_min)
    resistance = burn_values(gdf, "resistance", g, fill=cfg["grid"]["fill_resistance"], dtype="float32",
                             barrier_min=barrier_min)
    utils.save_tif(classes, processed / "T1_class.tif", prof, nodata=0)
    utils.save_tif(resistance, processed / "T1_resistance.tif", prof)

    shares = pd.Series(classes.ravel()).value_counts().sort_index() * g["res"] ** 2 / 1e4
    shares = pd.DataFrame({"model_class": shares.index, "area_ha": shares.values.round(2)})
    shares["share_pct"] = (100 * shares["area_ha"] / shares["area_ha"].sum()).round(1)
    shares["resistance"] = shares["model_class"].map(cfg["resistance"])
    shares.to_csv(tables / "T1_class_shares.csv", index=False)
    print(shares.to_string(index=False))

    patches = source_patches(classes, gdf, cfg, g)
    utils.save_tif(patches, processed / "T1_patches.tif", prof, nodata=0)
    table = patch_table(patches, classes, g)
    table.to_csv(tables / "T1_patches.csv", index=False)
    print(f"   source patches: {len(table)}, total {table.area_ha.sum():.1f} ha, "
          f"median {table.area_ha.median():.1f} ha, largest {table.area_ha.max():.1f} ha")

    plot_map(classes, patches, g, maps / "T1_resistance.png")
