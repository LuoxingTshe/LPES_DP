"""Stage 8 – Task 3: build the BGI scenario "courtyard de-sealing" and its LULC raster.

Design rules (DECISIONS.md 7g):
  * candidates: paved yards ("uebrige befestigte") >= min_area inside the Wohnviertel whose perimeter touches
    roads/sidewalks for less than max_street_contact (= inner courtyards, not street-facing yards or parking)
  * every courtyard: U-shaped tree band of band_m along the east, west and north edges (south edge left open
    for winter sun – it lies in the shadow of the southern building anyway); the rest becomes lawn/garden
  * courtyards >= large_area: plus a diagonal tree strip of strip_m along the main walking line:
    between the two entrances farthest apart; one entrance -> to the farthest point of the courtyard;
    no entrance visible in the data -> along the long axis of the minimum rotated rectangle
  * entrances = parts of the courtyard boundary touching roads/sidewalks (merged within opening_merge_m)
Only cells that are "other paved" (lucode 3) in the current LULC are changed.

Outputs:
    IV_data_processed/T3_<name>_design.gpkg          courtyards, tree band/strip and lawn polygons, entrances
    IV_data_processed/T3_<name>_lulc_2m_BS.tif       scenario LULC (same grid as the current LULC)
    VI_outputs/tables/T3_<name>_courtyards.csv       one row per courtyard
    VI_outputs/tables/T3_<name>_change.csv           converted area by class
    VI_outputs/maps/T3_<name>_design.png             design preview
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
import rasterio
from rasterio.features import rasterize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from V_scripts import utils, plotting
from V_scripts.t3_site_map import GROUPS, group_of

STREET_CLASSES = ["befestigt.Strasse_Weg", "befestigt.Trottoir", "befestigt.Verkehrsinsel"]


def entrances(courtyard, street_zone, merge_m):
    """Midpoints of the boundary parts touching the street zone, merged when closer than merge_m."""
    contact = courtyard.boundary.intersection(street_zone)
    if contact.is_empty:
        return []
    merged = unary_union(contact.buffer(merge_m / 2))
    pieces = list(getattr(merged, "geoms", [merged]))
    points = []
    for piece in pieces:
        seg = contact.intersection(piece)
        if seg.length >= 2:
            points.append(seg.interpolate(0.5, normalized=True) if seg.geom_type == "LineString"
                          else seg.centroid)
    return points


def walking_line(courtyard, points):
    """Main walking line through the courtyard (circulation-driven)."""
    if len(points) >= 2:
        best = max(((a, b) for i, a in enumerate(points) for b in points[i + 1:]), key=lambda ab: ab[0].distance(ab[1]))
        return LineString(best), "two entrances"
    coords = list(courtyard.exterior.coords)
    if len(points) == 1:
        far = max(coords, key=lambda c: points[0].distance(Point(c)))
        return LineString([points[0], Point(far)]), "entrance to far corner"
    rect = courtyard.minimum_rotated_rectangle
    rc = list(rect.exterior.coords)[:4]
    return LineString([rc[0], rc[2]]), "long diagonal (no entrance in data)"


def courtyard_width(courtyard):
    """Width = diameter of the largest inscribed circle (robust for L-shaped and elongated yards)."""
    return 2 * shapely.maximum_inscribed_circle(courtyard, 0.5).length


def design_courtyard(courtyard, points, sc):
    width = courtyard_width(courtyard)
    band_w = sc["band_narrow_m"] if width < sc["narrow_width_m"] else sc["band_m"]
    band_all = courtyard.difference(courtyard.buffer(-band_w))
    south_zone = courtyard.difference(translate(courtyard, yoff=band_w))   # within band_w of the south edge
    band = band_all.difference(south_zone)
    trees = band
    mode = "U-band"
    if courtyard.area >= sc["large_area_m2"]:
        line, mode_line = walking_line(courtyard, points)
        strip = line.buffer(sc["strip_m"] / 2, cap_style="flat").intersection(courtyard)
        trees = unary_union([band, strip])
        mode = "U-band + strip (" + mode_line + ")"
    else:
        line = None
    lawn = courtyard.difference(trees)
    return trees, lawn, line, mode, width, band_w


def run(cfg):
    sc = cfg["scenario"]
    out = cfg["paths"]["processed"]
    wv = gpd.read_file(cfg["paths"]["raw"] / cfg["files"]["wohnviertel"]).to_crs("EPSG:2056")
    site = wv[wv["wov_id"] == sc["wov_id"]]
    site_geom = site.union_all()
    b = site.total_bounds
    bbox = (b[0] - 60, b[1] - 60, b[2] + 60, b[3] + 60)

    lc = gpd.read_file(cfg["paths"]["raw"] / cfg["files"]["landcover"], bbox=bbox, on_invalid="fix")
    lc["geometry"] = lc.geometry.make_valid()
    street_zone = lc[lc["landcover"].isin(STREET_CLASSES)].union_all().buffer(1.0)

    cand = lc[lc["landcover"] == sc["candidate_class"]].copy()
    cand = cand[cand.representative_point().within(site_geom) & (cand.area >= sc["min_area_m2"])]
    rows, trees_geoms, lawn_geoms, lines, entr = [], [], [], [], []
    for idx, r in cand.reset_index(drop=True).iterrows():
        g = r.geometry
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda p: p.area)
        street_share = g.boundary.intersection(street_zone).length / g.boundary.length
        selected = street_share < sc["max_street_contact"]
        row = {"id": idx + 1, "area_m2": round(g.area), "street_contact": round(street_share, 2),
               "selected": selected}
        if selected:
            pts = entrances(g, street_zone, sc["opening_merge_m"])
            trees, lawn, line, mode, width, band_w = design_courtyard(g, pts, sc)
            row.update(width_m=round(width, 1), band_m=band_w, n_entrances=len(pts), design=mode,
                       tree_m2=round(trees.area), lawn_m2=round(lawn.area))
            trees_geoms.append(trees)
            lawn_geoms.append(lawn)
            entr += pts
            if line is not None:
                lines.append(line)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("area_m2", ascending=False)
    table.to_csv(cfg["paths"]["tables"] / ("T3_" + sc["name"] + "_courtyards.csv"), index=False)
    sel = table[table["selected"]]
    print("  candidates:", len(table), "| selected courtyards:", len(sel), "| large (strip):",
          int((sel["area_m2"] >= sc["large_area_m2"]).sum()))
    print("  selected area:", round(sel["area_m2"].sum() / 1e4, 2), "ha -> trees",
          round(sel["tree_m2"].sum() / 1e4, 2), "ha, lawn", round(sel["lawn_m2"].sum() / 1e4, 2), "ha")
    print(sel["design"].value_counts().to_string())
    print("  narrow courtyards (", sc["band_narrow_m"], "m band):", int((sel["band_m"] == sc["band_narrow_m"]).sum()),
          "| wide (", sc["band_m"], "m band):", int((sel["band_m"] == sc["band_m"]).sum()))

    crs = "EPSG:2056"
    design = gpd.GeoDataFrame(
        {"part": ["tree"] * len(trees_geoms) + ["lawn"] * len(lawn_geoms)},
        geometry=trees_geoms + lawn_geoms, crs=crs)
    design = design[~design.geometry.is_empty]
    utils.save_vector(design, out / ("T3_" + sc["name"] + "_design.gpkg"))

    # scenario raster: burn lawn, then trees, only where the current cell is "other paved" (3)
    with rasterio.open(out / "T1_lulc_current_2m_BS.tif") as src:
        lulc = src.read(1)
        profile = src.profile
        transform = src.transform
    shapes = [(g, sc["lawn_lucode"]) for g in lawn_geoms if not g.is_empty] + \
             [(g, sc["tree_lucode"]) for g in trees_geoms if not g.is_empty]
    burn = rasterize(shapes, out_shape=lulc.shape, transform=transform, fill=0, dtype="uint8")
    scenario = lulc.copy()
    change = (burn > 0) & (lulc == 3)
    scenario[change] = burn[change]
    scen_path = out / ("T3_" + sc["name"] + "_lulc_2m_BS.tif")
    unchanged = False
    if scen_path.exists():
        with rasterio.open(scen_path) as old:
            unchanged = old.shape == scenario.shape and np.array_equal(old.read(1), scenario)
    if unchanged:
        print("  scenario raster unchanged - not rewritten")
    else:
        utils.save_tif(scenario, scen_path, profile, nodata=cfg["nodata"])
    cell = cfg["res"] ** 2
    chg = pd.DataFrame({"from": ["other_paved", "other_paved"], "to": ["tree", "park_garden"],
                        "area_m2": [int(((scenario == 5) & change).sum() * cell),
                                    int(((scenario == 8) & change).sum() * cell)]})
    chg.to_csv(cfg["paths"]["tables"] / ("T3_" + sc["name"] + "_change.csv"), index=False)
    print(chg.to_string(index=False))

    # canopy cover in the Wohnviertel before / after
    site_mask = rasterize([(site_geom, 1)], out_shape=lulc.shape, transform=transform, fill=0, dtype="uint8") == 1
    for label, arr in [("current", lulc), ("scenario", scenario)]:
        valid = site_mask & (arr != cfg["nodata"])
        print("  tree cover in", site["wov_name"].iloc[0], label, ":",
              round(100 * np.count_nonzero(arr[valid] == 5) / np.count_nonzero(valid), 2), "%")

    # preview map
    fig, ax = plt.subplots(figsize=(11, 11))
    for gname, _, colour in GROUPS:
        part = lc[lc["landcover"].map(group_of) == gname]
        if len(part):
            part.plot(ax=ax, color=colour, edgecolor="none", alpha=0.45)
    gpd.GeoSeries(lawn_geoms, crs=crs).plot(ax=ax, color="#b9d99a", edgecolor="none")
    gpd.GeoSeries(trees_geoms, crs=crs).plot(ax=ax, color="#1b5e20", edgecolor="none")
    excluded = cand.reset_index(drop=True).loc[~table.sort_values("id")["selected"].to_numpy()]
    excluded.boundary.plot(ax=ax, color="#b8431a", linewidth=0.8, linestyle=":")
    if lines:
        gpd.GeoSeries(lines, crs=crs).plot(ax=ax, color="#eb6834", linewidth=0.8, linestyle="--")
    if entr:
        gpd.GeoSeries(entr, crs=crs).plot(ax=ax, color="#eb6834", markersize=14, marker="o")
    site.boundary.plot(ax=ax, color="#2c2c2a", linewidth=1.6, linestyle="--")
    ax.set_xlim(bbox[0], bbox[2])
    ax.set_ylim(bbox[1], bbox[3])
    handles = [Patch(color="#1b5e20", label="new trees: U-band on E/W/N edges (4 m; 2 m in courtyards < 12 m wide) and diagonal strip"),
               Patch(color="#b9d99a", label="de-sealed courtyard → lawn/garden"),
               Line2D([], [], color="#eb6834", marker="o", ls="--", label="entrance and walking line (strip axis)"),
               Patch(facecolor="none", edgecolor="#b8431a", ls=":", label="excluded paved yard (street-facing)"),
               Patch(facecolor="#9a9893", alpha=0.45, label="existing land cover (faded)")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
    plotting.add_map_furniture(ax, corner="lower right")
    plotting.add_note(ax, "Land cover: Amtliche Vermessung Basel-Stadt (Bodenbedeckung). LV95.")
    ax.set_title("Scenario " + sc["name"] + ": courtyard de-sealing in " + site["wov_name"].iloc[0],
                 loc="left", fontsize=12)
    ax.set_axis_off()
    fig.savefig(cfg["paths"]["maps"] / ("T3_" + sc["name"] + "_design.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
