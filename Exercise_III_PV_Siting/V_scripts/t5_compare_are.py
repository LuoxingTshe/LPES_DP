"""Stage 5 – agreement with the ARE areas worth examining (Task 5) and the portfolio map of page 3.

Outputs (VI_outputs):
    tables/T5_agreement.csv          candidate area vs ARE areas, and the top 50 sites of each scenario vs ARE
    maps/T5_candidate_vs_are.png     canton map, four classes, zoom on the area of largest divergence
    maps/T5_candidate_vs_are.pdf
"""
import numpy as np
import pandas as pd
import pyogrio
import shapely
from shapely.geometry import shape
import rasterio.features
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LightSource
from matplotlib.patches import Patch, Rectangle
from matplotlib_scalebar.scalebar import ScaleBar

from V_scripts import utils

CELL_HA = 0.25
NODATA = -9999.0
CLASS_COLOURS = ["#1a9641", "#a6d96a", "#d7191c"]          # classes 1-3; class 4 = background
CLASS_NAMES = ["1  Inside ARE areas (agreement)",
               "2  Only our candidate area",
               "3  ARE area that we exclude",
               "4  Excluded by both (background)"]
LAKE_COLOUR = "#c6dbef"
SOURCES = ("Data: ARE (2025) Hinweiskarte prüfenswerte Gebiete; swisstopo swissTLM3D, "
           "swissBOUNDARIES3D, DHM; BFE solar irradiation 75°; federal inventories (BAFU, BLW, ARE). "
           "50 m grid, CH1903+/LV95 (EPSG:2056).")

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7})


def extent_of(profile):
    t = profile["transform"]
    return [t.c, t.c + profile["width"] * t.a, t.f + profile["height"] * t.e, t.f]


def hillshade(cfg):
    dem, _ = utils.read_tif(cfg["paths"]["processed"] / "T1_dem.tif")
    dem = dem.astype("float64")
    dem[dem == NODATA] = np.nan
    filled = np.where(np.isnan(dem), np.nanmean(dem), dem)
    shade = LightSource(azdeg=315, altdeg=45).hillshade(filled, vert_exag=2, dx=50, dy=50)
    return shade


def canton_outline(canton, profile):
    """Canton boundary as a shapely geometry, polygonised from the canton raster."""
    shapes = rasterio.features.shapes(canton.astype("uint8"), mask=canton, transform=profile["transform"])
    polygons = [shape(geom) for geom, value in shapes if value == 1]
    return shapely.union_all(polygons)


def lakes(cfg):
    gdb = cfg["paths"]["raw"] / cfg["files"]["gdb"]
    return pyogrio.read_dataframe(gdb, layer="tlm_bodenbedeckung", where="OBJEKTART = 10", force_2d=True)


def draw_background(ax, shade, canton, outline, lake_gdf, profile):
    shown = np.ma.masked_where(~canton, shade)
    ax.imshow(shown, cmap="Greys_r", vmin=-0.3, vmax=1.3, extent=extent_of(profile), interpolation="bilinear")
    lake_gdf.plot(ax=ax, color=LAKE_COLOUR, linewidth=0)
    boundary = shapely.boundary(outline)
    for line in getattr(boundary, "geoms", [boundary]):
        x, y = line.xy
        ax.plot(x, y, color="#333333", linewidth=0.6)


def draw_classes(ax, vs_are, profile):
    shown = np.ma.masked_where((vs_are < 1) | (vs_are > 3), vs_are)
    ax.imshow(shown, cmap=ListedColormap(CLASS_COLOURS), vmin=0.5, vmax=3.5, extent=extent_of(profile),
              interpolation="nearest")


def north_arrow(ax, x, y, size=0.06):
    ax.annotate("N", xy=(x, y), xytext=(x, y - size), xycoords="axes fraction", textcoords="axes fraction",
                ha="center", va="top", fontsize=8, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1))


def agreement_table(candidate, are, canton, cfg):
    n_cand = int(candidate.sum())
    are_in = canton & are
    n_are = int(are_in.sum())
    rows = [
        {"item": "candidate area inside ARE areas", "ha": np.sum(candidate & are_in) * CELL_HA,
         "pct": 100.0 * np.sum(candidate & are_in) / n_cand, "of": "candidate area"},
        {"item": "ARE areas that we exclude", "ha": np.sum(~candidate & are_in) * CELL_HA,
         "pct": 100.0 * np.sum(~candidate & are_in) / n_are, "of": "ARE areas"},
    ]
    for key in cfg["scenarios"]:
        sites, _ = utils.read_tif(cfg["paths"]["processed"] / ("T4_sites_" + key + ".tif"))
        in_site = sites > 0
        rows.append({"item": "top 50 sites " + key + " inside ARE areas",
                     "ha": np.sum(in_site & are_in) * CELL_HA,
                     "pct": 100.0 * np.sum(in_site & are_in) / in_site.sum(), "of": "site area"})
        # sites with at least half of their area inside the ARE areas
        ranks = np.unique(sites[in_site])
        share = [np.mean(are_in[sites == r]) for r in ranks]
        rows.append({"item": "top 50 sites " + key + " with >= 50 % inside ARE", "ha": np.nan,
                     "pct": 100.0 * np.mean(np.array(share) >= 0.5), "of": "sites (count share)"})
    return pd.DataFrame(rows).round(2)


def portfolio_map(vs_are, canton, profile, cfg):
    p = cfg["portfolio"]
    shade = hillshade(cfg)
    outline = canton_outline(canton, profile)
    lake_gdf = lakes(cfg)

    fig = plt.figure(figsize=(6.89, 5.09))
    ax = fig.add_axes([0.0, 0.02, 0.66, 0.96])
    draw_background(ax, shade, canton, outline, lake_gdf, profile)
    draw_classes(ax, vs_are, profile)
    xmin, ymin, xmax, ymax = outline.bounds
    ax.set_xlim(xmin - 1000, xmax + 1000)
    ax.set_ylim(ymin - 1000, ymax + 1000)
    cx, cy = p["zoom_centre"]
    half = p["zoom_size_m"] / 2
    ax.add_patch(Rectangle((cx - half, cy - half), 2 * half, 2 * half, fill=False, edgecolor="black", lw=1))
    ax.text(cx + half + 1500, cy, p["zoom_name"], fontsize=7, va="center", fontweight="bold")
    ax.add_artist(ScaleBar(1, "m", location="lower left", length_fraction=0.25, box_alpha=0, font_properties={"size": 7}))
    north_arrow(ax, 0.06, 0.97)
    ax.set_axis_off()

    zoom = fig.add_axes([0.685, 0.545, 0.30, 0.41])
    draw_background(zoom, shade, canton, outline, lake_gdf, profile)
    draw_classes(zoom, vs_are, profile)
    zoom.set_xlim(cx - half, cx + half)
    zoom.set_ylim(cy - half, cy + half)
    zoom.set_xticks([])
    zoom.set_yticks([])
    zoom.set_title("Zoom: " + p["zoom_name"], fontsize=7, loc="left")
    zoom.add_artist(ScaleBar(1, "m", location="lower left", length_fraction=0.3, box_alpha=0.6, font_properties={"size": 6}))

    legend_ax = fig.add_axes([0.685, 0.13, 0.31, 0.38])
    legend_ax.set_axis_off()
    handles = [Patch(facecolor=c, edgecolor="none") for c in CLASS_COLOURS]
    handles.append(Patch(facecolor="#d9d9d9", edgecolor="#999999"))
    handles.append(Patch(facecolor=LAKE_COLOUR, edgecolor="none"))
    names = CLASS_NAMES + ["Lakes"]
    legend_ax.legend(handles, names, loc="upper left", frameon=False, fontsize=6.5, handlelength=1.4,
                     title="Candidate area vs. ARE areas\nworth examining", title_fontsize=7,
                     alignment="left")
    fig.text(0.685, 0.03, SOURCES, fontsize=5, wrap=True, va="bottom", ha="left", color="#444444")

    for ext in ["png", "pdf"]:
        fig.savefig(cfg["paths"]["maps"] / ("T5_candidate_vs_are." + ext), dpi=300)
    plt.close(fig)


def run(cfg):
    processed = cfg["paths"]["processed"]
    canton_raw, profile = utils.read_tif(processed / "T1_canton.tif")
    canton = canton_raw == 1
    candidate_raw, _ = utils.read_tif(processed / "T2_candidate.tif")
    candidate = candidate_raw == 1
    are_raw, _ = utils.read_tif(processed / "T1_are_pruefenswerte_gebiete.tif")
    are = are_raw == 1
    vs_are, _ = utils.read_tif(processed / "T2_vs_are.tif")

    table = agreement_table(candidate, are, canton, cfg)
    table.to_csv(cfg["paths"]["tables"] / "T5_agreement.csv", index=False)
    print(table.to_string(index=False))
    portfolio_map(vs_are, canton, profile, cfg)
    print("  map: T5_candidate_vs_are.png / .pdf")
