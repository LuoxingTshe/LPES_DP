"""Task 5 – portfolio figures (forest change map, odds-ratio plot) and the numbers for the infographic chain."""
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LightSource
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib_scalebar.scalebar import ScaleBar
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

from V_scripts import t1_grid, t2_metrics

# change_AB.tif: stable non-forest / stable forest / gain / loss
GAIN_COLOUR = "#2c7bb6"
LOSS_COLOUR = "#d7191c"
FOREST_COLOUR = "#7fae6b"
LAKE_COLOUR = "#bcd9ee"
REGION_COLOUR = "#7b3294"
SETTLEMENT_COLOUR = "#4d4d4d"
LABEL_OFFSETS = {"Mittelland (BE part)": (6000, 18000)}

SOURCES = ("Data: FSO Arealstatistik (AS85, AS18); FOEN biogeographical regions; swisstopo "
           "swissBOUNDARIES3D, swissTLMRegio, DHM25. CRS: CH1903+/LV95 (EPSG:2056).")

# readable predictor names for the odds-ratio plot
LABELS = {
    "settl_chg": "Settlement change",
    "access_road": "Road accessibility",
    "elev": "Elevation",
    "patch_size": "Patch size",
    "pop_500m": "Population",
    "dist_edge": "Distance to forest edge",
    "forest_share": "Forest share",
    "slope": "Slope",
    "tpi": "Topographic position",
    "tri": "Terrain ruggedness",
    "dist_water": "Distance to water",
    "dist_bauzone": "Distance to building zone",
    "dist_mainroad": "Distance to main road",
}
REGION_TITLES = {"Mittelland": "Mittelland – forest loss", "Alpennordflanke": "N. Alpine flank – forest gain"}
TICKS = {"Mittelland": [0.5, 0.75, 1, 1.5, 2], "Alpennordflanke": [0.01, 0.1, 0.5, 1, 2]}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})


def raster_extent(array, transform):
    """imshow extent (left, right, bottom, top) in map coordinates, so vector layers overlay directly."""
    nrow, ncol = array.shape
    left = transform.c
    top = transform.f
    right = left + ncol * transform.a
    bottom = top + nrow * transform.e          # e is negative
    return (left, right, bottom, top)


def north_arrow(ax, x, y, size=9):
    """North arrow at axes position (x, y); LV95 grid north ≈ true north in Switzerland."""
    ax.annotate("N", xy=(x, y), xytext=(x, y - 0.07), xycoords="axes fraction",
                ha="center", va="center", fontsize=size, fontweight="bold",
                arrowprops={"facecolor": "black", "edgecolor": "black", "width": 2.5, "headwidth": 7, "headlength": 7})


def hillshade(cfg, geometry):
    """Hillshade of the 100 m DEM (cached by Task 4), clipped to the canton; NaN outside."""
    path = cfg["paths"]["processed"] / "dem_elev.tif"
    elev, transform = t2_metrics.clip_to_unit(path, geometry, np.nan)
    light = LightSource(azdeg=315, altdeg=45)
    shade = light.hillshade(np.nan_to_num(elev, nan=np.nanmean(elev)), vert_exag=2, dx=100, dy=100)
    shade[np.isnan(elev)] = np.nan
    return shade, transform


def survey_years(cfg):
    """Mean survey years of the canton for time A and B (from Task 1), rounded to whole years."""
    years = pd.read_csv(cfg["paths"]["tables"] / "T1_forest_summary.csv", index_col="unit")
    year_a = int(round(years.loc["canton", "mean_year_A"]))
    year_b = int(round(years.loc["canton", "mean_year_B"]))
    return year_a, year_b


def read_window(path, bounds):
    """Read the part of a raster inside bounds (xmin, ymin, xmax, ymax); return (array, transform)."""
    with rasterio.open(path) as src:
        window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        array = src.read(1, window=window)
        transform = src.window_transform(window)
    return array, transform


def gain_loss_layer(change):
    """RGBA image with only forest gain (blue) and loss (red); everything else transparent."""
    rgba = np.zeros(change.shape + (4,))
    for value, colour in [(2, GAIN_COLOUR), (3, LOSS_COLOUR)]:
        rgb = matplotlib.colors.to_rgb(colour)
        rgba[change == value] = (rgb[0], rgb[1], rgb[2], 1.0)
    return rgba


def shade_of(elev):
    """Hillshade of a 100 m elevation array; NaN stays NaN."""
    light = LightSource(azdeg=315, altdeg=45)
    shade = light.hillshade(np.nan_to_num(elev, nan=np.nanmean(elev)), vert_exag=2, dx=100, dy=100)
    shade[np.isnan(elev)] = np.nan
    return shade


def style_map_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)


def change_map(cfg, width=5.4, height=5.3):
    """
    Forest gain and loss between the two survey years: canton overview plus zooms on the two municipalities.
    Overview: gain and loss as small enlarged squares (single 1 ha cells would vanish at this scale).
    Zooms: true 100 m cells. Background: hillshade of the 100 m DEM and lakes from swissTLMRegio.
    """
    processed = cfg["paths"]["processed"]
    nodata = cfg["nodata"]
    year_a, year_b = survey_years(cfg)
    units = gpd.read_file(processed / "units.geojson")
    canton = units[units["scale"] == "canton"]
    regions = units[units["scale"] == "region"]
    municipalities = units[units["scale"] == "municipality"]
    stats = pd.read_csv(cfg["paths"]["tables"] / "T4_forest_change.csv", index_col="unit")
    geometry = canton.geometry.iloc[0]

    lakes = gpd.read_file(cfg["paths"]["raw"] / cfg["files"]["tlmregio"], layer="TLMRegio_Lake",
                          bbox=tuple(canton.total_bounds))
    lakes["geometry"] = lakes.geometry.force_2d()
    lakes = lakes.set_crs(t1_grid.CRS, allow_override=True)


    fig = plt.figure(figsize=(width, height))
    fig.suptitle("Forest gain and loss, " + str(year_a) + "–" + str(year_b), x=0.01, y=0.995,
                 ha="left", fontsize=9, fontweight="bold")

    # ---- overview of the canton
    ax = fig.add_axes([0.01, 0.40, 0.585, 0.525])
    elev, elev_transform = t2_metrics.clip_to_unit(processed / "dem_elev.tif", geometry, np.nan)
    ax.imshow(shade_of(elev), cmap="Greys_r", vmin=0, vmax=1.15, extent=raster_extent(elev, elev_transform),
              interpolation="bilinear", alpha=0.6)
    gpd.clip(lakes, canton).plot(ax=ax, color=LAKE_COLOUR, linewidth=0)
    change, transform = t2_metrics.clip_to_unit(processed / "change_AB.tif", geometry, nodata)
    for value, colour in [(2, GAIN_COLOUR), (3, LOSS_COLOUR)]:
        rows, cols = np.nonzero(change == value)
        xs = transform.c + (cols + 0.5) * transform.a
        ys = transform.f + (rows + 0.5) * transform.e
        ax.scatter(xs, ys, s=0.25, marker="s", color=colour, linewidths=0, rasterized=True)
    regions.boundary.plot(ax=ax, color=REGION_COLOUR, linewidth=0.7)
    canton.boundary.plot(ax=ax, color="black", linewidth=0.8)
    for i in range(len(regions)):
        name = regions["unit"].iloc[i]
        point = regions.geometry.iloc[i].representative_point()
        dx, dy = LABEL_OFFSETS.get(name, (0, 0))      # keep labels clear of the zoom boxes
        label = name.replace(" (BE part)", "").replace("Alpennordflanke", "N. Alpine flank")
        label = label + "\n" + format(stats.loc[name, "net_pct"], "+.1f").replace("-", "\u2212") + " %"
        ax.text(point.x + dx, point.y + dy, label, ha="center", va="center", fontsize=5.5, color=REGION_COLOUR,
                fontweight="bold", bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0.8})
    zooms = []
    for i in range(len(municipalities)):
        x0, y0, x1, y1 = municipalities.geometry.iloc[i].bounds
        pad = 1000
        box = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        zooms.append((municipalities.iloc[[i]], box))
        ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False,
                               edgecolor="black", linewidth=0.8))
        ax.text(box[2] + 1200, box[3], municipalities["unit"].iloc[i].split(" (")[0], fontsize=5.5,
                va="top", ha="left", bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0.6})
    ax.set_xlim(geometry.bounds[0] - 1500, geometry.bounds[2] + 1500)
    ax.set_ylim(geometry.bounds[1] - 1500, geometry.bounds[3] + 1500)
    ax.set_aspect("equal")
    ax.add_artist(ScaleBar(1, units="m", location="lower right", length_fraction=0.25, box_alpha=0.8,
                           font_properties={"size": 5.5}))
    north_arrow(ax, 0.93, 0.97, size=7)
    ax.set_title("Canton of Bern (overview, symbols enlarged)", fontsize=6.5, loc="left")
    style_map_axes(ax)

    # ---- zooms: Bern below the overview, Lauterbrunnen to the right
    positions = {"Bern (urban)": [0.01, 0.03, 0.585, 0.315], "Lauterbrunnen (rural)": [0.62, 0.53, 0.37, 0.415]}
    titles = {"Bern (urban)": "Bern (urban)", "Lauterbrunnen (rural)": "Lauterbrunnen (alpine)"}
    for unit, box in zooms:
        name = unit["unit"].iloc[0]
        zax = fig.add_axes(positions[name])
        elev, elev_transform = read_window(processed / "dem_elev.tif", box)
        zax.imshow(shade_of(elev.astype(float)), cmap="Greys_r", vmin=0, vmax=1.15,
                   extent=raster_extent(elev, elev_transform), interpolation="bilinear", alpha=0.6)
        lakes.cx[box[0]:box[2], box[1]:box[3]].plot(ax=zax, color=LAKE_COLOUR, linewidth=0)
        # driver layer: settlement growth (strongest driver of forest loss in the Mittelland model)
        lulc_a, ltransform = read_window(processed / "lulc_A.tif", box)
        lulc_b, _ = read_window(processed / "lulc_B.tif", box)
        growth = np.logical_not(np.isin(lulc_a, cfg["settlement_codes"])) & np.isin(lulc_b, cfg["settlement_codes"])
        settle = np.zeros(growth.shape + (4,))
        rgb = matplotlib.colors.to_rgb(SETTLEMENT_COLOUR)
        settle[growth] = (rgb[0], rgb[1], rgb[2], 0.85)
        zax.imshow(settle, extent=raster_extent(lulc_a, ltransform), interpolation="nearest")
        zchange, ztransform = read_window(processed / "change_AB.tif", box)
        zax.imshow(gain_loss_layer(zchange), extent=raster_extent(zchange, ztransform), interpolation="nearest")
        unit.boundary.plot(ax=zax, color="#222222", linewidth=0.8, linestyle="--")
        zax.set_xlim(box[0], box[2])
        zax.set_ylim(box[1], box[3])
        zax.set_aspect("equal")
        zax.add_artist(ScaleBar(1, units="m", location="lower right", length_fraction=0.3, box_alpha=0.8,
                                font_properties={"size": 5.5}))
        gain = int(stats.loc[name, "gross_gain_ha"])
        loss = int(stats.loc[name, "gross_loss_ha"])
        zax.set_title(titles[name] + ": +" + str(gain) + " ha / \u2212" + str(loss) + " ha",
                      fontsize=6.5, loc="left")
        style_map_axes(zax)

    # ---- legend and sources in the lower right
    canton_row = stats.loc[canton["unit"].iloc[0]]
    handles = [
        Patch(facecolor=GAIN_COLOUR, label="Forest gain (" + format(int(canton_row["gross_gain_ha"]), ",") + " ha)"),
        Patch(facecolor=LOSS_COLOUR, label="Forest loss (" + format(int(canton_row["gross_loss_ha"]), ",") + " ha)"),
        Patch(facecolor=SETTLEMENT_COLOUR, alpha=0.85, label="Settlement growth (driver of loss)*"),
        Patch(facecolor=LAKE_COLOUR, label="Lakes"),
        Line2D([0], [0], color=REGION_COLOUR, linewidth=0.8, label="Biogeographical region"),
        Line2D([0], [0], color="#222222", linewidth=0.8, linestyle="--", label="Study municipality"),
        Line2D([0], [0], color="black", linewidth=0.8, label="Canton of Bern"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.615, 0.475), fontsize=5.2, frameon=False,
               title=str(year_a) + " → " + str(year_b) + ", 1 cell = 1 ha;\ncanton totals in brackets; * zooms only",
               title_fontsize=5.8, alignment="left", handlelength=1.5)
    sources = ("Data: FSO Arealstatistik (mean survey years in Bern " + str(year_a) + " and " + str(year_b) +
               "); FOEN biogeographical regions; swisstopo swissBOUNDARIES3D, swissTLMRegio, DHM25. "
               "CRS: CH1903+/LV95 (EPSG:2056).")
    fig.text(0.62, 0.035, sources, fontsize=4.6, color="#555555", ha="left", va="bottom", wrap=True)

    maps = cfg["paths"]["maps"]
    fig.savefig(maps / "T5_forest_change.png", dpi=300)
    fig.savefig(maps / "T5_forest_change.pdf")
    plt.close(fig)


def odds_ratio_plot(cfg, width=6.05, height=2.45):
    """Odds ratios per 1 SD with 95 % CI for both regional models, side by side, sized for the portfolio frame."""
    coef = pd.read_csv(cfg["paths"]["tables"] / "T4_coefficients.csv")
    coef = coef[coef["variable"] != "const"]
    regions = list(coef["region"].unique())

    fig, axes = plt.subplots(1, len(regions), figsize=(width, height))
    for k in range(len(regions)):
        ax = axes[k]
        part = coef[coef["region"] == regions[k]].sort_values("odds_ratio")
        colour = LOSS_COLOUR
        if part["model"].iloc[0] == "gain":
            colour = GAIN_COLOUR
        y = np.arange(len(part))
        ax.errorbar(part["odds_ratio"], y,
                    xerr=[part["odds_ratio"] - part["or_low"], part["or_high"] - part["odds_ratio"]],
                    fmt="o", color=colour, markersize=3.5, capsize=2, elinewidth=1)
        ax.axvline(1.0, color="#888888", linestyle="--", linewidth=0.7)
        ax.set_xscale("log")
        labels = []
        for v in part["variable"]:
            labels.append(LABELS.get(v, v))
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7)
        for j in range(len(part)):
            ax.text(part["or_high"].iloc[j] * 1.15, y[j], format(part["odds_ratio"].iloc[j], ".2f"),
                    va="center", fontsize=6, color="#333333")
        low = part["or_low"].min()
        high = part["or_high"].max()
        ax.set_xlim(min(low, 1.0) / 1.4, max(high, 1.0) * 1.9)
        ticks = TICKS.get(regions[k], [0.5, 1, 2])
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([format(v, "g") for v in ticks]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_xlabel("Odds ratio per 1 SD (95 % CI, log scale)", fontsize=6.5)
        ax.set_title(REGION_TITLES.get(regions[k], regions[k]), fontsize=8, color=colour)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(cfg["paths"]["figures"] / "T4_odds_ratios.png", dpi=300)
    fig.savefig(cfg["paths"]["figures"] / "T4_odds_ratios.pdf")
    plt.close(fig)


def infographic_numbers(cfg):
    """meff change (CBC) -> edge share and edge/interior ratio -> strongest predictor, one row per unit."""
    tables = cfg["paths"]["tables"]
    t2 = pd.read_csv(tables / "T2_change.csv", index_col="unit")
    t3 = pd.read_csv(tables / "T3_outlook.csv", index_col="unit")
    coef = pd.read_csv(tables / "T4_coefficients.csv")
    coef = coef[coef["variable"] != "const"]

    rows = []
    for unit_name in t2.index:
        row = {
            "unit": unit_name,
            "meff_cbc_A_km2": t2.loc[unit_name, "meff_forest_cbc_km2_A"],
            "meff_cbc_B_km2": t2.loc[unit_name, "meff_forest_cbc_km2_B"],
            "meff_chg_pct": t2.loc[unit_name, "meff_forest_cbc_km2_chg_pct"],
            "edge_share_A_pct": t3.loc[unit_name, "edge_share_pct_A"],
            "edge_share_B_pct": t3.loc[unit_name, "edge_share_pct_B"],
            "ratio_A": t3.loc[unit_name, "ratio_A"],
            "ratio_B": t3.loc[unit_name, "ratio_B"],
            "ratio_future": t3.loc[unit_name, "ratio_future"],
            "key_driver": "",
            "key_driver_or": np.nan,
        }
        key = unit_name.split(" ")[0]          # only the two modelled regions have a driver
        part = coef[coef["region"] == key]
        if len(part) > 0:
            strongest = part.loc[part["coef_per_sd"].abs().idxmax()]
            row["key_driver"] = strongest["variable"] + " (forest " + strongest["model"] + ")"
            row["key_driver_or"] = strongest["odds_ratio"]
        rows.append(row)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(tables / "T5_infographic_numbers.csv", index=False)
    return table


def run(cfg):
    change_map(cfg)
    odds_ratio_plot(cfg)
    table = infographic_numbers(cfg)
    print(table.to_string(index=False))
    print("  Task 5 done. Map in VI_outputs/maps/, odds-ratio plot in VI_outputs/figures/")
