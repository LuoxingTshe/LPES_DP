"""Stage 7 – close-up of the selected Wohnviertel for designing the BGI intervention (Task 3).

Shows the original AV land-cover classes (grouped), the priority hectares of Task 2 and the largest
paved courtyards/yards (candidates for de-sealing), numbered by size.

Outputs:
    VI_outputs/maps/T3_site_<name>.png
    VI_outputs/tables/T3_site_paved_candidates.csv    paved polygons >= min area, with id, area, centre
"""
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from V_scripts import plotting

# display groups of the original AV classes (prefix match, first match wins)
GROUPS = [
    ("building",          ["Gebaeude"],                                        "#9a9893"),
    ("road",              ["befestigt.Strasse_Weg", "befestigt.Verkehrsinsel"], "#5f5e5a"),
    ("sidewalk",          ["befestigt.Trottoir"],                              "#c9c7c0"),
    ("other paved (yards, courtyards, parking)", ["befestigt.uebrige", "befestigt.Bahn"], "#f2c48d"),
    ("garden",            ["humusiert.Gartenanlage.Gartenanlage", "humusiert.uebrige"], "#b9d99a"),
    ("park / playground / cemetery", ["humusiert.Gartenanlage"],               "#5fa83a"),
    ("tree",              ["humusiert.Baum", "bestockt"],                      "#1b5e20"),
    ("water",             ["Gewaesser", "befestigt.Wasserbecken"],             "#4fa3e0"),
]
WOV_ID = "17"           # Matthäus
BUFFER = 150            # m of context around the Wohnviertel
MIN_PAVED_M2 = 500      # candidate courtyards / yards


def group_of(landcover):
    for name, prefixes, _ in GROUPS:
        if any(landcover.startswith(p) for p in prefixes):
            return name
    return "other"


def run(cfg):
    wv = gpd.read_file(cfg["paths"]["raw"] / cfg["files"]["wohnviertel"]).to_crs("EPSG:2056")
    site = wv[wv["wov_id"] == WOV_ID]
    name = site["wov_name"].iloc[0]
    xmin, ymin, xmax, ymax = site.total_bounds
    bbox = (xmin - BUFFER, ymin - BUFFER, xmax + BUFFER, ymax + BUFFER)

    lc = gpd.read_file(cfg["paths"]["raw"] / cfg["files"]["landcover"], bbox=bbox, on_invalid="fix")
    lc["geometry"] = lc.geometry.make_valid()
    lc["group"] = lc["landcover"].map(group_of)

    paved = gpd.clip(lc[lc["group"].str.startswith("other paved")], site)
    paved = paved[paved.area >= MIN_PAVED_M2].copy()
    paved["area_m2"] = paved.area.round()
    paved = paved.sort_values("area_m2", ascending=False).reset_index(drop=True)
    paved["id"] = range(1, len(paved) + 1)
    pts = paved.geometry.representative_point()
    paved["x"] = pts.x.round()
    paved["y"] = pts.y.round()
    paved[["id", "landcover", "area_m2", "x", "y"]].to_csv(
        cfg["paths"]["tables"] / "T3_site_paved_candidates.csv", index=False)
    print("  paved polygons >=", MIN_PAVED_M2, "m2 in", name, ":", len(paved), "| total ha:",
          round(paved["area_m2"].sum() / 1e4, 2))

    hect = gpd.read_file(cfg["paths"]["processed"] / "T2_hectares_BS.gpkg", bbox=bbox)
    priority = hect[hect["biv_class"] == cfg["task3"]["priority_class"]]

    fig, ax = plt.subplots(figsize=(11, 11))
    for gname, _, colour in GROUPS:
        part = lc[lc["group"] == gname]
        if len(part):
            part.plot(ax=ax, color=colour, edgecolor="none")
    priority.boundary.plot(ax=ax, color="#7a1f5c", linewidth=1.1)
    paved.boundary.plot(ax=ax, color="#b8431a", linewidth=0.9)
    for _, r in paved.head(20).iterrows():
        ax.annotate(str(r["id"]), (r["x"], r["y"]), fontsize=7, ha="center", va="center", color="#2c2c2a",
                    bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="#b8431a", lw=0.6))
    site.boundary.plot(ax=ax, color="#2c2c2a", linewidth=1.6, linestyle="--")
    ax.set_xlim(bbox[0], bbox[2])
    ax.set_ylim(bbox[1], bbox[3])

    handles = [Patch(color=c, label=g) for g, _, c in GROUPS]
    handles += [Patch(facecolor="none", edgecolor="#7a1f5c", lw=1.1, label="priority hectare (Task 2)"),
                Patch(facecolor="none", edgecolor="#b8431a", lw=0.9,
                      label=f"paved yard ≥ {MIN_PAVED_M2} m², numbered by size (top 20)"),
                Patch(facecolor="none", edgecolor="#2c2c2a", ls="--", lw=1.4, label="Wohnviertel " + name)]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
    plotting.add_map_furniture(ax, corner="lower right")
    plotting.add_note(ax, "Land cover: Amtliche Vermessung Basel-Stadt (Bodenbedeckung). LV95.")
    ax.set_title("Site: " + name + " – current land cover (AV Basel-Stadt) and intervention candidates",
                 loc="left", fontsize=12)
    ax.set_axis_off()
    out = cfg["paths"]["maps"] / ("T3_site_" + name.replace("ä", "ae").replace(" ", "_") + ".png")
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", out.name)
