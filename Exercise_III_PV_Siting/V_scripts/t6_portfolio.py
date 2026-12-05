"""Stage 6 – area-of-interest maps (page 4) and the filled portfolio deck (pages 12-16).

The deck is the course template with its prompts replaced; every number is read from the result tables
of Stages 2-5, so a rerun after a change in cfg.yaml updates the slides. Items that need a decision
(recommended scenario) are left as visible "[open: ...]" markers until sites.recommended is set in cfg.yaml.

Outputs (VI_outputs/maps):
    T6_aoi_<scenario>.png        suitability and top 50 sites in the area of interest, same colour scale
    T6_aoi_locator.png           canton outline with the area of interest
Outputs (VI_outputs/tables):
    T6_aoi_sites.csv             criterion means of each scenario's sites inside the area of interest
Output (VII_portfolio):
    Portfolio_Exercise_3_filled.pptx   (the template is not changed)
"""
import copy
import numpy as np
import pandas as pd
import shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib_scalebar.scalebar import ScaleBar
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

from V_scripts import utils, t5_compare_are

NODATA = -9999.0
SUIT_RANGE = (0.30, 0.75)      # same colour scale for all scenario panels (about P2-P98 in the canton)
OPEN = "[open: recommended scenario]"
LANDSIMPLEX = "github.com/LuoxingTshe/landsimplex"


# ---------------------------------------------------------------- maps

def aoi_slices(profile, cfg):
    t = profile["transform"]
    cx, cy = cfg["portfolio"]["aoi_centre"]
    w, h = cfg["portfolio"]["aoi_size_m"]
    c0 = int(round((cx - w / 2 - t.c) / 50))
    r0 = int(round((t.f - (cy + h / 2)) / 50))
    return slice(r0, r0 + int(h / 50)), slice(c0, c0 + int(w / 50)), (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)


def read_float(name, cfg):
    array, _ = utils.read_tif(cfg["paths"]["processed"] / name)
    array = array.astype("float64")
    array[array == NODATA] = np.nan
    return array


def aoi_maps(canton, candidate, profile, cfg):
    rows, cols, box = aoi_slices(profile, cfg)
    shade = t5_compare_are.hillshade(cfg)[rows, cols]
    extent = [box[0], box[1], box[2], box[3]]
    xs = np.linspace(box[0] + 25, box[1] - 25, cols.stop - cols.start)
    ys = np.linspace(box[3] - 25, box[2] + 25, rows.stop - rows.start)
    lake_gdf = t5_compare_are.lakes(cfg)
    table = []
    for key, scenario in cfg["scenarios"].items():
        suit = read_float("T3_suit_" + key + ".tif", cfg)[rows, cols]
        sites, _ = utils.read_tif(cfg["paths"]["processed"] / ("T4_sites_" + key + ".tif"))
        sites = sites[rows, cols]
        fig = plt.figure(figsize=(3.72, 2.19))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(np.ma.masked_where(~canton[rows, cols], shade), cmap="Greys_r", vmin=-0.3, vmax=1.3,
                  extent=extent, interpolation="bilinear")
        lake_gdf.plot(ax=ax, color=t5_compare_are.LAKE_COLOUR, linewidth=0)
        shown = np.ma.masked_where(~candidate[rows, cols], suit)
        image = ax.imshow(shown, cmap="viridis", vmin=SUIT_RANGE[0], vmax=SUIT_RANGE[1], extent=extent,
                          interpolation="nearest", alpha=0.9)
        if (sites > 0).any():
            ax.contour(xs, ys, (sites > 0).astype(float), levels=[0.5], colors="#d7191c", linewidths=1.0)
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
        ax.set_axis_off()
        ax.text(0.015, 0.97, key + " · " + scenario["name"], transform=ax.transAxes, va="top", fontsize=7,
                fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        ax.add_artist(ScaleBar(1, "m", location="lower left", length_fraction=0.2, box_alpha=0.7,
                               font_properties={"size": 6}))
        cax = fig.add_axes([0.64, 0.10, 0.33, 0.035])
        bar = fig.colorbar(image, cax=cax, orientation="horizontal")
        bar.ax.tick_params(labelsize=5, length=2, pad=1)
        bar.ax.set_title("suitability · red outline = top 50 site", fontsize=5, pad=2)
        cax.patch.set_alpha(0)
        fig.savefig(cfg["paths"]["maps"] / ("T6_aoi_" + key + ".png"), dpi=300)
        plt.close(fig)

        inside = sites > 0
        row = {"scenario": key, "sites_in_aoi": len(np.unique(sites[inside])),
               "site_area_ha": inside.sum() * 0.25,
               "gwh_per_ha": float(np.nanmean(read_float("T1_yield_winter_gwh_ha.tif", cfg)[rows, cols][inside]))}
        for name in cfg["criteria"]:
            row[name] = float(np.nanmean(read_float("T3_" + name + ".tif", cfg)[rows, cols][inside]))
        table.append(row)
    table = pd.DataFrame(table).round(2)
    table.to_csv(cfg["paths"]["tables"] / "T6_aoi_sites.csv", index=False)
    return table


def locator(canton, profile, cfg):
    outline = t5_compare_are.canton_outline(canton, profile)
    _, _, box = aoi_slices(profile, cfg)
    fig = plt.figure(figsize=(1.9, 1.9))
    ax = fig.add_axes([0, 0, 1, 1])
    for poly in getattr(outline, "geoms", [outline]):
        x, y = poly.exterior.xy
        ax.fill(x, y, color="#eeeeee", edgecolor="#555555", linewidth=0.5)
    ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], facecolor="#d7191c",
                           edgecolor="#d7191c", lw=1))
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.savefig(cfg["paths"]["maps"] / "T6_aoi_locator.png", dpi=300, transparent=True)
    plt.close(fig)


# ---------------------------------------------------------------- deck helpers

def shape_named(slide, name):
    for shape in slide.shapes:
        if shape.name == name:
            return shape
    raise KeyError(name)


def remove_shape(shape):
    element = shape._element
    element.getparent().remove(element)


def fill_bullets(shape, items, size):
    """
    Replace the paragraphs of a text shape with (label, text) bullets. The first template paragraph is
    the model (bullet style, bold label run, normal text run); level-1 items are (None, text, 1).
    """
    body = shape.text_frame._txBody
    paragraphs = body.findall(qn("a:p"))
    model = paragraphs[0]
    model_l1 = None
    for p in paragraphs:
        ppr = p.find(qn("a:pPr"))
        if ppr is not None and ppr.get("lvl") == "1":
            model_l1 = p
            break
    for p in paragraphs:
        body.remove(p)
    for item in items:
        label, text = item[0], item[1]
        level = item[2] if len(item) > 2 else 0
        source = model_l1 if (level == 1 and model_l1 is not None) else model
        p = copy.deepcopy(source)
        runs = p.findall(qn("a:r"))
        for r in runs[1:]:
            p.remove(r)
        body.append(p)
        para = shape.text_frame.paragraphs[-1]
        run0 = para.runs[0]
        if label:
            run0.text = label
            run0.font.bold = True
            run0.font.size = Pt(size)
            run1 = para.add_run()
            run1.text = text
            run1.font.bold = False
            run1.font.size = Pt(size)
        else:
            run0.text = text
            run0.font.bold = False
            run0.font.size = Pt(size)


def set_cell(cell, text, size=10, bold=False):
    tf = cell.text_frame
    para = tf.paragraphs[0]
    for extra in tf.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    if para.runs:
        run = para.runs[0]
        for r in para.runs[1:]:
            r._r.getparent().remove(r._r)
    else:
        run = para.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = False                      # template example rows are grey italic
    run.font.color.rgb = RGBColor(0, 0, 0)


def ensure_rows(table, n_rows, model_row=1, before_last=True):
    """Add copies of a data row until the table has n_rows rows (inserted before the last row)."""
    tbl = table._tbl
    while len(table.rows) < n_rows:
        trs = tbl.findall(qn("a:tr"))
        new = copy.deepcopy(trs[model_row])
        if before_last:
            trs[-1].addprevious(new)
        else:
            trs[-1].addnext(new)


def fill_table(table, rows, size=10, header_size=10, row_height=0.4):
    for row in table.rows:
        row.height = Inches(row_height)        # minimum height; PowerPoint grows rows that need more
    for i, values in enumerate(rows):
        for j, value in enumerate(values):
            set_cell(table.cell(i, j), value, size=header_size if i == 0 else size, bold=(i == 0))


def add_box(slide, x, y, w, h, text, fill, size=9, bold_first=True, line="#7f7f7f", shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            anchor=MSO_ANCHOR.MIDDLE):
    box = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor.from_string(fill)
    box.line.color.rgb = RGBColor.from_string(line.strip("#"))
    box.line.width = Pt(0.75)
    box.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        box.adjustments[0] = 0.12
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    for i, line_text in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = PP_ALIGN.LEFT
        run = para.add_run()
        run.text = line_text
        run.font.size = Pt(size)
        run.font.bold = bold_first and i == 0
        run.font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)
    return box


def add_arrow(slide, x1, y1, x2, y2):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = RGBColor(0x7F, 0x7F, 0x7F)
    line.line.width = Pt(1.25)
    ln = line.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return line


def add_decision(slide, x, y, text):
    """Orange diamond with a short label: a key decision point."""
    d = slide.shapes.add_shape(MSO_SHAPE.DIAMOND, Inches(x), Inches(y), Inches(0.2), Inches(0.2))
    d.fill.solid()
    d.fill.fore_color.rgb = RGBColor(0xE0, 0x82, 0x14)
    d.line.fill.background()
    d.shadow.inherit = False
    label = slide.shapes.add_textbox(Inches(x + 0.24), Inches(y - 0.07), Inches(1.75), Inches(0.36))
    tf = label.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    run = tf.paragraphs[0].add_run()
    run.text = text
    run.font.size = Pt(8)
    run.font.italic = True
    run.font.color.rgb = RGBColor(0x9C, 0x52, 0x00)


# ---------------------------------------------------------------- slides

def slide1(slide, t):
    body = shape_named(slide, "Content Placeholder 2")
    body.width = Inches(4.75)
    fill_bullets(body, [
        ("Study area and planning objective: ",
         "Canton of Bern (5,982 km²). Find defensible priority areas for ground-mounted PV of national "
         "interest (≥ 5 GWh winter production) as the canton's own alternative to the ARE areas worth examining."),
        ("Workflow: ", "exclusion → 8 criteria in three themes → three weighting scenarios → 50 sites per "
                       "scenario → comparison with ARE (diagram, right)."),
        ("Key decisions (◆): ", "31 exclusion rules with thresholds and buffers; normalisation control "
                                "points; block weights after Salak et al. (2024); P90 threshold, D8 regions, 5 ha."),
        ("Reproducible: ", "one Python pipeline (rasterio, pyogrio, scipy); every threshold and weight in one "
                           "cfg.yaml, every choice in a decision log."),
    ], size=13)
    remove_shape(shape_named(slide, "Graphic 8"))

    x0, w = 5.85, 4.55
    data, task, energy, nature, society = "EDEDED", "DCE6F4", "F6DDBB", "D5E8CC", "E1DAEE"
    rows = [
        (1.50, 0.55, data, "Input data\ngeodatabase (31 vector, 7 raster layers) · BFE irradiation 75° · DEM"),
        (2.25, 0.45, task, "Harmonise\n50 m snap grid, EPSG:2056 · slope, aspect, winter yield per ha"),
        (2.90, 0.62, task, "Task 2 · Exclusion\n31 rules: not considered · no balancing · excluded in principle · "
                           "technically unsuitable → candidate area %s ha (%s %%)" % (t["cand_ha"], t["cand_pct"])),
    ]
    for y, h, fill, text in rows:
        add_box(slide, x0, y, w, h, text, fill, size=9)
    add_arrow(slide, x0 + w / 2, 2.05, x0 + w / 2, 2.25)
    add_arrow(slide, x0 + w / 2, 2.70, x0 + w / 2, 2.90)
    add_arrow(slide, x0 + w / 2, 3.52, x0 + w / 2, 3.72)

    # criteria grouped by theme
    add_box(slide, x0, 3.72, w, 0.95, "Task 3 · 8 criteria, normalised to 0–1 in the candidate area",
            task, size=9, anchor=MSO_ANCHOR.TOP)
    cw = (w - 0.2) / 3
    add_box(slide, x0 + 0.05, 4.00, cw, 0.6, "Energy & cost\nC1 yield · C2 grid\nC3 access · C8 ground", energy, size=8)
    add_box(slide, x0 + 0.10 + cw, 4.00, cw, 0.6, "Nature & landscape\nC4 protection\nC5 biodiv. · C6 wildness", nature, size=8)
    add_box(slide, x0 + 0.15 + 2 * cw, 4.00, cw, 0.6, "Society\nC7 social\nacceptance", society, size=8)
    add_arrow(slide, x0 + w / 2, 4.67, x0 + w / 2, 4.87)
    add_box(slide, x0, 4.87, w, 0.45, "Weighted sum × 3 scenarios\nA energy first (NRG) · B nature first (ESS) · "
                                      "C acceptance first (SOC)", task, size=9)
    add_arrow(slide, x0 + w / 2, 5.32, x0 + w / 2, 5.52)
    add_box(slide, x0, 5.52, w, 0.45, "Task 4 · Sites\n≥ P90 → D8 regions → ≥ 5 ha → mean score → top 50", task, size=9)
    add_arrow(slide, x0 + w / 2, 5.97, x0 + w / 2, 6.17)
    add_box(slide, x0, 6.17, w, 0.45, "Task 5 · Compare with ARE\nagreement map, shares of area and sites", task, size=9)

    xd = x0 + w + 0.12
    add_decision(slide, xd, 3.10, "thresholds, buffers, data proxies")
    add_decision(slide, xd, 4.10, "control points, direction")
    add_decision(slide, xd, 4.98, "block weights E / N / S")
    add_decision(slide, xd, 5.63, "P90, D8, 5 ha, mean")


def slide2(slide, t):
    excl = shape_named(slide, "Exclusion criteria table")
    excl.top = Inches(1.55)
    fill_table(excl.table, [
        ["Theme", "Exclusion criterion (data layer)", "Threshold / buffer"],
        ["Not considered (ARE 1.3)", "Building zones; inhabited hectares outside them* (bauzone, statpop)",
         "all; ≥ 10 residents per ha*"],
        ["", "Motorways, railways in service; leisure areas (tlm_strasse, tlm_eisenbahn, tlm_freizeitareal)",
         "cells crossed, no buffer*; tunnels ignored"],
        ["", "Forest incl. wooded pasture; water (tlm_bodenbedeckung, landw. Nutzungsflächen)",
         "forest + 30 m, lakes + 20 m (ARE 3.1.3/3.1.4)"],
        ["No balancing of interests", "Moors, moor landscapes, floodplains, amphibian sites, dry meadows, "
                                      "bird reserves, groundwater S1", "inventory area"],
        ["Excluded in principle", "Wildlife corridors, groundwater S2 / areas*, forest reserves, UNESCO cores, "
                                  "BLN, crop rotation areas (FFF); ISOS (points)", "inventory area; ISOS + 500 m"],
        ["Technically unsuitable (ARE Tab. 3)", "Slope; winter yield (DEM, BFE 75°); glacier, scree, boulders "
                                                "(TLM); road access", "> 40°; < 300 kWh/kWp or < 0.12 GWh/ha; "
                                                                      "> 3 km main and > 500 m minor road"],
    ], size=8, header_size=9)

    suit = shape_named(slide, "Suitability criteria table")
    suit.top = Inches(1.55)
    ensure_rows(suit.table, 10)
    w = t["weights"]

    def wstr(c):
        return " / ".join("%.2f" % w[k][c] for k in ["A", "B", "C"])

    fill_table(suit.table, [
        ["Suitability criterion (data layer)", "Direction / normalisation", "Weight A / B / C"],
        ["C1 Winter yield per ha (BFE 75°, DEM, ARE GCR)", "higher = better; linear 0.12 → 0, 1.0 GWh/ha → 1", wstr("C1_yield")],
        ["C2 Distance to substation* (grid_infrastructure)", "closer = better; linear 10 km → 0, 0 km → 1", wstr("C2_grid")],
        ["C3 Distance to main access road (tlm_strasse)", "closer = better; linear 3 km → 0, 0 km → 1", wstr("C3_access")],
        ["C8 Unfavourable ground (permafrost, tlm wetland, loose rock)", "present = 0, absent = 1", wstr("C8_ground")],
        ["C4 Federal protection interest (ARE Table 7 layers)", "none 1 · low 0.67 · medium 0.33 · high 0", wstr("C4_protection")],
        ["C5 Biodiversity* (biodiversity_index_sdm)", "lower = better; min–max P1–P99", wstr("C5_biodiversity")],
        ["C6 Wilderness* (wildnis_map, 4–20)", "lower = better (pre-impacted); 4 → 1, 20 → 0", wstr("C6_wildness")],
        ["C7 Social acceptance* (acceptance_map)", "higher = better; min–max P1–P99", wstr("C7_acceptance")],
        ["Sum", "blocks E / N / S: A .70/.15/.15 · B .35/.50/.15 · C .35/.15/.50", "1 / 1 / 1"],
    ], size=8, header_size=9)

    note = shape_named(slide, "Table note")
    note.top = Inches(6.05)
    note.height = Inches(0.6)
    tf = note.text_frame
    tf.word_wrap = True
    set_text(tf, "* = deviation from or addition to the ARE.  Not applied for lack of data: winter horizontal "
                 "irradiation < 250 kWh/m² (only 75° data), avalanche terrain (CAT), military areas, VAEW, river "
                 "space (FLOZ).  Weights: scenarios after Salak et al. (2024: NRG / ESS / SOC); order inside the energy "
                 "block after Al Garni & Awasthi (2017).", size=9)


def set_text(tf, text, size):
    para = tf.paragraphs[0]
    for extra in tf.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    runs = para.runs
    if runs:
        runs[0].text = text
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
        run = runs[0]
    else:
        run = para.add_run()
        run.text = text
    run.font.size = Pt(size)


def slide3(slide, t, cfg):
    placeholder = shape_named(slide, "Map placeholder")
    x, y, w, h = placeholder.left, placeholder.top, placeholder.width, placeholder.height
    remove_shape(placeholder)
    slide.shapes.add_picture(str(cfg["paths"]["maps"] / "T5_candidate_vs_are.png"), x, y, w, h)

    body = shape_named(slide, "Content Placeholder 2")
    body.height = Inches(2.0)
    fill_bullets(body, [
        ("Main reason: ", "our candidate area is larger (%s %% vs %s %% of the canton) because the ARE also drops "
                          "cells with a negative summed use interest and clusters below 6 GWh; we leave both to the "
                          "weighted suitability and the 5 ha site rule." % (t["cand_pct"], t["are_pct"])),
        ("%s %% of the ARE areas we exclude, " % t["are_excl_pct"],
         "mostly through the 30 m forest buffer (applied on vectors) and winter yield < 0.12 GWh/ha; "
         "most of these cells lie on the rims of ARE patches."),
    ], size=11)

    table = shape_named(slide, "Key figures table").table
    fill_table(table, [
        ["Key figure", "ha", "%"],
        ["Excluded area", t["excl_ha"], t["excl_pct"] + " of canton"],
        ["Remaining candidate area", t["cand_ha"], t["cand_pct"] + " of canton"],
        ["ARE areas worth examining", t["are_ha"], t["are_pct"] + " of canton"],
        t["final_row"],
    ], size=9, header_size=9)


def slide4(slide, t, aoi, cfg):
    body = shape_named(slide, "Content Placeholder 2")
    body.width = Inches(9.55)
    a = aoi.set_index("scenario")
    fill_bullets(body, [
        ("Area of interest – %s, %g × %g km: " % (cfg["portfolio"]["aoi_name"],
                                                    cfg["portfolio"]["aoi_size_m"][0] / 1000,
                                                    cfg["portfolio"]["aoi_size_m"][1] / 1000),
         "the window where top 50 sites of all three scenarios lie side by side (A %.0f ha, B %.0f ha, C %.0f ha): "
         "one valley, three answers." % (a.loc["A", "site_area_ha"], a.loc["B", "site_area_ha"], a.loc["C", "site_area_ha"])),
        ("Which weights: ", "A (yield weight 0.35) takes the sunny slopes: %.2f GWh/ha, but on farmland (protection "
                            "score %.2f). B (nature block 0.50) moves up to summer pastures with low biodiversity "
                            "sensitivity (protection %.2f, biodiversity %.2f). C (acceptance 0.50) stays on the valley "
                            "floor near the villages: acceptance %.2f, only %.2f GWh/ha, again on farmland."
         % (a.loc["A", "gwh_per_ha"], a.loc["A", "C4_protection"], a.loc["B", "C4_protection"],
            a.loc["B", "C5_biodiversity"], a.loc["C", "C7_acceptance"], a.loc["C", "gwh_per_ha"])),
        ("Trade-off: ", "yield and acceptance are negatively correlated in the candidate area (ρ = %s): "
                        "people accept sites where the winter sun is weakest." % t["rho_yield_acc"]),
        ("Whole canton, shared top 50 sites: ", "A–B %s, B–C %s, A–C %s.  Recommended: %s"
         % (t["share_AB"], t["share_BC"], t["share_AC"], t["rec_name"])),
    ], size=11)

    slide.shapes.add_picture(str(cfg["paths"]["maps"] / "T6_aoi_locator.png"),
                             Inches(10.55), Inches(1.6), Inches(1.95), Inches(1.95))
    cap = slide.shapes.add_textbox(Inches(10.55), Inches(3.6), Inches(1.95), Inches(0.5))
    set_text(cap.text_frame, "Area of interest (red) in the canton", size=8)
    for key in ["A", "B", "C"]:
        placeholder = shape_named(slide, "Scenario " + key + " placeholder")
        x, y, w, h = placeholder.left, placeholder.top, placeholder.width, placeholder.height
        remove_shape(placeholder)
        slide.shapes.add_picture(str(cfg["paths"]["maps"] / ("T6_aoi_" + key + ".png")), x, y, w, h)


def slide5(slide, t):
    body = shape_named(slide, "Content Placeholder 2")
    fill_bullets(body, [
        ("Recommendation: ", t["rec_text"]),
        ("Role of the weights: ", "exclusion and criteria were identical; the weights alone moved the top 50 between "
                                  "three landscapes (southern alpine slopes, pre-Alps and Jura, Mittelland fringe). Winter "
                                  "production %s GWh, national-interest sites %s (A / B / C); A and C share no cell. "
                                  "Weights are value judgements: they belong in a participatory process (energy, nature "
                                  "conservation, agriculture, municipalities), with the model showing the trade-offs.%s"
         % (t["gwh"], t["ni"], t["probe_text"])),
        ("Divergence from ARE: ", "(1) ARE keeps clusters ≥ 6 GWh with a positive use-interest sum, we filter by "
                                  "suitability and a 5 ha rule; (2) our vector forest buffer and the yield floor exclude "
                                  "%s %% of the ARE areas, mostly on patch rims; (3) cantonal criteria (biodiversity, "
                                  "wilderness, acceptance, grid) pull B and C away from ARE (%s of site area inside ARE). "
                                  "Defensible: each deviation is stricter or added, documented, and invited by ARE (ch. 2.7, 3)."
         % (t["are_excl_pct"], t["sites_are_pct"])),
        ("Limitations: ", "no data on avalanches (CAT), military areas, VAEW or river space; horizontal-irradiation "
                          "rule not applied; acceptance is a model and nearly mirrors wilderness (ρ = %s); grid distance "
                          "ignores capacity; mean-score ranking favours small sites (many below 5 GWh)." % t["rho_wild_acc"]),
        ("Next steps: ", "rank only sites ≥ 5 GWh (or by score × area); add CAT, river space and grid capacity from the "
                         "network operators; a full 8-criteria weight-space sweep (LandSimplex probability map) and a P85 threshold "
                         "check; set the weights with "
                         "stakeholders. Expected: fewer, larger sites and a small set robust across scenarios."),
    ], size=12.5)
    note = slide.shapes.add_textbox(Inches(0.8), Inches(6.62), Inches(11.7), Inches(0.3))
    set_text(note.text_frame, "¹ LandSimplex, the author's open-source weight-space sensitivity tool "
                              "(developed before this exercise): " + LANDSIMPLEX, size=9)
    note.text_frame.word_wrap = True
    note.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT


# ---------------------------------------------------------------- numbers

def fmt_ha(value):
    return "{:,.0f}".format(value)


def numbers(cfg):
    tables = cfg["paths"]["tables"]
    key = pd.read_csv(tables / "T2_key_figures.csv").set_index("key_figure")
    summary = pd.read_csv(tables / "T4_summary.csv").set_index("scenario")
    compare = pd.read_csv(tables / "T4_compare.csv").set_index("pair")
    corr = pd.read_csv(tables / "T3_criteria_corr.csv", index_col=0)
    agreement = pd.read_csv(tables / "T5_agreement.csv").set_index("item")
    top_n = cfg["sites"]["top_n"]
    t = {
        "excl_ha": fmt_ha(key.loc["Excluded area", "ha"]),
        "excl_pct": "%.1f" % key.loc["Excluded area", "pct_canton"],
        "cand_ha": fmt_ha(key.loc["Remaining candidate area", "ha"]),
        "cand_pct": "%.1f" % key.loc["Remaining candidate area", "pct_canton"],
        "are_ha": fmt_ha(key.loc["ARE areas worth examining", "ha"]),
        "are_pct": "%.1f" % key.loc["ARE areas worth examining", "pct_canton"],
        "are_excl_pct": "%.0f" % key.loc["ARE areas that we exclude", "pct_of_are"],
        "sites_are_ha": " / ".join(fmt_ha(agreement.loc["top 50 sites %s inside ARE areas" % k, "ha"]) for k in "ABC"),
        "sites_are_pct": " / ".join("%.0f" % agreement.loc["top 50 sites %s inside ARE areas" % k, "pct"] for k in "ABC"),
        "gwh": " / ".join("%.0f" % summary.loc[k, "top_winter_gwh"] for k in "ABC"),
        "ni": " / ".join("%d" % summary.loc[k, "top_national_interest"] for k in "ABC"),
        "rho_yield_acc": ("%.2f" % corr.loc["C1_yield", "C7_acceptance"]).replace("-", "−"),
        "rho_wild_acc": ("%.2f" % corr.loc["C6_wildness", "C7_acceptance"]).replace("-", "−"),
        "weights": {k: v["weights"] for k, v in cfg["scenarios"].items()},
    }
    rec = cfg["sites"].get("recommended")
    if rec:
        sc = cfg["scenarios"][rec]
        t["rec_name"] = "%s – %s" % (rec, sc["name"])
        t["rec_text"] = ("scenario %s, %s: %.0f GWh winter production from %d sites, %d of them of national interest, "
                         "%.0f %% of the site area inside the ARE areas; %s."
                         % (rec, sc["name"], summary.loc[rec, "top_winter_gwh"], top_n,
                            summary.loc[rec, "top_national_interest"],
                            agreement.loc["top 50 sites %s inside ARE areas" % rec, "pct"],
                            cfg["portfolio"]["recommendation_reason"]))
        t["final_row"] = ["Final top 50 sites inside ARE areas (scenario %s)" % rec,
                          fmt_ha(agreement.loc["top 50 sites %s inside ARE areas" % rec, "ha"]),
                          "%.0f of site area" % agreement.loc["top 50 sites %s inside ARE areas" % rec, "pct"]]
    else:
        t["rec_name"] = OPEN
        t["rec_text"] = OPEN
        t["final_row"] = ["Final top 50 sites inside ARE areas (A / B / C)", t["sites_are_ha"],
                          t["sites_are_pct"] + " of site area"]
    t["probe_text"] = ""
    probe_path = tables / "simplex_probe_sites.csv"
    if probe_path.exists():
        probe = pd.read_csv(probe_path)
        ni = probe[probe["national_interest"]]
        t["probe_text"] = (" A reverse probe with LandSimplex¹ over 231 block-weight vectors shows that the %d national-"
                           "interest sites are selected almost only through the yield weight: the nature weight hardly "
                           "changes which of them pass, so B still keeps %.0f %% of them (A %.0f %%, C %.0f %%)."
                           % (len(ni), 100 * ni["pass_at_B"].mean(), 100 * ni["pass_at_A"].mean(),
                              100 * ni["pass_at_C"].mean()))
    for pair, name in [("A-B", "share_AB"), ("B-C", "share_BC"), ("A-C", "share_AC")]:
        n = int(compare.loc[pair, "sites_a_overlapping_b"])
        t[name] = "%d of %d (%d %%)" % (n, top_n, round(100 * n / top_n))
    return t


def run(cfg):
    processed = cfg["paths"]["processed"]
    canton_raw, profile = utils.read_tif(processed / "T1_canton.tif")
    canton = canton_raw == 1
    candidate_raw, _ = utils.read_tif(processed / "T2_candidate.tif")
    candidate = candidate_raw == 1

    aoi = aoi_maps(canton, candidate, profile, cfg)
    print(aoi.to_string(index=False))
    locator(canton, profile, cfg)

    t = numbers(cfg)
    folder = cfg["paths"]["portfolio"]
    deck = Presentation(str(folder / cfg["portfolio"]["deck_template"]))
    slides = list(deck.slides)
    slide1(slides[0], t)
    slide2(slides[1], t)
    slide3(slides[2], t, cfg)
    slide4(slides[3], t, aoi, cfg)
    slide5(slides[4], t)

    # save via a local temp file (like utils.save_tif), then copy over the target
    import shutil
    import tempfile
    from pathlib import Path
    out = folder / cfg["portfolio"]["deck_out"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / out.name
        deck.save(str(tmp_path))
        shutil.copyfile(tmp_path, out)
    print("  deck:", out.name)
