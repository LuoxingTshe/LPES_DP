"""Task 5.2 – infographic: one portfolio slide built from native PowerPoint shapes.

The chain links four results, each read from the tables written by Tasks 2–4:
    1 fragmentation trend (meff, CBC)  ->  2 edge/interior shift  ->  3 strongest driver of forest loss  ->  4 recommendation
The slide is inserted into the portfolio deck before the discussion slide. Running the stage again replaces it.
All text stays editable in PowerPoint; only the recommendation is fixed text (a judgement, not a result).
"""
import copy
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

from V_scripts import t5_maps

TAG = "Infographic"                     # every shape name starts with this, so the slide can be found and replaced
TITLE = "Exercise 1 Result: Infographic"
INSERT_BEFORE = "Exercise 1 Discussion"  # title of the slide the infographic goes in front of

# colours match the map: grey = settlement growth, green = forest edge theme
NAVY = RGBColor(0x0E, 0x28, 0x41)
GREEN = RGBColor(0x1B, 0x78, 0x37)
GREY = RGBColor(0x4D, 0x4D, 0x4D)
ORANGE = RGBColor(0xC0, 0x5A, 0x1C)
BOX_FILL = RGBColor(0xF3, 0xF3, 0xF3)
TEXT = RGBColor(0x26, 0x26, 0x26)
MUTED = RGBColor(0x59, 0x59, 0x59)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# what one standard deviation of a predictor means, for the driver box
DRIVER_UNITS = {
    "settl_chg": "per SD of new settlement area within 500 m",
    "access_road": "per SD of the road accessibility index",
}

RECOMMENDATION_HEAD = "Protect forest interior, not only forest area"
RECOMMENDATION_TEXT = ("Steer new building zones at the Mittelland urban fringe away from small forest patches, "
                       "and count interior forest lost, not only area, in clearance and compensation decisions.")


def signed_pct(value, decimals=0):
    """+3 % / −3.8 % with a true minus sign."""
    rounded = round(value, decimals)
    text = format(abs(rounded), "." + str(decimals) + "f") + "\u00a0%"   # no line break before %
    if rounded > 0:
        return "+" + text
    if rounded < 0:
        return "−" + text
    return text


def chain_numbers(cfg):
    """Collect the numbers of the four links from the result tables."""
    tables = cfg["paths"]["tables"]
    change = pd.read_csv(tables / "T2_change.csv", index_col="unit")
    edge = pd.read_csv(tables / "T3_edge_interior.csv")
    outlook = pd.read_csv(tables / "T3_outlook.csv", index_col="unit")
    coef = pd.read_csv(tables / "T4_coefficients.csv")
    models = pd.read_csv(tables / "T4_model_summary.csv")

    canton = outlook.index[outlook["scale"] == "canton"][0]
    edge_a = edge[(edge["unit"] == canton) & (edge["time"] == "A")].iloc[0]
    edge_b = edge[(edge["unit"] == canton) & (edge["time"] == "B")].iloc[0]

    # the municipality and the region whose forest meff fell most, to show where fragmentation grows
    municipalities = outlook.index[outlook["scale"] == "municipality"]
    regions = outlook.index[outlook["scale"] == "region"]
    meff_chg = change["meff_forest_cbc_km2_chg_pct"]
    worst_municipality = meff_chg.loc[municipalities].idxmin()
    worst_region = meff_chg.loc[regions].idxmin()

    # strongest predictor of the forest-loss model: largest |coefficient per SD|
    loss_region = models.loc[models["model"] == "loss", "region"].iloc[0]
    loss = coef[(coef["region"] == loss_region) & (coef["variable"] != "const")].copy()
    loss["strength"] = loss["coef_per_sd"].abs()
    loss = loss.sort_values("strength", ascending=False)

    return {
        "canton": canton,
        "meff_a": change.loc[canton, "meff_forest_cbc_km2_A"],
        "meff_b": change.loc[canton, "meff_forest_cbc_km2_B"],
        "meff_chg": meff_chg.loc[canton],
        "worst_municipality": worst_municipality.split(" (")[0],
        "worst_municipality_chg": meff_chg.loc[worst_municipality],
        "worst_region": worst_region.split(" (")[0],
        "worst_region_chg": meff_chg.loc[worst_region],
        "ratio_a": outlook.loc[canton, "ratio_A"],
        "ratio_b": outlook.loc[canton, "ratio_B"],
        "ratio_future": outlook.loc[canton, "ratio_future"],
        "year_future": int(round(outlook.loc[canton, "year_future"])),
        "forest_chg": 100 * (edge_b["forest_ha"] / edge_a["forest_ha"] - 1),
        "interior_chg": 100 * (edge_b["interior_ha"] / edge_a["interior_ha"] - 1),
        "loss_region": loss_region,
        "driver": loss.iloc[0],
    }


def add_text(slide, name, left, top, width, height, paragraphs, anchor=MSO_ANCHOR.TOP):
    """Text box; paragraphs = list of (text, size_pt, bold, colour, italic, space_before_pt)."""
    box = slide.shapes.add_textbox(left, top, width, height)
    box.name = TAG + " – " + name
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = Inches(0.12)
    frame.margin_right = Inches(0.12)
    frame.margin_top = Inches(0.06)
    frame.margin_bottom = Inches(0.06)
    for i, (text, size, bold, colour, italic, space_before) in enumerate(paragraphs):
        if i == 0:
            para = frame.paragraphs[0]
        else:
            para = frame.add_paragraph()
        para.space_before = Pt(space_before)
        run = para.add_run()
        run.text = text
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = colour
    return box


def add_box(slide, number, left, top, width, height, colour, header, paragraphs):
    """One link of the chain: light card, coloured header strip, text below."""
    card = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    card.name = TAG + " – card " + str(number)
    card.fill.solid()
    card.fill.fore_color.rgb = BOX_FILL
    card.line.fill.background()
    card.shadow.inherit = False

    strip_height = Inches(0.5)
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, strip_height)
    strip.name = TAG + " – header " + str(number)
    strip.fill.solid()
    strip.fill.fore_color.rgb = colour
    strip.line.fill.background()
    strip.shadow.inherit = False
    frame = strip.text_frame
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = Inches(0.12)
    para = frame.paragraphs[0]
    para.alignment = PP_ALIGN.LEFT
    run = para.add_run()
    run.text = str(number) + "   " + header
    run.font.size = Pt(14)
    run.font.bold = True
    run.font.color.rgb = WHITE

    add_text(slide, "text " + str(number), left, top + strip_height + Inches(0.05), width,
             height - strip_height - Inches(0.1), paragraphs)


def add_link(slide, number, left, top, width, word):
    """Chevron between two cards with the linking word above it."""
    chevron_width = Inches(0.32)
    chevron = slide.shapes.add_shape(MSO_SHAPE.CHEVRON, left + (width - chevron_width) / 2, top,
                                     chevron_width, Inches(0.55))
    chevron.name = TAG + " – arrow " + str(number)
    chevron.fill.solid()
    chevron.fill.fore_color.rgb = RGBColor(0xA6, 0xA6, 0xA6)
    chevron.line.fill.background()
    chevron.shadow.inherit = False
    label = add_text(slide, "link " + str(number), left - Inches(0.1), top - Inches(0.62), width + Inches(0.2),
                     Inches(0.6), [(word, 11, False, MUTED, True, 0)], anchor=MSO_ANCHOR.BOTTOM)
    label.text_frame.margin_left = 0
    label.text_frame.margin_right = 0
    for para in label.text_frame.paragraphs:
        para.alignment = PP_ALIGN.CENTER


def slide_title(slide):
    if slide.shapes.title is None:
        return ""
    return slide.shapes.title.text_frame.text.strip()


def remove_old_infographic(prs):
    """Drop a slide made by an earlier run (recognised by the shape-name tag)."""
    id_list = prs.slides._sldIdLst
    for slide_id in list(id_list):
        slide = prs.part.related_part(slide_id.rId).slide
        names = [shape.name for shape in slide.shapes]
        if any(name.startswith(TAG) for name in names):
            id_list.remove(slide_id)
            prs.part.drop_rel(slide_id.rId)
    # renumber slide1.xml, slide2.xml, ... so the new slide cannot get the file name of an existing one
    prs.part.rename_slide_parts([slide_id.rId for slide_id in id_list])


def build_slide(prs, numbers, year_a, year_b):
    target = None
    for slide in prs.slides:
        if slide_title(slide) == INSERT_BEFORE:
            target = slide
    if target is None:
        raise ValueError("no slide titled '" + INSERT_BEFORE + "' in the deck")

    slide = prs.slides.add_slide(target.slide_layout)
    slide.shapes.title.text_frame.text = TITLE
    for shape in list(slide.placeholders):              # drop the empty body placeholder of the layout
        if shape.placeholder_format.idx != 0:
            shape._element.getparent().remove(shape._element)
    for shape in target.shapes:                         # copy footer, date, slide number and the "Exercise 1" label
        is_footer = shape.is_placeholder and shape.placeholder_format.idx in (10, 11, 12)
        is_label = (not shape.is_placeholder) and shape.has_text_frame and shape.text_frame.text.strip() == "Exercise 1"
        if is_footer or is_label:
            slide.shapes._spTree.append(copy.deepcopy(shape._element))

    n = numbers
    period = str(year_a) + " → " + str(year_b)
    add_text(slide, "key message", Inches(0.8), Inches(1.5), Inches(11.7), Inches(0.55), [
        ("More forest, less interior: settlement growth at the urban fringe erodes forest interior "
         "while total forest area rises (" + period + ")", 17, True, NAVY, False, 0)])

    left = Inches(0.8)
    top = Inches(2.45)
    width = Inches(2.5)
    gap = Inches(0.55)
    height = Inches(3.1)
    driver = n["driver"]
    driver_name = t5_maps.LABELS.get(driver["variable"], driver["variable"])
    boxes = [
        (NAVY, "Fragmentation trend", [
            ("Forest meff (CBC), whole canton", 11, False, MUTED, False, 0),
            (format(n["meff_a"], ".2f") + " → " + format(n["meff_b"], ".2f") + "\u00a0km²", 21, True, NAVY, False, 6),
            (signed_pct(n["meff_chg"]) + ": canton almost unchanged", 13, True, TEXT, False, 6),
            ("Locally: " + n["worst_municipality"] + " " + signed_pct(n["worst_municipality_chg"]) + " and " +
             n["worst_region"] + " " + signed_pct(n["worst_region_chg"]) +
             ", forest breaks up where settlements grow", 11.5, False, TEXT, False, 8)]),
        (GREEN, "Edge / interior shift", [
            ("Edge/core ratio, canton; edge = forest within 100 m of non-forest", 11, False, MUTED, False, 0),
            (format(n["ratio_a"], ".2f") + " → " + format(n["ratio_b"], ".2f"), 21, True, GREEN, False, 6),
            ("Interior forest " + signed_pct(n["interior_chg"], 1), 13, True, TEXT, False, 6),
            ("although forest area grew by " + format(n["forest_chg"], ".1f") + "\u00a0%; linear trend reaches ≈ " +
             format(n["ratio_future"], ".2f") + " by " + str(n["year_future"]), 11.5, False, TEXT, False, 8)]),
        (GREY, "Key driver", [
            ("Strongest predictor of forest loss, " + n["loss_region"], 11, False, MUTED, False, 0),
            ("OR " + format(driver["odds_ratio"], ".2f"), 21, True, GREY, False, 6),
            (driver_name, 13, True, TEXT, False, 6),
            ("95 % CI " + format(driver["or_low"], ".2f") + "–" + format(driver["or_high"], ".2f") + ", " +
             DRIVER_UNITS.get(driver["variable"], "per SD"), 11.5, False, TEXT, False, 8)]),
        (ORANGE, "Recommendation", [
            ("For the Canton of Bern", 11, False, MUTED, False, 0),
            (RECOMMENDATION_HEAD, 16, True, ORANGE, False, 6),
            (RECOMMENDATION_TEXT, 11.5, False, TEXT, False, 8)]),
    ]
    for i, (colour, header, paragraphs) in enumerate(boxes):
        add_box(slide, i + 1, left + i * (width + gap), top, width, height, colour, header, paragraphs)
    words = ["but", "driven by", "so"]                  # drawn after the cards so no card covers them
    for i, word in enumerate(words):
        x = left + (i + 1) * width + i * gap
        add_link(slide, i + 1, x, top + height / 2 - Inches(0.27), gap, word)

    add_text(slide, "sources", Inches(0.8), Inches(5.75), Inches(11.7), Inches(0.4), [
        ("Arealstatistik (FSO), mean survey years in Bern " + str(year_a) + " and " + str(year_b) +
         "; meff with the cross-boundary connection method (Moser et al. 2007); odds ratio per standard deviation "
         "from the logistic regression of Task 4. Numbers: VI_outputs/tables/T2_change, T3_*, T4_coefficients.",
         9.5, False, MUTED, False, 0)])

    # move the new slide in front of the discussion slide
    id_list = prs.slides._sldIdLst
    new_id = id_list[-1]
    target_id = None
    for slide_id in id_list:
        if prs.part.related_part(slide_id.rId) is target.part:
            target_id = slide_id
    id_list.remove(new_id)
    target_id.addprevious(new_id)


def run(cfg):
    deck = cfg["paths"]["portfolio"] / cfg["portfolio_deck"]
    lock = deck.parent / ("~$" + deck.name)
    if lock.exists():
        print("  " + deck.name + " is open in PowerPoint; close it and run stage 6 again.")
        return
    numbers = chain_numbers(cfg)
    year_a, year_b = t5_maps.survey_years(cfg)
    prs = Presentation(deck)
    remove_old_infographic(prs)
    build_slide(prs, numbers, year_a, year_b)
    prs.save(deck)
    print("  Infographic slide written to " + deck.parent.name + "/" + deck.name)
