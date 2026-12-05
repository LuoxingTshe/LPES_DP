"""Shared map furniture for all Exercise II maps: north arrow + scale bar in one corner, source note below the map.

Usage:
    from V_scripts import plotting
    plotting.add_map_furniture(ax, corner="lower right")
    plotting.add_note(ax, "Data: ...")
"""
from matplotlib_scalebar.scalebar import ScaleBar

INK = "#2c2c2a"
NOTE_INK = "#5f5e5a"
FONT_SIZE = 8

# (scale-bar location, x of the north arrow, y of the arrow tip, y of the arrow tail) in axes fractions
CORNERS = {
    "lower right": ("lower right", 0.93, 0.15, 0.10),
    "lower left":  ("lower left",  0.07, 0.15, 0.10),
    "upper right": ("upper right", 0.93, 0.84, 0.79),
    "upper left":  ("upper left",  0.07, 0.84, 0.79),
}


def add_scalebar(ax, location="lower right"):
    """Metric scale bar with a round length, white box so it stays readable on dense maps."""
    ax.add_artist(ScaleBar(1, units="m", location=location, length_fraction=0.18, width_fraction=0.012,
                           box_alpha=0.85, box_color="white", color=INK, font_properties={"size": FONT_SIZE},
                           scale_loc="bottom", border_pad=0.6))


def add_north_arrow(ax, x=0.93, y_tip=0.15, y_tail=0.10):
    """Filled north arrow with 'N' above the tip (map is in LV95, grid north = up)."""
    ax.annotate("", xy=(x, y_tip), xytext=(x, y_tail), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_length=0.8,head_width=0.4", color=INK, lw=1.4))
    ax.text(x, y_tip + 0.012, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=FONT_SIZE + 2,
            color=INK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def add_map_furniture(ax, corner="lower right"):
    """North arrow directly above the scale bar, both in the same corner."""
    loc, x, y_tip, y_tail = CORNERS[corner]
    add_scalebar(ax, loc)
    add_north_arrow(ax, x, y_tip, y_tail)


def add_note(ax, text):
    """Source / method note under the map, left-aligned."""
    ax.text(0.0, -0.02, text, transform=ax.transAxes, fontsize=7.5, color=NOTE_INK, va="top", wrap=True)
