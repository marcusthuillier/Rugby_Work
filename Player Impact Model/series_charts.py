"""Shared chart style for the sports-data series (Medium articles + Lab cards).

One look across every article: white surface, recessive gray axes and grid,
thin marks with rounded ends, values in text ink (never the series color),
categorical hues assigned in fixed order. Palette = the validated dataviz
reference palette (light mode), since Medium renders on white.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Fixed categorical order (never cycled). Slots 1-3 validate all-pairs.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#b8b8b8"          # "everything else" / comparison bars
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": True,
        "legend.frameon": False, "legend.fontsize": 10, "lines.linewidth": 2,
    })


def new(figsize=(9, 5.2)):
    style()
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    ax.set_axisbelow(True)
    return fig, ax


def round_bars(ax, bars, radius=0.08):
    """Replace rectangles with rounded-end bars (data-end rounded look)."""
    for b in bars:
        x, y, w, h = b.get_x(), b.get_y(), b.get_width(), b.get_height()
        if w < 0:
            x, w = x + w, -w
        if h < 0:
            y, h = y + h, -h
        b.set_visible(False)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                    linewidth=0, facecolor=b.get_facecolor(), mutation_aspect=1, zorder=3))


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=TEXT_2, fontsize=10, va="bottom")


def source(fig, text):
    fig.text(0.01, 0.01, text, color=TEXT_2, fontsize=8.5, ha="left", va="bottom")


def save(fig, path):
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("saved", path)
