"""Shared matplotlib style: validated default palette, recessive axes, light surface."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
NEG, MID, POS = "#ec4647", "#efefef", "#257de0"  # diverging pair: red <-> gray <-> blue
DIVERGING = LinearSegmentedColormap.from_list("emo_div", [NEG, MID, POS])
VALENCE_COLOR = {-1: NEG, 0: "#9c9c9c", 1: POS}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "lines.linewidth": 2, "lines.markersize": 7, "font.size": 10,
        "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
    })


style()
