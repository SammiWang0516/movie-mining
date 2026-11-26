"""One figure style for every mining notebook.

Colors come from a colorblind-validated categorical palette. Assign series in
slot order (SERIES[0], SERIES[1], ...); never cycle past eight - fold the rest
into "Other", which uses the neutral OTHER gray.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# Categorical slots, in fixed order: blue, orange, aqua, yellow, magenta,
# green, violet, red.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#b8b8b8"

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

# Single-hue blue ramp for magnitude (light = low, dark = high).
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
# Blue <-> red with a neutral gray midpoint, for values centered on zero.
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#1757ac", "#6aabf1", "#efefef", "#f29a9a", "#c62f30"]
)


def label_color(fill: str) -> str:
    """Text color for a label drawn inside a filled mark."""
    return INK if fill in (SERIES[3], OTHER) else SURFACE


def apply() -> None:
    """Set matplotlib defaults: recessive grid and axes, thin marks."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
        }
    )


def save(fig, name: str, folder: Path) -> Path:
    """Save a figure as PNG into the outputs folder."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    fig.savefig(path)
    return path
