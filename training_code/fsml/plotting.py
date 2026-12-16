"""Shared figure style (print figures for the paper, saved as PDF)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Categorical palette, used in fixed order (slot 1 = blue, slot 2 = orange, ...).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE = SERIES[0], SERIES[1]
BLUE_LIGHT = "#b6d5f8"
TEXT, TEXT2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
NEUTRAL = "#efefef"
GREY_LINE = "#8c8c8c"

# Sequential (magnitude): one hue, light -> dark.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
# Diverging (low / high feature value): two hues with a neutral grey midpoint.
DIVERGING = LinearSegmentedColormap.from_list("blue_orange", [BLUE, NEUTRAL, ORANGE])


def setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.linewidth": 1.2,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
    })


def panel_label(ax, letter: str) -> None:
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, fontweight="bold", color=TEXT)


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def spectral_axis(ax, block: str) -> None:
    """Label the x axis of a spectrum; MIR is drawn with decreasing wavenumber, as is usual."""
    if block == "MIR":
        ax.set_xlabel("Wavenumber (cm$^{-1}$)")
        if not ax.xaxis_inverted():
            ax.invert_xaxis()
    else:
        ax.set_xlabel("Wavelength (nm)")
