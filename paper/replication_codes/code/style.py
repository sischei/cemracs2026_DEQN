"""Shared figure style for the article.

Fonts match the LaTeX body (Computer Modern), sizes are set for the final
print size (text width 170 mm), and one palette is used throughout.
Avoid unicode dashes and degree signs in labels: use mathtext ($^\\circ$C).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

# Palette (same hex values as preamble.tex); colorblind- and grayscale-safe in this order
INK = "#172D42"    # dark blue-black: exact solutions, main series
SEA = "#006A68"    # teal: DEQN / optimal policy
CLAY = "#AD481D"   # rust: BAU / contrasts / highlights
SLATE = "#6A7F92"  # gray-blue: reference lines, secondary series
SAND = "#C9A227"   # ochre: third series when needed
LIGHT = "#DCE3E8"  # light fill

FULL = 6.5   # inches, full text width
HALF = 3.15  # inches, half text width


def apply() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "axes.unicode_minus": True,
            "font.size": 8.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "legend.handlelength": 1.8,
            "axes.linewidth": 0.6,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlepad": 4.0,
            "axes.titlelocation": "left",
            "lines.linewidth": 1.3,
            "lines.markersize": 3.5,
            "grid.color": LIGHT,
            "grid.linewidth": 0.5,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "figure.dpi": 150,
        }
    )


def panel(ax, letter: str, title: str = "") -> None:
    """Left-aligned panel title of the form '(a) Title'."""
    ax.set_title(f"({letter})  {title}" if title else f"({letter})")


def save(fig, name: str) -> Path:
    FIG.mkdir(exist_ok=True)
    path = FIG / name
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})
    plt.close(fig)
    return path
