"""Shared publication style: 400 DPI, pure white background, Times New Roman."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
ART = ROOT / "artifacts"
DPI = 400
WHITE = "#FFFFFF"
INK = "#191919"
INK2 = "#666666"
GRID = "#E6E6E6"

# validated categorical order (dataviz reference palette, adjacent CVD dE >= 12.6)
C_OURS = "#257de0"
C_NAG = "#f47230"
C_CNN = "#00b894"
C_SK = "#6a4ce2"
C_FLOOR = "#555555"
METHOD_STYLE = {
    "ours": dict(color=C_OURS, marker="o", label="Three-arm Wavelet-EKF (ours)"),
    "nagothu": dict(color=C_NAG, marker="s", label="Single-bus ENF corr. (Nagothu-style)"),
    "cnn": dict(color=C_CNN, marker="^", label="Unstructured 1D-CNN"),
    "sk": dict(color=C_SK, marker="D", label="Spectral-kurtosis detector"),
}


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "axes.edgecolor": "#8A8A8A",
        "axes.linewidth": 0.7,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "legend.frameon": False,
    })


def save(fig, name: str):
    FIG.mkdir(exist_ok=True)
    p = FIG / name
    fig.savefig(p, dpi=DPI, facecolor=WHITE, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return p
