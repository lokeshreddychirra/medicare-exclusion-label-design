"""Shared figure style for the manuscript figures.

Okabe-Ito colour-blind-safe palette with one fixed colour, marker, line style and hatch per model, so a
model looks the same in every figure and can still be told apart in grayscale. All figures are drawn at the
full print width (180 mm) with text of at least 7 pt.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from resultsio import FIGDIR

MM = 1 / 25.4
W_FULL = 180 * MM      # 7.09 in
W_HALF = 88 * MM

# Okabe-Ito
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
# one colour, marker and line style per model family, used in every figure; the four non-learned baselines share
# one grey and differ by marker
BASE_GREY = "#707070"
COL = {"logreg": OI["orange"], "lightgbm": OI["black"], "mlp": OI["sky"], "resnet": OI["green"],
       "ft": OI["purple"], "nnpu": OI["vermillion"], "base_prior": BASE_GREY, "base_volume": BASE_GREY,
       "base_opioid": BASE_GREY, "base_drop": BASE_GREY}
MK = {"logreg": "s", "lightgbm": "o", "mlp": "^", "resnet": "v", "ft": "D", "nnpu": "P",
      "base_prior": "x", "base_volume": "+", "base_opioid": "1", "base_drop": "*"}
LS = {"logreg": ":", "lightgbm": "-", "mlp": "--", "resnet": "-.", "ft": (0, (5, 1, 1, 1)),
      "nnpu": (0, (3, 1, 1, 1, 1, 1)), "base_prior": (0, (1, 1)), "base_volume": (0, (1, 1)), "base_opioid": (0, (1, 1)),
      "base_drop": (0, (6, 2))}
HATCH = {"logreg": "..", "lightgbm": "", "mlp": "//", "resnet": "\\\\", "ft": "xx", "nnpu": "++"}
# label designs (figures 1 and 3): prior-work designs in warm tones, time-correct designs in blue tones
DCOL = {"Afau": OI["orange"], "Agrp": OI["yellow"], "A": OI["vermillion"], "B": OI["blue"], "Brel": OI["sky"],
        "Btraj": OI["blue"], "Btrajrel": OI["sky"]}
# roles in the study design (figure 1): dark blue, green, vermillion differ in luminance as well as hue
ROLE = {"train": OI["blue"], "val": OI["green"], "test": OI["vermillion"], "hist": "#999999", "design A": "#555555"}
GREY = "#6b6b6b"
LIGHT = "#d9d9d9"

FS = 7.5          # base font size (pt); nothing in the figures is smaller than 7 pt


def apply():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS + 0.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "lines.linewidth": 1.1,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 100, "savefig.dpi": 300,
        "mathtext.default": "regular",
    })


def panel(ax, letter, dx=-0.02, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="right")


def save(fig, name):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    meta = {"Creator": "matplotlib", "Title": name}
    fig.savefig(FIGDIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03, metadata=meta)
    fig.savefig(FIGDIR / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", name)
