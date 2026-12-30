"""Shared look for all paper figures: black and white, one IEEE column wide."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
NOVEMBER = ROOT / "data" / "raw" / "november"
WIDTH = 3.45      # inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 0.8, "lines.markersize": 4,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42})      # keeps text as text in the PDF


def need(path):
    """Stop with a clear message if a saved result is missing."""
    if not Path(path).exists():
        sys.exit(f"Missing {Path(path).relative_to(ROOT)}. Run the step that makes it first.")
    return path


def save(fig, name):
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=300)
    fig.savefig(folder / f"{name}.pdf")
    plt.close(fig)
    print(f"Saved outputs/figures/{name}.png and .pdf")
