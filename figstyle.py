"""Self-contained figure styling for the reproduction package.

Mirrors the rcParams used for the figures in the paper so that `reproduce.py`
regenerates them without any external style dependency.
"""
import matplotlib as mpl

def apply_figure_style(sizes=(8, 7, 6)):
    base, mid, small = sizes
    mpl.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "legend.fontsize": mid, "xtick.labelsize": small, "ytick.labelsize": small,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titlepad": 6.0,
        "axes.labelcolor": "0.15", "text.color": "0.15",
        "xtick.color": "0.3", "ytick.color": "0.3",
        "axes.edgecolor": "0.4", "axes.linewidth": 0.8,
        "lines.linewidth": 1.6, "legend.frameon": False,
        "figure.constrained_layout.use": False,
        # embed TrueType (Type 42) fonts: ACM production rejects Type 3 fonts
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
