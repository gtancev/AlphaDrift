"""One style for every figure of the paper.

* Sizes are final print sizes (IEEEtran: column 3.49 in, text width 7.14 in); LaTeX includes figures at natural
  size, so all text prints at the same point size.
* One categorical palette (validated: lightness band, chroma floor, CVD and normal-vision separation), assigned to
  detectors in a fixed order and never cycled. Every detector also has its own marker (secondary encoding).
* Variant rule: hollow markers / dashed lines = the plain variant (single device, autoscaled, unweighted); filled /
  solid = the main variant. Theory = black dashed; nominal level nu = thin grey line.
* No titles inside figures (captions carry them); panels are labelled (a), (b), ...; legends sit outside the axes.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SINGLE, DOUBLE = 3.45, 7.10
INK, INK2, GRID, REFLINE = "#191919", "#666666", "#e6e6e6", "#9c9c9c"

# One set of mark sizes for every figure: data and theory lines, reference lines (nominal level, "not detected"),
# markers on lines and in scatter plots (s = MS**2 is the same area), and dense point clouds. A star has less ink than
# the other markers and is drawn at 1.6 MS so that it looks the same size.
LW, LW_REF, MS, MEW = 1.0, 0.6, 2.0, 0.8
S, S_CLOUD = MS ** 2, 4.0

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = PALETTE

# detector -> (colour, marker)
DET = {
    "ellipsoid": (BLUE, "o"),          # ideal ellipsoid / robust covariance (MCD)
    "if": (ORANGE, "^"),               # isolation forest
    "svm": (AQUA, "D"),                # one-class SVM
    "lof": (YELLOW, "v"),              # local outlier factor
    "spe": (MAGENTA, "s"),             # PCA-SPE
    "maxres": (RED, "P"),              # maximum standardised per-sensor residual
    "ae": (VIOLET, "X"),               # autoencoder
    "pervar": (GREEN, "h"),            # per-variable limits (no redundancy)
}
ALIAS = {
    "Ideal ellipsoid": "ellipsoid", "Robust covariance": "ellipsoid", "robust covariance": "ellipsoid",
    "Isolation forest": "if", "One-class SVM": "svm", "LOF": "lof", "PCA-SPE": "spe",
    "max sensor residual": "maxres", "Autoencoder": "ae", "Autoencoder, weighted": "ae",
    "Per-variable limits": "pervar",
}
LABEL = {"max sensor residual": "max residual", "Robust covariance": "robust covariance",
         "Isolation forest": "isolation forest", "One-class SVM": "one-class SVM",
         "Autoencoder": "autoencoder", "Autoencoder, weighted": "autoencoder, weighted",
         "Per-variable limits": "per-variable limits", "Ideal ellipsoid": "ideal ellipsoid"}


def det_style(name, variant=False):
    """Line/marker kwargs for a detector; variant=True gives the hollow/dashed plain variant."""
    key = ALIAS.get(name, name)
    c, m = DET[key]
    plain = variant or name == "Autoencoder"
    return dict(color=c, marker=m, ls="--" if plain else "-", mfc="white" if plain else c, mec=c)


def label(name):
    return LABEL.get(name, name)


plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "legend.title_fontsize": 7,
    "text.color": INK, "axes.edgecolor": REFLINE, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": LW, "lines.markersize": MS, "lines.markeredgewidth": MEW,
    "legend.frameon": False, "legend.handlelength": 2.2, "legend.borderaxespad": 0.2, "legend.columnspacing": 1.2,
    "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
})


def theory(ax, x, y, label="theory", **kw):
    return ax.plot(x, y, ls="--", color=INK, lw=LW, label=label, **kw)


def nominal(ax, nu, axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(nu, color=REFLINE, lw=LW_REF, zorder=0)


def panel(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontsize=7.5, fontweight="bold", pad=3)


def save(fig, path):
    """Save at exact size (no tight bbox) as PDF and PNG preview."""
    fig.savefig(f"{path}.pdf", metadata={"CreationDate": None})          # reproducible bytes
    fig.savefig(f"{path}.png", dpi=200)
    plt.close(fig)
