"""Shared, restrained Matplotlib style for the main manuscript figures."""
from __future__ import annotations

from pathlib import Path

FONT_FAMILY = "CMU Serif"
MATH_FONTSET = "cm"
FONT_PATH = Path(__file__).resolve().parent / "assets" / "cmunrm.ttf"
BLACK = "#202020"
PALETTE = {
    "pairs_triples": "#2171b5",
    "p_of_s": "#d95f02",
    "correlation": "#238b45",
    "dip": "#756bb1",
}
METHOD_COLORS = {
    "Pairs–triples": PALETTE["pairs_triples"],
    "Pairs+triples": PALETTE["pairs_triples"],
    "P(s)": PALETTE["p_of_s"],
    "Correlation": PALETTE["correlation"],
    "Dip": PALETTE["dip"],
}

RC_PARAMS = {
    "font.family": FONT_FAMILY,
    "mathtext.fontset": MATH_FONTSET,
    "font.size": 13,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "axes.titleweight": "normal",
    "axes.linewidth": 0.8,
    "axes.edgecolor": BLACK,
    "axes.labelcolor": BLACK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "text.color": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 12,
    "legend.frameon": False,
    "lines.linewidth": 1.1,
    "lines.markersize": 4.5,
    "lines.markerfacecolor": "white",
    "lines.markeredgewidth": 1.0,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}


def setup_plotting():
    """Apply the main-figure style and return the non-interactive pyplot API."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    if not FONT_PATH.is_file():
        raise FileNotFoundError(f"Bundled CMU Serif font is missing: {FONT_PATH}")
    font_manager.fontManager.addfont(str(FONT_PATH))
    import matplotlib.pyplot as plt
    plt.rcParams.update(RC_PARAMS)
    return plt


def setup_style() -> str:
    """Compatibility wrapper returning the shared font family."""
    setup_plotting()
    return FONT_FAMILY


def clean_axis(ax) -> None:
    """Keep only the left/bottom spines and never add a background grid."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)
    ax.tick_params(axis="both", direction="out")


def panel_title(ax, label: str, title: str, pad: float = 5) -> None:
    """Center the panel tag above its normal-weight descriptive title."""
    ax.set_title(f"({label})\n{title}", fontweight="normal", pad=pad)


def add_organism_icon(ax, organism: str, xy=(0.97, 0.96), zoom: float = 0.18,
                      box_alignment=(1.0, 1.0)) -> None:
    """Place a bundled fly or mouse icon inside an axes-fraction position."""
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    import matplotlib.pyplot as plt

    filenames = {"fly": "fly_twemoji.png", "mouse": "mouse_twemoji.png"}
    if organism not in filenames:
        raise ValueError(f"Unknown organism icon: {organism}")
    path = FONT_PATH.parent / filenames[organism]
    if not path.is_file():
        raise FileNotFoundError(f"Bundled organism icon is missing: {path}")
    artist = AnnotationBbox(
        OffsetImage(plt.imread(path), zoom=zoom),
        xy,
        xycoords="axes fraction",
        frameon=False,
        box_alignment=box_alignment,
        pad=0.05,
        annotation_clip=True,
    )
    ax.add_artist(artist)
