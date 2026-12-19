"""Cross-modality contact-network statistics supplementary figure.

The three rows compare Drosophila ORCA with Ulianov et al. scHi-C,
Takei et al. (2021) DNA seqFISH+ with Lee et al. (2023) mESC scHi-C,
and Hafner et al. (2023) DNA-FISH with Lee et al. (2023) mESC scHi-C.
Solid curves and bands are mean +/- one sample SD across imaging traces.
Dashed lines and bands are mean +/- one sample SD across scHi-C cells at
minimum contact count one (MC1). Transitivity is the mean of defined
per-trace or per-cell closed / (closed + open) values, not a pooled ratio.

The shorter Drosophila interval uses the native 2-kb ORCA table packaged
in transitivity_fish_counts.zip. Takei traces are individual ROI/haplotype
traces. Lee--Takei regional counts are summed within each cell before
across-cell summaries; no inter-ROI contacts or triples are constructed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STEM = "figS_network_statistics"
DATA_DIR = ROOT / "data" / "processed"
DROSOPHILA_PATH = DATA_DIR / "drosophila_graph_metrics.csv.gz"
TAKEI_PATH = DATA_DIR / "takei_fish_per_trace.csv.gz"
HAFNER_PATH = DATA_DIR / "hafner_fish_per_trace.csv.gz"
LEE_PATH = DATA_DIR / "lee2023_esc_hic_per_cell.csv.gz"
ORCA_NATIVE_ZIP = DATA_DIR / "transitivity_fish_counts.zip"
ORCA_NATIVE_MEMBER = "results/per_cell/ORCA_WT_2kb_rpt1.csv.gz"
FLY_ICON_PATH = ROOT / "src" / "figures" / "assets" / "fly_twemoji.png"
MOUSE_ICON_PATH = ROOT / "src" / "figures" / "assets" / "mouse_twemoji.png"
FIGURE_DIR = ROOT / "results" / "figures"
SOURCE_DIR = ROOT / "results" / "source_data"
SUMMARY_PATH = SOURCE_DIR / f"{STEM}.csv"
CAPTION_PATH = FIGURE_DIR / f"{STEM}_caption.txt"

BLUE, SKY, VERMILION, GREEN = "#0072B2", "#56B4E9", "#D55E00", "#009E73"
METRICS = (
    ("n_pairs", "Contacting pairs", True),
    ("n_open_triples", "Open triples", True),
    ("n_closed_triples", "Closed triples", True),
    ("transitivity", "Transitivity $C(r)$", False),
)

ROWS = (
    {
        "key": "drosophila",
        "icon": "fly",
        "series": ("orca700_rep1", "orca700_rep2", "orca130_rep1", "ulianov700", "ulianov130"),
        "xlim": (80, 1020),
        "xticks": (100, 400, 700, 1000),
    },
    {
        "key": "takei_lee",
        "icon": "mouse",
        "series": ("takei_rep1", "takei_rep2", "lee_takei"),
        "xlim": (40, 1020),
        "xticks": (50, 200, 400, 700, 1000),
    },
    {
        "key": "hafner_lee",
        "icon": "mouse",
        "series": ("hafner_chr3", "hafner_chr6", "lee_hafner_chr3", "lee_hafner_chr6"),
        "xlim": (40, 1020),
        "xticks": (50, 200, 400, 700, 1000),
    },
)

SERIES = {
    "orca700_rep1": {"row": "drosophila", "modality": "imaging", "label": "ORCA 10 kb, rep 1", "color": BLUE, "marker": "o"},
    "orca700_rep2": {"row": "drosophila", "modality": "imaging", "label": "ORCA 10 kb, rep 2", "color": SKY, "marker": "s"},
    "orca130_rep1": {"row": "drosophila", "modality": "imaging", "label": "ORCA 2 kb, rep 1", "color": VERMILION, "marker": "^"},
    "ulianov700": {"row": "drosophila", "modality": "schic", "label": "Ulianov scHi-C, 700 kb", "color": BLUE},
    "ulianov130": {"row": "drosophila", "modality": "schic", "label": "Ulianov scHi-C, 130 kb", "color": VERMILION},
    "takei_rep1": {"row": "takei_lee", "modality": "imaging", "label": "Takei FISH, rep 1", "color": BLUE, "marker": "o"},
    "takei_rep2": {"row": "takei_lee", "modality": "imaging", "label": "Takei FISH, rep 2", "color": SKY, "marker": "s"},
    "lee_takei": {"row": "takei_lee", "modality": "schic", "label": "Lee mESC scHi-C, Takei ROIs", "color": GREEN},
    "hafner_chr3": {"row": "hafner_lee", "modality": "imaging", "label": "Hafner FISH, chr3", "color": BLUE, "marker": "o"},
    "hafner_chr6": {"row": "hafner_lee", "modality": "imaging", "label": "Hafner FISH, chr6", "color": VERMILION, "marker": "^"},
    "lee_hafner_chr3": {"row": "hafner_lee", "modality": "schic", "label": "Lee mESC scHi-C, chr3", "color": BLUE},
    "lee_hafner_chr6": {"row": "hafner_lee", "modality": "schic", "label": "Lee mESC scHi-C, chr6", "color": VERMILION},
}

CAPTION = """Contact-network statistics for Drosophila ORCA and Ulianov et al. single-cell Hi-C (top row), Takei et al. 2021 DNA seqFISH+ and Lee et al. 2023 mESC scHi-C (middle row), and Hafner et al. 2023 DNA-FISH and Lee et al. 2023 mESC scHi-C (bottom row): (a, e, i) contacting pairs, (b, f, j) open triples, (c, g, k) closed triples and (d, h, l) transitivity. Imaging curves depend on the contact radius; dashed lines indicate scHi-C values for the corresponding genomic intervals. Solid curves and shaded bands show mean ± 1 SD across imaging traces; dashed lines and bands show mean ± 1 SD across scHi-C cells using a minimum contact count of one (MC1). For the shorter Drosophila interval, ORCA and scHi-C statistics are shown at their native genomic resolutions of 2 and 10 kb, respectively. Takei and Hafner measurements use locus resolutions of 25 and 30 kb, respectively, with matching Lee et al. 2023 genomic intervals. Takei traces are individual ROI/haplotype traces. For Takei–Lee comparisons, regional scHi-C counts are summed within each cell before across-cell summaries; no inter-ROI contacts or triples are introduced. Transitivity is the mean of defined per-trace or per-cell closed/(closed + open) values; closed triples are three times triangles and open triples are open centered wedges. Count axes are logarithmic and transitivity axes are linear."""


def _standardize(
    frame: pd.DataFrame,
    *,
    unit: str,
    radius: str | None,
    pairs: str,
    opened: str,
    closed: str,
) -> pd.DataFrame:
    """Return one schema and calculate transitivity from centered triples."""
    columns = [unit, pairs, opened, closed] + ([radius] if radius else [])
    missing = set(columns).difference(frame.columns)
    if missing:
        raise AssertionError(f"Missing source columns: {sorted(missing)}")
    out = pd.DataFrame(
        {
            "unit": frame[unit].astype(str),
            "n_pairs": pd.to_numeric(frame[pairs]),
            "n_open_triples": pd.to_numeric(frame[opened]),
            "n_closed_triples": pd.to_numeric(frame[closed]),
        }
    )
    out["radius_nm"] = pd.to_numeric(frame[radius]) if radius else np.nan
    connected = out.n_closed_triples + out.n_open_triples
    out["transitivity"] = out.n_closed_triples.div(connected.replace(0, np.nan))
    if (out[["n_pairs", "n_open_triples", "n_closed_triples"]] < 0).any().any():
        raise AssertionError("Negative network counts are not valid")
    return out


def _load_native_orca() -> pd.DataFrame:
    """Load the native 2-kb, 52-locus ORCA replicate from its packaged ZIP."""
    with zipfile.ZipFile(ORCA_NATIVE_ZIP) as archive:
        if ORCA_NATIVE_MEMBER not in archive.namelist():
            raise FileNotFoundError(f"Missing ZIP member: {ORCA_NATIVE_MEMBER}")
        with archive.open(ORCA_NATIVE_MEMBER) as handle:
            frame = pd.read_csv(handle, compression="gzip")
    if frame.n_detected.max() != 52 or frame.cell.nunique() != 17631:
        raise AssertionError("Native ORCA table does not have the expected 52-locus cohort")
    if not np.allclose(frame.connected, frame.closed + frame.open):
        raise AssertionError("Native ORCA triple-count identity failed")
    return _standardize(
        frame,
        unit="cell",
        radius="eps",
        pairs="edges",
        opened="open",
        closed="closed",
    )


def _load_series() -> dict[str, pd.DataFrame]:
    """Select the exact imaging and MC1 scHi-C experiments for all rows."""
    drosophila = pd.read_csv(DROSOPHILA_PATH)
    takei = pd.read_csv(TAKEI_PATH)
    hafner = pd.read_csv(HAFNER_PATH)
    lee = pd.read_csv(LEE_PATH)
    result: dict[str, pd.DataFrame] = {}

    for series, replicate in (("orca700_rep1", "10kb_rpt1"), ("orca700_rep2", "10kb_rpt2")):
        selected = drosophila[
            drosophila.dataset.eq("Drosophila ORCA native")
            & drosophila.region.eq("700 kb")
            & drosophila.replicate.eq(replicate)
        ]
        result[series] = _standardize(
            selected, unit="cell", radius="radius_nm", pairs="n_pairs",
            opened="n_open_triples", closed="n_closed_triples",
        )
    result["orca130_rep1"] = _load_native_orca()

    for series, region in (("ulianov700", "700 kb"), ("ulianov130", "130 kb")):
        selected = drosophila[
            drosophila.dataset.eq("Drosophila scHi-C")
            & drosophila.region.eq(region)
            & drosophila.contact_class.eq("all")
            & drosophila.min_count.eq(1)
            & drosophila.radius_nm.eq(100)
        ]
        if selected.cell.nunique() != 20 or len(selected) != 20:
            raise AssertionError(f"Unexpected Ulianov cohort for {region}")
        result[series] = _standardize(
            selected, unit="cell", radius=None, pairs="n_pairs",
            opened="n_open_triples", closed="n_closed_triples",
        )

    for series, replicate in (("takei_rep1", 1), ("takei_rep2", 2)):
        selected = takei[takei.replicate.eq(replicate)].copy()
        if selected.roi.nunique() != 20 or set(selected.haplotype.unique()) != {0, 1}:
            raise AssertionError(f"Takei replicate {replicate} lacks the expected ROI/haplotypes")
        # A cell/haplotype trace ID recurs across ROIs. ROI/haplotype traces
        # are separate summarization units, not independent biological samples;
        # no contacts or triples are ever linked across ROIs.
        selected["roi_trace_id"] = "ROI" + selected.roi.astype(str) + ":" + selected.trace_id.astype(str)
        result[series] = _standardize(
            selected, unit="roi_trace_id", radius="radius_nm", pairs="edges",
            opened="open_triples", closed="closed_triples",
        )

    lee_common = (
        lee.group.eq("ESC")
        & lee.contact_class.eq("all")
        & lee.min_count.eq(1)
        & lee.min_sep.eq(1)
    )
    takei_mask = lee.region_key.str.match(r"^Takei25_ROI(?:0[1-9]|1[0-9]|20)$", na=False)
    lee_takei = lee[lee_common & lee.resolution.eq("25 kb") & takei_mask]
    if lee_takei.region_key.nunique() != 20:
        raise AssertionError("Lee--Takei selection does not contain exactly 20 ROIs")
    roi_counts = lee_takei.groupby("cell").size()
    if roi_counts.empty or not roi_counts.eq(20).all():
        raise AssertionError("Each Lee--Takei cell must have exactly 20 regional rows")
    pooled = lee_takei.groupby("cell", as_index=False).agg(
        edges=("edges", "sum"),
        n_open_triples=("n_open_triples", "sum"),
        closed_triples=("closed_triples", "sum"),
    )
    result["lee_takei"] = _standardize(
        pooled, unit="cell", radius=None, pairs="edges",
        opened="n_open_triples", closed="closed_triples",
    )

    for chromosome in ("chr3", "chr6"):
        region = f"Hafner30_{chromosome}"
        selected = hafner[
            hafner.region_key.eq(region)
            & hafner.dataset.eq("Hafner WT 30 kb")
            & hafner.resolution.eq("30 kb")
        ]
        result[f"hafner_{chromosome}"] = _standardize(
            selected, unit="trace_id", radius="radius_nm", pairs="edges",
            opened="open_triples", closed="closed_triples",
        )
        selected = lee[
            lee_common
            & lee.region_key.eq(region)
            & lee.resolution.eq("30 kb")
        ]
        result[f"lee_hafner_{chromosome}"] = _standardize(
            selected, unit="cell", radius=None, pairs="edges",
            opened="n_open_triples", closed="closed_triples",
        )

    if set(result) != set(SERIES):
        raise AssertionError("Loaded series do not match the figure configuration")
    for series, frame in result.items():
        if frame.empty or frame.unit.nunique() < 2:
            raise AssertionError(f"Empty or undersized cohort: {series}")
        if SERIES[series]["modality"] == "imaging":
            if frame.duplicated(["unit", "radius_nm"]).any():
                raise AssertionError(f"Duplicate trace/radius rows: {series}")
        elif frame.unit.duplicated().any():
            raise AssertionError(f"Duplicate scHi-C cells: {series}")
    return result


def run_analysis() -> None:
    """Rebuild the public plotted summary directly from processed data tables."""
    frames = _load_series()
    rows = []
    for series, frame in frames.items():
        config = SERIES[series]
        modality = config["modality"]
        groups = frame.groupby("radius_nm", sort=True) if modality == "imaging" else [(np.nan, frame)]
        for radius, current in groups:
            for metric, _, _ in METRICS:
                values = current[metric].dropna().to_numpy(float)
                if len(values) < 2:
                    raise AssertionError(f"Too few defined values for {series}/{metric}/{radius}")
                rows.append(
                    {
                        "row": config["row"],
                        "series": series,
                        "modality": modality,
                        "statistic": metric,
                        "radius_nm": radius,
                        "min_count": 1 if modality == "schic" else np.nan,
                        "mean": values.mean(),
                        "sd": values.std(ddof=1),
                        "n_units": current.unit.nunique(),
                        "n_defined": len(values),
                    }
                )
    summary = pd.DataFrame(rows)
    validate_summary(summary)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False, float_format="%.17g")
    CAPTION_PATH.write_text(CAPTION + "\n", encoding="utf-8")
    print(f"Saved {len(summary)} plotted summaries to {SUMMARY_PATH}", flush=True)


def validate_summary(summary: pd.DataFrame) -> None:
    """Validate series keys, MC1 provenance, finite summaries, and value ranges."""
    expected = {(series, metric) for series in SERIES for metric, _, _ in METRICS}
    observed = set(zip(summary.series, summary.statistic))
    if observed != expected:
        raise AssertionError("Summary does not contain every configured series/statistic")
    if summary.duplicated(["series", "statistic", "radius_nm"]).any():
        raise AssertionError("Summary contains duplicate series/statistic/radius rows")
    if not np.isfinite(summary[["mean", "sd"]].to_numpy(float)).all():
        raise AssertionError("Summary contains non-finite plotted values")
    if (summary.sd < 0).any() or (summary.n_defined < 2).any():
        raise AssertionError("Summary contains invalid SD or contributing counts")
    if (summary.n_defined > summary.n_units).any():
        raise AssertionError("Defined counts exceed cohort sizes")
    schic = summary[summary.modality.eq("schic")]
    if not schic.min_count.eq(1).all():
        raise AssertionError("All scHi-C summaries must explicitly record min_count = 1")
    if not summary[summary.modality.eq("imaging")].min_count.isna().all():
        raise AssertionError("FISH/ORCA summaries do not have a contact-count threshold")
    counts = summary[summary.statistic.ne("transitivity")]
    if (counts["mean"] < 0).any():
        raise AssertionError("Negative count summaries are not valid")
    transitivity = summary[summary.statistic.eq("transitivity")]
    if not transitivity["mean"].between(0, 1).all():
        raise AssertionError("Transitivity summaries fall outside [0, 1]")
    for row in ROWS:
        if not set(summary[summary.row.eq(row["key"])].series) == set(row["series"]):
            raise AssertionError(f"Unexpected series in row {row['key']}")


def _band(mean: np.ndarray, sd: np.ndarray, metric: str, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Construct non-negative count bands or clip transitivity to [0, 1]."""
    if metric == "transitivity":
        return np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1)
    return np.maximum(mean - sd, floor), mean + sd


def _add_organism_icon(ax: plt.Axes, image: np.ndarray) -> None:
    """Place the organism logo above panel (a), (e), or (i), beside its tag."""
    artist = AnnotationBbox(
        OffsetImage(image, zoom=0.22),
        (-0.105, 1.115),
        xycoords="axes fraction",
        frameon=False,
        box_alignment=(0.5, 0.5),
        pad=0,
        annotation_clip=False,
    )
    ax.add_artist(artist)


def plot_figure() -> None:
    """Plot the validated summary and export PNG, PDF, and SVG."""
    if not SUMMARY_PATH.is_file():
        raise FileNotFoundError(f"Missing summary: {SUMMARY_PATH}; run with --recompute")
    for path in (FLY_ICON_PATH, MOUSE_ICON_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Missing organism icon: {path}")
    summary = pd.read_csv(SUMMARY_PATH)
    validate_summary(summary)
    icons = {"fly": plt.imread(FLY_ICON_PATH), "mouse": plt.imread(MOUSE_ICON_PATH)}

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": STEM,
        }
    )
    fig = plt.figure(figsize=(13.2, 9.2), facecolor="white")
    grid = fig.add_gridspec(
        6, 4,
        height_ratios=(1, 0.18, 1, 0.18, 1, 0.18),
        left=0.075, right=0.99, bottom=0.055, top=0.96,
        wspace=0.42, hspace=0.48,
    )
    panel_letters = iter("abcdefghijkl")
    for row_index, row in enumerate(ROWS):
        axes = []
        for col_index, (metric, ylabel, logy) in enumerate(METRICS):
            ax = fig.add_subplot(grid[2 * row_index, col_index])
            axes.append(ax)
            current = summary[summary.row.eq(row["key"]) & summary.statistic.eq(metric)]
            positive = current.loc[current["mean"] > 0, "mean"].to_numpy(float)
            floor = positive.min() / 3 if logy else 0.0
            for series in row["series"]:
                config = SERIES[series]
                curve = current[current.series.eq(series)]
                if config["modality"] == "imaging":
                    curve = curve.sort_values("radius_nm")
                    x = curve.radius_nm.to_numpy(float)
                    mean = curve["mean"].to_numpy(float)
                    sd = curve.sd.to_numpy(float)
                    lo, hi = _band(mean, sd, metric, floor)
                    ax.fill_between(x, lo, hi, color=config["color"], alpha=0.14, linewidth=0)
                    ax.plot(
                        x, mean, "-", color=config["color"], marker=config["marker"],
                        linewidth=1.15, markersize=4.0, markerfacecolor="white",
                        markeredgewidth=1.0, label=config["label"],
                    )
                else:
                    if len(curve) != 1:
                        raise AssertionError(f"scHi-C reference must be constant: {series}/{metric}")
                    mean = float(curve["mean"].iloc[0])
                    sd = float(curve.sd.iloc[0])
                    lo, hi = _band(np.array([mean]), np.array([sd]), metric, floor)
                    n_cells = int(curve.n_units.iloc[0])
                    ax.axhspan(float(lo[0]), float(hi[0]), color=config["color"], alpha=0.09, linewidth=0)
                    ax.axhline(
                        mean, color=config["color"], linestyle="--", linewidth=1.1,
                        label=f"{config['label']} (n = {n_cells})",
                    )
            if logy:
                ax.set_yscale("log")
                ax.set_ylim(bottom=floor)
            else:
                ax.set_ylim(0, 1.05)
                ax.set_yticks(np.linspace(0, 1, 6))
            ax.set(
                xlim=row["xlim"], xticks=row["xticks"],
                xlabel="Contact radius $r$, nm", ylabel=ylabel,
            )
            ax.tick_params(direction="out", which="both")
            letter = next(panel_letters)
            tag_x = -0.31 if col_index == 0 else -0.23
            ax.text(
                tag_x, 1.075, f"({letter})", transform=ax.transAxes,
                fontsize=11, fontweight="bold", va="bottom", ha="left",
            )
            if col_index == 0:
                _add_organism_icon(ax, icons[row["icon"]])
        legend_ax = fig.add_subplot(grid[2 * row_index + 1, :])
        legend_ax.axis("off")
        handles, labels = axes[0].get_legend_handles_labels()
        legend_ax.legend(
            handles, labels, loc="center", ncol=len(labels), frameon=False,
            handlelength=2.4, columnspacing=1.5, handletextpad=0.6,
        )

    metadata = {
        "png": {"Software": "supplementary_network_statistics.py"},
        "pdf": {"CreationDate": None, "ModDate": None},
        "svg": {"Date": None},
    }
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            FIGURE_DIR / f"{STEM}.{extension}", dpi=300,
            bbox_inches="tight", pad_inches=0.05,
            facecolor="white", metadata=metadata[extension],
        )
    plt.close(fig)
    CAPTION_PATH.write_text(CAPTION + "\n", encoding="utf-8")
    print(f"Saved {FIGURE_DIR / STEM}.png/.pdf/.svg", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompute", action="store_true",
        help="Rebuild the summary from the processed experiment tables",
    )
    args = parser.parse_args()
    if args.recompute or not SUMMARY_PATH.is_file():
        run_analysis()
    plot_figure()


if __name__ == "__main__":
    main()
