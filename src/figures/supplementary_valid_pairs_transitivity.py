"""Supplementary transitivity curves after valid-pair downsampling.

The calculation matches final_analysis/publication_plots.py: within each cell,
transitivity is averaged across downsampling repeats at each fraction; curves
are means across cells and bands are +/-1 sample standard deviation. Graph
counts are never pooled across cells or repeats. Only the MC1, minimum-
separation = 1 experiments encoded in the packaged tables are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STEM = "figS_valid_pairs_transitivity"
DATA_DIR = ROOT / "data" / "processed" / "downsampling"
DROSOPHILA_PATH = DATA_DIR / "drosophila_schic_downsampling_gcc.csv"
MOUSE_PATH = DATA_DIR / "mouse_schic_downsampling_gcc.csv"
PROVENANCE_PATH = DATA_DIR / "provenance.json"
FLY_ICON_PATH = ROOT / "src" / "figures" / "assets" / "fly_twemoji.png"
MOUSE_ICON_PATH = ROOT / "src" / "figures" / "assets" / "mouse_twemoji.png"
FIGURE_DIR = ROOT / "results" / "figures"
SOURCE_DIR = ROOT / "results" / "source_data"
PROCESSED_SOURCE_DIR = ROOT / "data" / "processed" / "supplementary_figures" / "source_data"
SUMMARY_PATH = SOURCE_DIR / f"{STEM}.csv"
REPLICATES_PATH = PROCESSED_SOURCE_DIR / f"{STEM}_replicates.csv"

FRACTIONS = (1.0, 0.75, 0.5, 0.25)
BLUE, GREEN, PURPLE = "#0072B2", "#009E73", "#CC79A7"
PANELS = [
    {
        "panel": "a",
        "row": 0,
        "col": 0,
        "dataset": "Drosophila Ulianov scHi-C",
        "source": "drosophila",
        "protocol": "Ulianov scHi-C",
        "region": "A_700kb_10kb",
        "title": "700 kb region",
        "n_cells": 20,
        "color": BLUE,
        "icon": "fly",
    },
    {
        "panel": "b",
        "row": 0,
        "col": 1,
        "dataset": "Drosophila Ulianov scHi-C",
        "source": "drosophila",
        "protocol": "Ulianov scHi-C",
        "region": "B_130kb_10kb",
        "title": "130 kb region",
        "n_cells": 20,
        "color": BLUE,
        "icon": "fly",
    },
    {
        "panel": "c",
        "row": 1,
        "col": 0,
        "dataset": "Lee 2023 mESC",
        "source": "mouse",
        "protocol": "Lee 2023 ESC",
        "region": "chr3",
        "title": "chr3",
        "n_cells": 94,
        "color": GREEN,
        "icon": "mouse",
    },
    {
        "panel": "d",
        "row": 1,
        "col": 1,
        "dataset": "Lee 2023 mESC",
        "source": "mouse",
        "protocol": "Lee 2023 ESC",
        "region": "chr6",
        "title": "chr6",
        "n_cells": 94,
        "color": GREEN,
        "icon": "mouse",
    },
    {
        "panel": "e",
        "row": 2,
        "col": 0,
        "dataset": "Lee 2023 mNPC",
        "source": "mouse",
        "protocol": "Lee 2023 NPC",
        "region": "chr3",
        "title": "chr3",
        "n_cells": 188,
        "color": PURPLE,
        "icon": "mouse",
    },
    {
        "panel": "f",
        "row": 2,
        "col": 1,
        "dataset": "Lee 2023 mNPC",
        "source": "mouse",
        "protocol": "Lee 2023 NPC",
        "region": "chr6",
        "title": "chr6",
        "n_cells": 188,
        "color": PURPLE,
        "icon": "mouse",
    },
]
REQUIRED_COLUMNS = {"region", "cell", "frac", "repeat", "gcc"}


def sha256(path: Path) -> str:
    """Return a file checksum without loading a large table into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_packaged_inputs() -> None:
    """Verify that the packaged experiment tables are the documented copies."""
    provenance = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    by_path = {
        item["packaged_path_relative_to_repository"]: item
        for item in provenance["sources"]
    }
    for path in (DROSOPHILA_PATH, MOUSE_PATH):
        relative = path.relative_to(ROOT).as_posix()
        record = by_path[relative]
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise AssertionError(f"Packaged input differs from its provenance record: {path}")


def select_panel(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Select and validate one exact experiment group from a source table."""
    selected = frame[
        frame.region.eq(config["region"]) & frame.protocol.eq(config["protocol"])
    ].copy()
    expected_rows = config["n_cells"] * sum(1 if x == 1 else 5 for x in FRACTIONS)
    if len(selected) != expected_rows:
        raise AssertionError(
            f"Panel {config['panel']} has {len(selected)} source rows; expected {expected_rows}"
        )
    if selected.cell.nunique() != config["n_cells"]:
        raise AssertionError(f"Panel {config['panel']} has an unexpected cell count")
    if set(selected.frac.unique()) != set(FRACTIONS):
        raise AssertionError(f"Panel {config['panel']} has unexpected fractions")
    if selected.duplicated(["cell", "frac", "repeat"]).any():
        raise AssertionError(f"Panel {config['panel']} has duplicate replicate keys")
    repeats = selected.groupby(["cell", "frac"], sort=False).size()
    expected_repeats = repeats.index.get_level_values("frac").map(
        lambda fraction: 1 if fraction == 1 else 5
    )
    if not repeats.to_numpy().tolist() == list(expected_repeats):
        raise AssertionError(f"Panel {config['panel']} has unexpected repeat counts")
    if len(repeats) != config["n_cells"] * len(FRACTIONS):
        raise AssertionError(f"Panel {config['panel']} is missing cell/fraction combinations")
    gcc = selected.gcc.to_numpy(float)
    if np.isinf(gcc).any() or np.nanmin(gcc) < 0 or np.nanmax(gcc) > 1:
        raise AssertionError(f"Panel {config['panel']} has invalid transitivity values")
    return selected


def run_analysis() -> None:
    """Rebuild replicate source data and the plotted summary from packaged CSVs."""
    validate_packaged_inputs()
    drosophila = pd.read_csv(DROSOPHILA_PATH)
    drosophila["protocol"] = "Ulianov scHi-C"
    mouse = pd.read_csv(MOUSE_PATH)
    for name, frame in (("Drosophila", drosophila), ("mouse", mouse)):
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise AssertionError(f"{name} table is missing columns: {sorted(missing)}")

    summary_rows = []
    replicate_tables = []
    for config in PANELS:
        source = drosophila if config["source"] == "drosophila" else mouse
        selected = select_panel(source, config)
        selected.insert(0, "panel", config["panel"])
        selected.insert(1, "dataset", config["dataset"])
        replicate_tables.append(selected)

        # This is deliberately a mean of per-repeat C values, not a ratio of
        # summed graph counts. All-undefined repeat groups remain undefined.
        per_cell = selected.groupby(["cell", "frac"], sort=False).gcc.mean()
        for fraction in FRACTIONS:
            values = per_cell.xs(fraction, level="frac").dropna().to_numpy(float)
            if len(values) < 2 or len(values) > config["n_cells"]:
                raise AssertionError(
                    f"Panel {config['panel']}, fraction {fraction}: too few defined cells"
                )
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1))
            if not np.isfinite([mean, sd]).all():
                raise AssertionError(
                    f"Panel {config['panel']}, fraction {fraction}: non-finite curve"
                )
            summary_rows.append(
                {
                    "panel": config["panel"],
                    "dataset": config["dataset"],
                    "protocol": config["protocol"],
                    "region": config["region"],
                    "fraction": fraction,
                    "C_mean": mean,
                    "C_sd": sd,
                    "n_cells": config["n_cells"],
                    "n_cells_defined": len(values),
                    "n_source_rows": config["n_cells"] * (1 if fraction == 1 else 5),
                }
            )

    summary = pd.DataFrame(summary_rows)
    validate_summary(summary)
    replicates = pd.concat(replicate_tables, ignore_index=True)
    replicates = replicates.sort_values(
        ["panel", "cell", "frac", "repeat"],
        ascending=[True, True, False, True],
        kind="mergesort",
    )
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False, float_format="%.17g")
    replicates.to_csv(REPLICATES_PATH, index=False, float_format="%.17g")
    print(
        f"Saved {len(summary)} summary points from {len(replicates)} replicate rows",
        flush=True,
    )


def validate_summary(summary: pd.DataFrame) -> None:
    """Validate panel design, cohort sizes, fractions, and finite plotted curves."""
    expected_points = len(PANELS) * len(FRACTIONS)
    if len(summary) != expected_points:
        raise AssertionError(f"Summary does not contain exactly {expected_points} points")
    if set(summary.panel) != {config["panel"] for config in PANELS}:
        raise AssertionError("Summary panels do not match the 3 × 2 figure design")
    if summary.duplicated(["panel", "fraction"]).any():
        raise AssertionError("Summary contains duplicate panel/fraction points")
    for config in PANELS:
        current = summary[summary.panel.eq(config["panel"])]
        if len(current) != 4 or set(current.fraction) != set(FRACTIONS):
            raise AssertionError(f"Summary panel {config['panel']} has invalid fractions")
        if not current.n_cells.eq(config["n_cells"]).all():
            raise AssertionError(f"Summary panel {config['panel']} has invalid cohort size")
        if not current.n_cells_defined.between(2, config["n_cells"]).all():
            raise AssertionError(f"Summary panel {config['panel']} has invalid contributing n")
        values = current[["C_mean", "C_sd"]].to_numpy(float)
        if not np.isfinite(values).all() or (current.C_sd < 0).any():
            raise AssertionError(f"Summary panel {config['panel']} has a non-finite curve")


def add_organism_icon(ax: plt.Axes, image: np.ndarray) -> None:
    """Place an organism icon fully inside the upper-right plot corner."""
    artist = AnnotationBbox(
        OffsetImage(image, zoom=0.18),
        (0.97, 0.96),
        xycoords="axes fraction",
        frameon=False,
        box_alignment=(1.0, 1.0),
        pad=0.05,
        annotation_clip=True,
    )
    ax.add_artist(artist)


def plot_figure() -> None:
    """Plot the packaged summary; use --recompute to rebuild it from source CSVs."""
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
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": STEM,
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(8.4, 8.0), sharex=True, sharey=True)
    for config in PANELS:
        ax = axes[config["row"], config["col"]]
        curve = summary[summary.panel.eq(config["panel"])].sort_values("fraction")
        x = curve.fraction.to_numpy(float)
        mean = curve.C_mean.to_numpy(float)
        sd = curve.C_sd.to_numpy(float)
        color = config["color"]
        ax.fill_between(
            x,
            np.clip(mean - sd, 0, 1),
            np.clip(mean + sd, 0, 1),
            color=color,
            alpha=0.16,
            linewidth=0,
        )
        ax.plot(
            x,
            mean,
            "o-",
            color=color,
            linewidth=1.3,
            markersize=4.4,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.1,
        )
        ax.set(
            title=config["title"],
            xlabel="Fraction of valid pairs kept",
            xlim=(1.05, 0.20),
            xticks=FRACTIONS,
            xticklabels=["1", "0.75", "0.5", "0.25"],
            ylim=(0, 0.30),
            yticks=[0, 0.1, 0.2, 0.3],
        )
        if config["col"] == 0:
            ax.set_ylabel("Transitivity $C$")
        ax.text(
            -0.14,
            1.035,
            config["panel"],
            transform=ax.transAxes,
            fontsize=12,
            fontweight="bold",
            va="bottom",
            ha="left",
        )
        ax.tick_params(direction="out", which="both")
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
        add_organism_icon(ax, icons[config["icon"]])

    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="0.25",
                marker="o",
                markerfacecolor="white",
                markeredgecolor="0.25",
                markeredgewidth=1.1,
                linewidth=1.3,
                label="Mean across cells",
            ),
            Patch(color="0.45", alpha=0.16, linewidth=0, label="±1 sample SD"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=2,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.5,
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.985,
        bottom=0.11,
        top=0.95,
        wspace=0.18,
        hspace=0.34,
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "png": {"Software": "supplementary_valid_pairs_transitivity.py"},
        "pdf": {"CreationDate": None, "ModDate": None},
        "svg": {"Date": None},
    }
    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            FIGURE_DIR / f"{STEM}.{extension}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.05,
            facecolor="white",
            metadata=metadata[extension],
        )
    plt.close(fig)
    print(f"Saved {FIGURE_DIR / STEM}.png/.pdf/.svg", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Rebuild source data and summary from the packaged experiment CSVs",
    )
    args = parser.parse_args()
    if args.recompute:
        run_analysis()
    plot_figure()


if __name__ == "__main__":
    main()
