#!/usr/bin/env python3
"""Build the finalized Figure 4 from the supplied figure_4 reference."""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT_DIR = ROOT / "results" / "figures"
SOURCE_OUTPUT = ROOT / "results" / "source_data"
sys.path.insert(0, str(HERE))

import build_dip_curve_versions as workflow  # noqa: E402
from plot_style import PALETTE, add_organism_icon  # noqa: E402

THEORY_LABEL = "Looped-polymer theory\n(Polovnikov & Starkov, 2026)"
MOUSE_ZOOM = 0.20
ROW_HSPACE = 0.48


def add_bottom_legend(ax) -> None:
    handles = [
        Line2D([], [], color=PALETTE["p_of_s"], lw=1.35, label="Experiment"),
        Line2D([], [], color=PALETTE["dip"], lw=1.35, ls="--", label=THEORY_LABEL),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.02),
              frameon=False, fontsize=9.6, handlelength=2.0, handletextpad=0.6,
              labelspacing=0.45, borderaxespad=0.1)


def build_figure() -> dict[str, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_OUTPUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(HERE / "radius_method_estimates_ci95.csv")
    table = table[~table.dataset.str.startswith("Jensen et al. 2025")].reset_index(drop=True)
    assert len(table) == 8
    assert table.groupby("method").size().to_dict() == {
        "Pairs–triples": 3, "Dip": 2, "Correlation": 3,
    }
    table.to_csv(SOURCE_OUTPUT / "fig4_source_data.csv", index=False)
    dip_data = workflow.load_dip_curves()
    pd.concat([dip_data[key]["curves"] for key in workflow.DIP_KEYS], ignore_index=True).to_csv(
        SOURCE_OUTPUT / "fig4_dip_curve_source_data.csv", index=False
    )

    base = workflow.base
    base.setup_style()
    base.plt.rcParams.update({"axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig = base.plt.figure(figsize=(8.2, 7.15))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], left=0.04, right=0.96,
                             top=0.92, bottom=0.06, hspace=ROW_HSPACE)
    workflow.draw_radius_forest_top(fig, outer[0], table)
    forest_ax = fig.axes[-1]
    forest_ax.axvline(90, color="#606060", lw=1.1, ls=(0, (4, 2.5)), zorder=1)
    forest_ax.text(82, forest_ax.get_ylim()[1] - 1.05,
                   "PNAS estimate: $\\approx 90$ nm\n(Polovnikov & Starkov, 2026)",
                   fontsize=8.8, color="#505050", ha="right", va="center",
                   linespacing=1.1, zorder=5)
    add_organism_icon(forest_ax, "mouse", xy=(0.97, 0.98), zoom=MOUSE_ZOOM)
    fig.suptitle("(a)\nCapture-radius estimates", fontsize=14, fontweight="normal", y=0.985)

    bottom = outer[1].subgridspec(1, 5, width_ratios=[0.18, 1.2, 0.2, 1.2, 0.62], wspace=0)
    for index, key in enumerate(workflow.DIP_KEYS):
        ax = fig.add_subplot(bottom[0, [1, 3][index]])
        ax.set_box_aspect(1)
        workflow.draw_dip_panel(ax, dip_data, key, panel_tag=chr(98 + index),
                                show_legend=False, centered_panel_tag=True)
        if index == 0:
            add_bottom_legend(ax)
            add_organism_icon(ax, "mouse", xy=(0.03, 0.96), zoom=MOUSE_ZOOM,
                              box_alignment=(0.0, 1.0))
        else:
            add_organism_icon(ax, "mouse", zoom=MOUSE_ZOOM)

    paths: dict[str, Path] = {}
    for extension in ("png", "pdf", "svg"):
        path = OUTPUT_DIR / f"fig4_alt_methods.{extension}"
        fig.savefig(path, dpi=400 if extension == "png" else None,
                    bbox_inches="tight", pad_inches=0.04)
        assert path.is_file() and path.stat().st_size > 0
        paths[extension] = path
    fig.savefig(OUTPUT_DIR / "fig4_alt_methods_preview.png", dpi=160,
                bbox_inches="tight", pad_inches=0.04)
    base.plt.close(fig)
    with Image.open(paths["png"]) as image:
        image.verify()
    return paths


if __name__ == "__main__":
    for fmt, output_path in build_figure().items():
        print(f"{fmt.upper()}: {output_path} ({output_path.stat().st_size:,} bytes)")
