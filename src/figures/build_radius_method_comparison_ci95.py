#!/usr/bin/env python3
"""95% bootstrap-CI variants of the two radius method comparison figures.

The original SD figures remain unchanged. Pairs–triples error bars are the
asymmetric 2.5th and 97.5th percentiles of accepted whole-cell bootstrap roots,
conditional on a unique valid intersection. Dip and Correlation have no CI.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import build_radius_method_comparison as base

HERE = Path(__file__).resolve().parent
OUTPUT_TABLE = HERE / "radius_method_estimates_ci95.csv"


def build_results(recompute_correlations: bool = False) -> pd.DataFrame:
    """Add validated asymmetric bootstrap percentile intervals to the base table."""
    table = base.build_results(recompute_correlations)
    estimates = pd.read_csv(HERE / "rc_q_estimates.csv").set_index("comparison_id")
    table["ci_low_nm"] = np.nan
    table["ci_high_nm"] = np.nan
    table["n_bootstrap"] = np.nan
    table["n_bootstrap_valid"] = np.nan
    for index, row in table[table.method.eq("Pairs–triples")].iterrows():
        source = estimates.loc[row.source_id]
        assert source.status == "unique_valid"
        assert source.uncertainty_condition == "conditional on unique valid intersection"
        table.at[index, "ci_low_nm"] = source.rc_ci_low_nm
        table.at[index, "ci_high_nm"] = source.rc_ci_high_nm
        table.at[index, "n_bootstrap"] = int(source.n_bootstrap)
        table.at[index, "n_bootstrap_valid"] = int(source.n_bootstrap_unique_valid)
    pairs = table[table.method.eq("Pairs–triples")]
    assert len(pairs) == 4
    assert np.isfinite(pairs[["ci_low_nm", "ci_high_nm"]]).all().all()
    assert (pairs.ci_low_nm <= pairs.radius_nm).all()
    assert (pairs.radius_nm <= pairs.ci_high_nm).all()
    assert (pairs.n_bootstrap == 1000).all()
    table.to_csv(OUTPUT_TABLE, index=False, float_format="%.12g")
    return table


def axis_spec(table: pd.DataFrame) -> tuple[float, np.ndarray]:
    largest = table.radius_nm.copy()
    has_ci = table.ci_low_nm.notna() & table.ci_high_nm.notna()
    largest.loc[has_ci] = table.loc[has_ci, "ci_high_nm"]
    upper = max(150, int(math.ceil(float(largest.max()) * 1.12 / 50.0) * 50))
    step = 50 if upper <= 400 else 100
    return upper, np.arange(0, upper + 1, step)


def interval_error(row: pd.Series):
    if pd.isna(row.ci_low_nm) or pd.isna(row.ci_high_nm):
        return None
    return np.array([
        [max(0.0, row.radius_nm - row.ci_low_nm)],
        [max(0.0, row.ci_high_nm - row.radius_nm)],
    ])


def plot_table_figure(table: pd.DataFrame):
    """Save the table/scatter variant under a separate CI95 filename."""
    base.setup_style()
    plt.rcParams.update({"axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42})
    entries, n = base.row_layout(table)
    fig = plt.figure(figsize=(8.2, 5.25))
    table_ax = fig.add_axes([0.035, 0.14, 0.57, 0.72])
    plot_ax = fig.add_axes([0.665, 0.18, 0.305, 0.66])
    table_ax.set_xlim(0, 1)
    table_ax.set_ylim(-1.6, n + 0.8)
    table_ax.axis("off")
    plot_ax.set_ylim(-1.6, n + 0.8)

    table_ax.text(0, n + 0.25, "Method / dataset", fontsize=8, fontweight="bold", va="bottom")
    table_ax.text(0.75, n + 0.25, "$r$ (nm)", fontsize=8, fontweight="bold", ha="right", va="bottom")
    table_ax.text(0.86, n + 0.25, "$q$", fontsize=8, fontweight="bold", ha="right", va="bottom")
    table_ax.text(0.98, n + 0.25, "$\\rho$", fontsize=8, fontweight="bold", ha="right", va="bottom")
    table_ax.plot([0, 1], [n, n], color=base.BLACK, lw=0.8, clip_on=False)
    for entry in entries:
        y = entry["y"]
        if entry["kind"] == "header":
            table_ax.text(0, y, entry["label"], fontsize=8.2, fontweight="bold", va="center")
            table_ax.plot([0, 1], [y - 0.58, y - 0.58], color="#D8D8D8", lw=0.55)
            continue
        row = table.loc[entry["index"]]
        color = base.METHOD_COLORS[row.method]
        table_ax.text(0.018, y, entry["label"], fontsize=7.25, va="center")
        table_ax.text(0.75, y, f"{row.radius_nm:.1f}", fontsize=7.4, ha="right", va="center")
        table_ax.text(0.86, y, "—" if pd.isna(row.q) else f"{row.q:.3f}",
                      fontsize=7.4, ha="right", va="center")
        table_ax.text(0.98, y, "—" if pd.isna(row.spearman_rho) else f"{row.spearman_rho:.3f}",
                      fontsize=7.4, ha="right", va="center")
        has_ci = interval_error(row) is not None
        plot_ax.errorbar(
            row.radius_nm, y, xerr=interval_error(row),
            fmt=base.METHOD_MARKERS[row.method], ms=4.6, color=color, ecolor=color,
            elinewidth=1.0, capsize=2.5 if has_ci else 0, capthick=0.85,
            markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.05, zorder=4,
        )
    table_ax.plot([0, 1], [-0.6, -0.6], color=base.BLACK, lw=0.8, clip_on=False)
    upper, ticks = axis_spec(table)
    plot_ax.set_xlim(0, upper)
    plot_ax.set_xticks(ticks)
    plot_ax.set_yticks([])
    plot_ax.set_xlabel("Radius / FISH threshold (nm)")
    base.clean_axis(plot_ax, grid=None)
    plot_ax.spines["left"].set_visible(False)
    plot_ax.tick_params(axis="y", length=0)
    fig.suptitle("Radius estimates from Pairs–triples, Dip, and Correlation",
                 fontsize=11, fontweight="normal", y=0.985)
    base.method_legend(fig)
    fig.text(0.5, 0.052,
             "Pairs–triples and Correlation: 5-kbp FISH with Lee et al. 2023 pooled mESC scHi-C (94 cells).",
             ha="center", fontsize=6.8)
    fig.text(0.5, 0.022,
             "Error bars: asymmetric 95% whole-cell bootstrap percentile CIs, conditional on unique valid intersections; no CI for Dip or Correlation.",
             ha="center", fontsize=6.8)
    base.save_figure(fig, "fig_radius_methods_table_ci95")


def plot_forest_figure(table: pd.DataFrame):
    """Save the forest variant with r [2.5th, 97.5th percentile] annotations."""
    base.setup_style()
    plt.rcParams.update({"axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42})
    entries, n = base.row_layout(table)
    fig = plt.figure(figsize=(8.2, 5.35))
    ax = fig.add_axes([0.36, 0.16, 0.37, 0.66])
    ax.set_ylim(-1.7, n + 0.6)
    upper, ticks = axis_spec(table)
    ax.set_xlim(0, upper)
    for entry in entries:
        y = entry["y"]
        if entry["kind"] == "header":
            ax.text(-0.94, y, entry["label"], transform=ax.get_yaxis_transform(),
                    fontsize=8.2, fontweight="bold", ha="left", va="center", clip_on=False)
            ax.axhline(y - 0.58, color="#E2E2E2", lw=0.55, zorder=0)
            continue
        row = table.loc[entry["index"]]
        color = base.METHOD_COLORS[row.method]
        has_ci = interval_error(row) is not None
        ax.errorbar(
            row.radius_nm, y, xerr=interval_error(row),
            fmt=base.METHOD_MARKERS[row.method], ms=4.8, color=color, ecolor=color,
            elinewidth=1.05, capsize=2.7 if has_ci else 0, capthick=0.9,
            markerfacecolor="white", markeredgecolor=color,
            markeredgewidth=1.05, zorder=4,
        )
        ax.text(-0.92, y, entry["label"], transform=ax.get_yaxis_transform(),
                fontsize=7.25, ha="left", va="center", clip_on=False)
        value = (f"{row.radius_nm:.1f} [{row.ci_low_nm:.1f}, {row.ci_high_nm:.1f}]"
                 if has_ci else f"{row.radius_nm:.1f}; CI unavailable")
        ax.text(1.06, y, value, transform=ax.get_yaxis_transform(), fontsize=7.1,
                ha="left", va="center", clip_on=False)
    ax.text(1.06, n + 0.1, "$r$ [95% CI] (nm)", transform=ax.get_yaxis_transform(),
            fontsize=8, fontweight="bold", ha="left", va="bottom", clip_on=False)
    ax.axhline(-0.6, color=base.BLACK, lw=0.8)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.set_xlabel("Radius / FISH threshold (nm)")
    base.clean_axis(ax, grid=None)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.suptitle("Radius estimates and 95% bootstrap confidence intervals",
                 fontsize=11, fontweight="normal", y=0.985)
    base.method_legend(fig, open_markers=True)
    fig.text(0.5, 0.052,
             "Pairs–triples and Correlation: 5-kbp FISH with Lee et al. 2023 pooled mESC scHi-C (94 cells).",
             ha="center", fontsize=6.8)
    fig.text(0.5, 0.022,
             "Error bars: conditional 95% whole-cell bootstrap percentile CIs where available; pooled Dip fits and Correlation optima have no CI.",
             ha="center", fontsize=6.8)
    base.save_figure(fig, "fig_radius_methods_forest_ci95")


def main(recompute_correlations: bool = False):
    table = build_results(recompute_correlations)
    plot_table_figure(table)
    plot_forest_figure(table)
    print(table[["method", "dataset", "radius_nm", "ci_low_nm", "ci_high_nm"]].to_string(index=False))
    return table


if __name__ == "__main__":
    main(recompute_correlations=False)
