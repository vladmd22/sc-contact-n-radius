#!/usr/bin/env python3
"""Reference-style Pairs–triples, Dip, and Correlation radius figures.

Pairs–triples uses all four validated 5-kbp mESC FISH comparisons against Lee
et al. 2023 pooled ESC scHi-C. Dip uses the cached official Polovnikov fits for
Bonev et al. 2017 and Lee et al. 2023 pooled mNPC scHi-C. Correlation uses the
same four FISH datasets and Lee ESC pool as Pairs–triples.

The default plotting path reloads cached numerical results. Set
RECOMPUTE_CORRELATIONS=True in a notebook, or call main(True), to rebuild the
correlation curves from the processed FISH coordinates and Lee cell-level NPZ
files. No original input is modified.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
# Legacy side-module path removed in the restructured repository.

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from build_requested_visualizations import setup_style, clean_axis, BLACK, RED, BLUE
from plot_style import METHOD_COLORS as SHARED_METHOD_COLORS
corr = None


def correlation_module():
    """Import raw Correlation dependencies only for explicit recomputation."""
    global corr
    if corr is None:
        import importlib
        corr = importlib.import_module('run_fish_hic_correlation')
    return corr

ESTIMATES_CSV = HERE / "radius_method_estimates.csv"
CORRELATION_CURVES_CSV = HERE / "radius_method_correlation_curves.csv"
CORRELATION_MAXIMA_CSV = HERE / "radius_method_correlation_maxima.csv"
METHODS = ["Pairs–triples", "Dip", "Correlation"]
METHOD_COLORS = {method: SHARED_METHOD_COLORS[method] for method in METHODS}
METHOD_MARKERS = {method: "o" for method in METHODS}

PAIR_SPECS = [
    {
        "dataset": "Huang et al. 2021, 129 allele (5 kbp)",
        "grid": "Huang5kb_Sox2",
        "allele": "129",
        "comparison_id": "Huang|129 allele, accession-stratified|Huang5kb_Sox2|Lee_2023_ESC|all|MC1",
        "correlation_id": "Huang5kb_Sox2__129__lee2023_esc_pooled_schic",
    },
    {
        "dataset": "Huang et al. 2021, CAST allele (5 kbp)",
        "grid": "Huang5kb_Sox2",
        "allele": "CAST",
        "comparison_id": "Huang|CAST allele, accession-stratified|Huang5kb_Sox2|Lee_2023_ESC|all|MC1",
        "correlation_id": "Huang5kb_Sox2__CAST__lee2023_esc_pooled_schic",
    },
    {
        "dataset": "Murphy et al. 2024, HoxA chr6 (5 kbp)",
        "grid": "Murphy",
        "allele": None,
        "comparison_id": "Murphy|pooled biological replicates|Murphy|Lee_2023_ESC|all|MC1",
        "correlation_id": "Murphy_HoxA_chr6__pooled_FISH__lee2023_esc_pooled_schic",
    },
    {
        "dataset": "Jensen et al. 2025, chr5 (5 kbp)",
        "grid": "Jensen",
        "allele": None,
        "comparison_id": "Jensen|CARGO-VPR activated|Jensen|Lee_2023_ESC|all|MC1",
        "correlation_id": "Jensen_chr5__CARGO_VPR__lee2023_esc_pooled_schic",
    },
]
DIP_SPECS = [
    ("Bonev et al. 2017, mESC bulk Hi-C", "bonev2017_mesc_mean"),
    ("Lee et al. 2023, mNPC, pooled scHi-C (188 cells)", "lee2023_mnpc_pooled"),
]


def load_pickle(relative: str) -> dict:
    return correlation_module().load_pickle(relative)


def mapping_for_grid(grid_key: str, grids, bins: pd.DataFrame) -> pd.DataFrame:
    """Map Lee 1-kb bins to measured 5-kbp loci by midpoint containment."""
    chromosomes = grids[grid_key + "_chrom"].astype(str)
    starts = grids[grid_key + "_start"].astype(np.int64)
    ends = grids[grid_key + "_end"].astype(np.int64)
    assert len(chromosomes) == len(starts) == len(ends)
    rows = []
    for target_index, (chrom, start, end) in enumerate(zip(chromosomes, starts, ends)):
        hits = bins[(bins.chrom.astype(str) == chrom) &
                    (bins.midpoint >= int(start)) & (bins.midpoint < int(end))]
        assert len(hits) == 5, (grid_key, target_index, chrom, start, end, len(hits))
        for hit in hits.itertuples():
            rows.append({"bin_id": int(hit.bin_id), "target_index": target_index,
                         "original_index": target_index})
    mapping = pd.DataFrame(rows)
    expected_loci = {"Huang5kb_Sox2": 41, "Murphy": 52, "Jensen": 40}[grid_key]
    assert len(starts) == expected_loci
    assert len(mapping) == 5 * expected_loci
    assert not mapping.bin_id.duplicated().any()
    return mapping


def fish_coordinates(spec: dict) -> tuple[np.ndarray, list[str]]:
    """Load the same FISH populations used by the Pairs–triples comparisons."""
    if spec["grid"] == "Huang5kb_Sox2":
        paths = [
            "data/processed/fish/mouse/Huang_2021_engineered_Sox2/"
            "mouse_huang_2021_engineered_sox2_4dnfi2rcyfju_chr3.pkl",
            "data/processed/fish/mouse/Huang_2021_engineered_Sox2/"
            "mouse_huang_2021_engineered_sox2_4dnfi9ke6aii_chr3.pkl",
        ]
        arrays = []
        for path in paths:
            fish = load_pickle(path)
            trace_ids = np.asarray(fish["trace_ids"]).astype(str)
            keep = np.char.endswith(trace_ids, "_" + spec["allele"])
            arrays.append(np.asarray(fish["coordinates_nm"], dtype=np.float64)[keep])
        coordinates = np.concatenate(arrays, axis=0)
        assert coordinates.shape == (1987, 41, 3), coordinates.shape
        return coordinates, paths
    if spec["grid"] == "Murphy":
        paths = [
            "data/processed/fish/mouse/Murphy_2024_HoxA/"
            "mouse_murphy_2024_hoxa_4dnfikv75n54_chr6.pkl",
            "data/processed/fish/mouse/Murphy_2024_HoxA/"
            "mouse_murphy_2024_hoxa_4dnfi7xafwpa_chr6.pkl",
        ]
        fishes = [load_pickle(path) for path in paths]
        pd.testing.assert_frame_equal(
            fishes[0]["loci"].reset_index(drop=True),
            fishes[1]["loci"].reset_index(drop=True),
        )
        coordinates = np.concatenate(
            [np.asarray(fish["coordinates_nm"], dtype=np.float64) for fish in fishes], axis=0
        )
        assert coordinates.shape == (26134, 52, 3), coordinates.shape
        return coordinates, paths
    path = (
        "data/processed/fish/mouse/Jensen_2025_CARGO_VPR/"
        "mouse_jensen_2025_cargo_vpr_4dnfi91mvr51_chr5.pkl"
    )
    coordinates = np.asarray(load_pickle(path)["coordinates_nm"], dtype=np.float64)
    assert coordinates.shape == (2558, 40, 3), coordinates.shape
    return coordinates, [path]


def compute_correlations() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute descriptive Spearman optima on the established 50–1000-nm grid."""
    corr = correlation_module()
    grids = np.load(ROOT / "data" / "processed" / "fish_coordinate_grids.npz", allow_pickle=True)
    bins = pd.read_csv(
        ROOT / "data" / "processed" / "schic" / "mouse_lee2023_1kb_mm10" / "bins.csv.gz",
        usecols=["bin_id", "chrom", "start", "end"],
    )
    bins["midpoint"] = (bins.start + bins.end) / 2.0
    lee_paths = corr.lee_esc_paths()
    assert len(lee_paths) == 94

    curve_rows = []
    maxima_rows = []
    for grid_key in ["Huang5kb_Sox2", "Murphy", "Jensen"]:
        mapping = mapping_for_grid(grid_key, grids, bins)
        pooled, pool_metadata = corr.aggregate_npz_cells(lee_paths, mapping)
        n_loci = len(mapping.target_index.unique())
        assert pooled.shape == (n_loci, n_loci)
        assert pool_metadata["n_cells"] == 94
        for spec in (item for item in PAIR_SPECS if item["grid"] == grid_key):
            coordinates, fish_paths = fish_coordinates(spec)
            counts, denominators, pair_indices, diagnostics = corr.fish_distances_to_threshold_counts(
                coordinates, corr.THRESHOLDS_NM
            )
            assert corr.verify_fish_map_symmetry(counts, denominators, pair_indices, n_loci)
            pair_i, pair_j = pair_indices
            hic_upper = pooled[pair_i, pair_j]
            fixed = (denominators > 0) & np.isfinite(hic_upper)
            assert int(fixed.sum()) >= 3
            x = hic_upper[fixed]
            rhos = []
            for index, threshold in enumerate(corr.THRESHOLDS_NM):
                probabilities = counts[fixed, index] / denominators[fixed]
                rho = float(spearmanr(x, probabilities).statistic)
                assert np.isfinite(rho), (spec["correlation_id"], threshold)
                rhos.append(rho)
                curve_rows.append({
                    "source_id": spec["correlation_id"],
                    "dataset": spec["dataset"],
                    "threshold_nm": int(threshold),
                    "spearman_rho": rho,
                    "n_pairs": int(fixed.sum()),
                    "n_loci": n_loci,
                    "n_traces": int(coordinates.shape[0]),
                    "hic_reference": "Lee et al. 2023 pooled mESC scHi-C (94 cells)",
                })
            rhos = np.asarray(rhos)
            optimum_index = int(rhos.argmax())
            optimum = int(corr.THRESHOLDS_NM[optimum_index])
            tied = corr.THRESHOLDS_NM[rhos == rhos[optimum_index]]
            for row in curve_rows[-len(corr.THRESHOLDS_NM):]:
                row["is_maximum"] = row["threshold_nm"] == optimum
            maxima_rows.append({
                "source_id": spec["correlation_id"],
                "dataset": spec["dataset"],
                "optimal_threshold_nm": optimum,
                "max_spearman_rho": float(rhos[optimum_index]),
                "n_pairs": int(fixed.sum()),
                "n_loci": n_loci,
                "n_traces": int(coordinates.shape[0]),
                "n_thresholds": len(corr.THRESHOLDS_NM),
                "n_tied_optimal_thresholds": len(tied),
                "tied_optimal_thresholds_nm": ";".join(str(int(value)) for value in tied),
                "optimum_at_grid_boundary": optimum_index in (0, len(corr.THRESHOLDS_NM) - 1),
                "fish_sources": ";".join(fish_paths),
                "uncertainty": "SD unavailable; descriptive optimum",
            })
            print(f"Correlation {spec['dataset']}: {optimum} nm, rho={rhos[optimum_index]:.6f}", flush=True)

    curves = pd.DataFrame(curve_rows)
    maxima = pd.DataFrame(maxima_rows)
    assert len(curves) == 4 * len(corr.THRESHOLDS_NM) and len(maxima) == 4
    # Regression against the previously validated Murphy correlation calculation.
    murphy = maxima[maxima.source_id.str.startswith("Murphy_HoxA")].iloc[0]
    assert murphy.optimal_threshold_nm == 70
    assert np.isclose(murphy.max_spearman_rho, 0.434732912687, rtol=0, atol=1e-12)
    curves.to_csv(CORRELATION_CURVES_CSV, index=False, float_format="%.12g")
    maxima.to_csv(CORRELATION_MAXIMA_CSV, index=False, float_format="%.12g")
    return curves, maxima


def load_correlations(recompute: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    if recompute or not CORRELATION_CURVES_CSV.is_file() or not CORRELATION_MAXIMA_CSV.is_file():
        return compute_correlations()
    curves = pd.read_csv(CORRELATION_CURVES_CSV)
    maxima = pd.read_csv(CORRELATION_MAXIMA_CSV)
    assert len(curves) == 384 and len(maxima) == 4
    assert set(maxima.source_id) == {spec["correlation_id"] for spec in PAIR_SPECS}
    assert (curves.groupby("source_id").size() == 96).all()
    murphy = maxima[maxima.source_id.str.startswith("Murphy_HoxA")].iloc[0]
    assert murphy.optimal_threshold_nm == 70
    assert np.isclose(murphy.max_spearman_rho, 0.434732912687, rtol=0, atol=1e-12)
    return curves, maxima


def build_results(recompute_correlations: bool = False) -> pd.DataFrame:
    """Assemble the ten displayed estimates from validated or recomputed inputs."""
    estimates = pd.read_csv(HERE / "rc_q_estimates.csv").set_index("comparison_id")
    dip = pd.read_csv(HERE / "dip_lee2023_bonev2017_parameters.csv").set_index("key")
    _, maxima = load_correlations(recompute_correlations)
    maxima = maxima.set_index("source_id")
    rows = []
    for spec in PAIR_SPECS:
        source = estimates.loc[spec["comparison_id"]]
        assert source.status == "unique_valid" and int(source.n_bootstrap) == 1000
        assert int(source.resolution_kb) == 5 and source.hic_protocol == "Lee_2023_ESC"
        rows.append({
            "method": "Pairs–triples", "dataset": spec["dataset"],
            "radius_nm": source.rc_nm, "sd_nm": source.bootstrap_rc_sd_nm,
            "q": source.q, "q_sd": source.bootstrap_q_sd, "spearman_rho": np.nan,
            "source_id": spec["comparison_id"], "uncertainty": "±1 whole-cell bootstrap SD",
            "boundary_note": "",
        })
    for label, key in DIP_SPECS:
        source = dip.loc[key]
        rows.append({
            "method": "Dip", "dataset": label, "radius_nm": source.dip_Rc_nm,
            "sd_nm": np.nan, "q": np.nan, "q_sd": np.nan, "spearman_rho": np.nan,
            "source_id": key, "uncertainty": "SD unavailable for pooled fit",
            "boundary_note": "dip T at grid boundary" if source.dip_T_boundary else "",
        })
    for spec in PAIR_SPECS:
        source = maxima.loc[spec["correlation_id"]]
        rows.append({
            "method": "Correlation", "dataset": spec["dataset"],
            "radius_nm": source.optimal_threshold_nm, "sd_nm": np.nan,
            "q": np.nan, "q_sd": np.nan, "spearman_rho": source.max_spearman_rho,
            "source_id": spec["correlation_id"], "uncertainty": "SD unavailable; descriptive optimum",
            "boundary_note": "optimum at threshold-grid boundary" if source.optimum_at_grid_boundary else "",
        })
    table = pd.DataFrame(rows)
    assert len(table) == 10
    assert table.groupby("method").size().to_dict() == {
        "Pairs–triples": 4, "Dip": 2, "Correlation": 4,
    }
    assert table.sd_nm.notna().sum() == 4 and table.sd_nm.isna().sum() == 6
    table.to_csv(ESTIMATES_CSV, index=False, float_format="%.12g")
    return table


def row_layout(table: pd.DataFrame):
    entries = []
    for method in METHODS:
        entries.append({"kind": "header", "label": method})
        for index, row in table[table.method.eq(method)].iterrows():
            entries.append({"kind": "data", "index": index, "label": row.dataset})
    n = len(entries)
    for position, entry in enumerate(entries):
        entry["y"] = n - 1 - position
    return entries, n


def axis_spec(table: pd.DataFrame) -> tuple[float, np.ndarray]:
    largest = float((table.radius_nm + table.sd_nm.fillna(0)).max())
    upper = max(150, int(math.ceil(largest * 1.12 / 50.0) * 50))
    step = 50 if upper <= 400 else 100
    return upper, np.arange(0, upper + 1, step)


def save_figure(fig, stem: str):
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(HERE / f"{stem}.{extension}", dpi=400 if extension == "png" else None,
                    bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def method_legend(fig, open_markers: bool = False):
    """Draw a frameless shared method legend with open circular markers."""
    handles = []
    for method in METHODS:
        handles.append(Line2D(
            [0], [0], marker="o", color=METHOD_COLORS[method], lw=0,
            markerfacecolor="white", markeredgecolor=METHOD_COLORS[method],
            markeredgewidth=1.1, ms=5, label=method,
        ))
    fig.legend(handles=handles, loc="upper center", ncol=3,
               bbox_to_anchor=(0.53, 0.92), fontsize=9, frameon=False)


def plot_table_figure(table: pd.DataFrame):
    """Figure 1: numerical table plus radius/threshold scatter with available SD."""
    setup_style()
    plt.rcParams.update({"axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42})
    entries, n = row_layout(table)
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
    table_ax.plot([0, 1], [n, n], color=BLACK, lw=0.8, clip_on=False)
    for entry in entries:
        y = entry["y"]
        if entry["kind"] == "header":
            table_ax.text(0, y, entry["label"], fontsize=8.2, fontweight="bold", va="center")
            table_ax.plot([0, 1], [y - 0.58, y - 0.58], color="#D8D8D8", lw=0.55)
            continue
        row = table.loc[entry["index"]]
        color = METHOD_COLORS[row.method]
        table_ax.text(0.018, y, entry["label"], fontsize=7.25, va="center")
        table_ax.text(0.75, y, f"{row.radius_nm:.1f}", fontsize=7.4, ha="right", va="center")
        table_ax.text(0.86, y, "—" if pd.isna(row.q) else f"{row.q:.3f}",
                      fontsize=7.4, ha="right", va="center")
        table_ax.text(0.98, y, "—" if pd.isna(row.spearman_rho) else f"{row.spearman_rho:.3f}",
                      fontsize=7.4, ha="right", va="center")
        has_sd = pd.notna(row.sd_nm)
        plot_ax.errorbar(
            row.radius_nm, y, xerr=row.sd_nm if has_sd else None,
            fmt=METHOD_MARKERS[row.method], ms=4.6, color=color, ecolor=color,
            elinewidth=1.0, capsize=2.5 if has_sd else 0, capthick=0.85,
            markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.05, zorder=4,
        )
    table_ax.plot([0, 1], [-0.6, -0.6], color=BLACK, lw=0.8, clip_on=False)
    upper, ticks = axis_spec(table)
    plot_ax.set_xlim(0, upper)
    plot_ax.set_xticks(ticks)
    plot_ax.set_yticks([])
    plot_ax.set_xlabel("Radius / FISH threshold (nm)")
    clean_axis(plot_ax, grid=None)
    plot_ax.spines["left"].set_visible(False)
    plot_ax.tick_params(axis="y", length=0)
    fig.suptitle("Radius estimates from Pairs–triples, Dip, and Correlation",
                 fontsize=11, fontweight="normal", y=0.985)
    method_legend(fig)
    fig.text(0.5, 0.052,
             "Pairs–triples and Correlation: 5-kbp FISH with Lee et al. 2023 pooled mESC scHi-C (94 cells).",
             ha="center", fontsize=6.8)
    fig.text(0.5, 0.022,
             "Error bars: ±1 whole-cell bootstrap SD. Dip uses the cached Polovnikov fits; pooled Dip and Correlation have no SD.",
             ha="center", fontsize=6.8)
    save_figure(fig, "fig_radius_methods_table")


def plot_forest_figure(table: pd.DataFrame):
    """Figure 2: forest view emphasizing the available Pairs–triples SD values."""
    setup_style()
    plt.rcParams.update({"axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42})
    entries, n = row_layout(table)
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
        color = METHOD_COLORS[row.method]
        has_sd = pd.notna(row.sd_nm)
        ax.errorbar(
            row.radius_nm, y, xerr=row.sd_nm if has_sd else None,
            fmt=METHOD_MARKERS[row.method], ms=4.8, color=color, ecolor=color,
            elinewidth=1.05, capsize=2.7 if has_sd else 0, capthick=0.9,
            markerfacecolor="white", markeredgecolor=color,
            markeredgewidth=1.05, zorder=4,
        )
        ax.text(-0.92, y, entry["label"], transform=ax.get_yaxis_transform(),
                fontsize=7.25, ha="left", va="center", clip_on=False)
        value = f"{row.radius_nm:.1f} ± {row.sd_nm:.1f}" if has_sd else f"{row.radius_nm:.1f}; SD unavailable"
        ax.text(1.06, y, value, transform=ax.get_yaxis_transform(), fontsize=7.1,
                ha="left", va="center", clip_on=False)
    ax.text(1.06, n + 0.1, "$r$ ± SD (nm)", transform=ax.get_yaxis_transform(),
            fontsize=8, fontweight="bold", ha="left", va="bottom", clip_on=False)
    ax.axhline(-0.6, color=BLACK, lw=0.8)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.set_xlabel("Radius / FISH threshold (nm)")
    clean_axis(ax, grid=None)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.suptitle("Radius estimates and available standard deviations",
                 fontsize=11, fontweight="normal", y=0.985)
    method_legend(fig, open_markers=True)
    fig.text(0.5, 0.052,
             "Pairs–triples and Correlation: 5-kbp FISH with Lee et al. 2023 pooled mESC scHi-C (94 cells).",
             ha="center", fontsize=6.8)
    fig.text(0.5, 0.022,
             "Error bars: ±1 whole-cell bootstrap SD where available; pooled Dip fits and descriptive Correlation optima have no SD.",
             ha="center", fontsize=6.8)
    save_figure(fig, "fig_radius_methods_forest")


def main(recompute_correlations: bool = False):
    table = build_results(recompute_correlations)
    plot_table_figure(table)
    plot_forest_figure(table)
    print(table[["method", "dataset", "radius_nm", "sd_nm", "q", "spearman_rho"]].to_string(index=False))
    return table


if __name__ == "__main__":
    main(recompute_correlations=True)
