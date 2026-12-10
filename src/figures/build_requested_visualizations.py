#!/usr/bin/env python3
"""Publication figures for pair/triple, dip, and correlation radius estimands.

All numerical inputs are existing validated analysis products. No estimator is
recomputed here. Figures use the shared CMU Serif style and are exported as
PDF/SVG/400-dpi PNG. Points for the pair/triple method are original q2=q3
intersections; error bars are +/-1 conditional whole-cell bootstrap SD.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ["MPLCONFIGDIR"] = str(HERE / ".mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_style import BLACK, PALETTE, clean_axis as _clean_axis, setup_style

SOURCES = {
    "ours": HERE / "rc_q_estimates.csv",
    "correlation_curves": ROOT / "data" / "processed" / "requested_scatter_plots" / "fish_hic_correlation" / "fish_hic_correlation_curves.csv",
    "correlation_maxima": ROOT / "data" / "processed" / "requested_scatter_plots" / "fish_hic_correlation" / "fish_hic_correlation_maxima.csv",
    "dip": ROOT / "data" / "processed" / "requested_scatter_plots" / "rc_q" / "dip_rc_summary.csv",
    "dip_replicates": ROOT / "data" / "processed" / "requested_scatter_plots" / "rc_q" / "dip_rc_selected_source_estimates.csv",
}
RED = PALETTE["dip"]
BLUE = PALETTE["pairs_triples"]
GREY = "#8A8A8A"
LIGHT_GREY = "#D8D8D8"
PROTOCOL_COLORS = {
    "Nagano_scHi-C": PALETTE["pairs_triples"],
    "scNanoHi-C|all": GREY,
    "scNanoHi-C|direct_only": PALETTE["p_of_s"],
    "Lee_2023_ESC|all": PALETTE["correlation"],
    "scHi-C|all": PALETTE["dip"],
}
PROTOCOL_MARKERS = {
    "Nagano_scHi-C": "o",
    "scNanoHi-C|all": "o",
    "scNanoHi-C|direct_only": "o",
    "Lee_2023_ESC|all": "o",
    "scHi-C|all": "o",
}


def clean_axis(ax, grid=None):
    """Compatibility wrapper; grids are disabled for the shared clean style."""
    _clean_axis(ax)


def panel_label(ax, label):
    ax.text(-0.16, 1.04, label, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="top", ha="left")


def save_figure(fig, stem, manifest):
    paths = {}
    for ext in ("pdf", "svg", "png"):
        path = HERE / f"{stem}.{ext}"
        kwargs = {"dpi": 400} if ext == "png" else {}
        fig.savefig(path, **kwargs)
        paths[ext] = {"path": path.name, "bytes": path.stat().st_size}
    plt.close(fig)
    manifest["figures"][stem] = paths


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def short_dataset(row):
    cid = row.comparison_id
    if cid.startswith("Drosophila|"):
        return {"rep1": "ORCA 700 kb\nreplicate 1", "rep2": "ORCA 700 kb\nreplicate 2",
                "merged": "ORCA 700 kb\nmerged"}[row.fish_group]
    if cid.startswith("Drosophila_130kb|"):
        return "ORCA 130 kb\n2 kb to 10 kb"
    if cid.startswith("Hafner|"):
        return "Hafner 2023\nchr3" if "chr3" in row.region_key else "Hafner 2023\nchr6"
    if cid.startswith("Takei|"):
        return {"rep1": "Takei 2021\nrep1", "rep2": "Takei 2021\nrep2",
                "merged": "Takei 2021\nmerged"}[row.fish_group]
    if cid.startswith("Huang|"):
        return "Huang 2021\n129" if "129 allele" in row.fish_group else "Huang 2021\nCAST"
    if cid.startswith("Murphy|"):
        return "Murphy 2024\nchr6"
    if cid.startswith("Jensen|"):
        return "Jensen 2025\nchr5"
    raise ValueError(cid)


def forest_label(row):
    family = short_dataset(row).replace("\n", " ")
    protocol = {
        "Nagano_scHi-C": "Nagano",
        "scNanoHi-C": "scNano all" if row.contact_class == "all" else "scNano direct",
        "Lee_2023_ESC": "Lee ESC",
        "scHi-C": "pooled scHi-C",
    }[row.hic_protocol]
    return f"{family}  |  {protocol}"


def protocol_key(row):
    if row.hic_protocol == "scNanoHi-C":
        return f"scNanoHi-C|{row.contact_class}"
    if row.hic_protocol == "Nagano_scHi-C":
        return "Nagano_scHi-C"
    return f"{row.hic_protocol}|{row.contact_class}"


def correlation_label(row):
    ref = row.hic_reference_id
    return {
        "ulyanov_pooled_schic": "Pooled scHi-C",
        "lee2023_esc_pooled_schic": "Pooled scHi-C",
        "e14_bulk_wt_merged": "Bulk merged",
        "e14_bulk_wt_1": "Bulk rep1",
        "e14_bulk_wt_2": "Bulk rep2",
    }[ref]


def load_inputs():
    ours = pd.read_csv(SOURCES["ours"])
    ours["estimate_available"] = ours["estimate_available"].astype(str).str.lower().eq("true")
    numeric = ["rc_nm", "q", "bootstrap_rc_sd_nm", "bootstrap_q_sd", "rc_ci_low_nm",
               "rc_ci_high_nm", "q_ci_low", "q_ci_high"]
    for col in numeric:
        ours[col] = pd.to_numeric(ours[col], errors="coerce")
    assert len(ours) == 40 and ours.comparison_id.is_unique
    assert ours.estimate_available.sum() == 36
    valid = ours[ours.estimate_available].copy()
    assert valid[["rc_nm", "q", "bootstrap_rc_sd_nm", "bootstrap_q_sd"]].notna().all().all()
    assert (ours.n_bootstrap == 1000).all()
    ours["dataset_short"] = ours.apply(short_dataset, axis=1)
    ours["forest_label"] = ours.apply(forest_label, axis=1)
    ours["protocol_key"] = ours.apply(protocol_key, axis=1)

    curves = pd.read_csv(SOURCES["correlation_curves"])
    maxima = pd.read_csv(SOURCES["correlation_maxima"])
    assert len(curves) == 960 and len(maxima) == 10
    assert not maxima.optimum_at_grid_boundary.astype(bool).any()
    maxima["reference_short"] = maxima.apply(correlation_label, axis=1)
    curves["reference_short"] = curves.apply(correlation_label, axis=1)

    dip = pd.read_csv(SOURCES["dip"])
    dip = dip[(dip.cell_class == "mESC") & dip.group_key.isin([
        "bonev_replicates", "scnano_replicates", "e14_replicates", "nagano_pooled", "lee_esc_pooled"
    ])].copy()
    dip_reps = pd.read_csv(SOURCES["dip_replicates"])
    dip_reps = dip_reps[dip_reps.group_key.isin(["bonev_replicates", "scnano_replicates", "e14_replicates"])].copy()
    assert len(dip) == 5 and len(dip_reps) == 9
    dip["dip_rc_sd_nm"] = pd.to_numeric(dip.dip_rc_sd_nm, errors="coerce")
    dip["dip_rc_nm"] = pd.to_numeric(dip.dip_rc_nm, errors="coerce")
    for _, row in dip[dip.sample_role.eq("replicate_mean")].iterrows():
        vals = dip_reps.loc[dip_reps.group_key.eq(row.group_key), "dip_Rc_nm"].astype(float)
        assert np.isclose(vals.mean(), row.dip_rc_nm, rtol=1e-10)
        assert np.isclose(vals.std(ddof=1), row.dip_rc_sd_nm, rtol=1e-10)
    assert dip[dip.sample_role.eq("pooled")].dip_rc_sd_nm.isna().all()
    return ours, curves, maxima, dip, dip_reps


def export_tables(ours, maxima, dip):
    ours_columns = {
        "comparison_id": "comparison_id", "analysis_group": "organism_group",
        "fish_dataset": "fish_dataset", "fish_group": "fish_group", "region_label": "region",
        "resolution": "resolution", "hic_label": "hic_reference", "status": "status",
        "rc_nm": "rc_nm", "bootstrap_rc_sd_nm": "rc_sd_nm", "q": "q",
        "bootstrap_q_sd": "q_sd", "rc_ci_low_nm": "rc_ci95_low_nm",
        "rc_ci_high_nm": "rc_ci95_high_nm", "q_ci_low": "q_ci95_low", "q_ci_high": "q_ci95_high",
        "n_bootstrap": "n_bootstrap", "n_bootstrap_unique_valid": "n_bootstrap_unique_valid",
        "unique_valid_fraction": "unique_valid_fraction", "n_fish_units": "n_fish_units",
        "n_hic_cells": "n_hic_cells", "uncertainty_condition": "uncertainty_condition",
        "q_interpretation": "q_interpretation",
    }
    ours_table = ours[list(ours_columns)].rename(columns=ours_columns)
    ours_table.insert(0, "method", "Pairs–triples intersection (ours)")
    ours_table.insert(1, "radius_estimand", "rc_pair_triple_intersection")
    ours_table["rc_error_bar"] = "±1 whole-cell bootstrap SD (ddof=1), conditional on unique valid intersection"
    ours_table["q_error_bar"] = ours_table["rc_error_bar"]
    ours_table.to_csv(HERE / "pairs_triples_rc_q_table.csv", index=False, float_format="%.10g")

    common = []
    for _, r in ours.iterrows():
        common.append({
            "organism": r.analysis_group, "cell_type": "mESC" if r.analysis_group == "mESC" else "Drosophila",
            "dataset": r.fish_dataset, "condition": r.fish_group, "region": r.region_label,
            "hic_reference": r.hic_label, "method": "Pairs–triples intersection (ours)",
            "radius_estimand": "rc_pair_triple_intersection", "radius_nm": r.rc_nm,
            "radius_sd_nm": r.bootstrap_rc_sd_nm, "q": r.q, "q_sd": r.bootstrap_q_sd,
            "correlation_coefficient": np.nan, "correlation_type": "", "status": r.status,
            "uncertainty": "whole-cell bootstrap SD; conditional on unique valid intersection" if r.estimate_available else "not available",
            "n_replicates_or_cells": r.n_hic_cells, "boundary_flag": False,
            "source_id": r.comparison_id,
        })
    for _, r in maxima.iterrows():
        organism = "Drosophila" if r.system_id.startswith("drosophila") else "mESC"
        common.append({
            "organism": organism, "cell_type": organism, "dataset": r.fish_label,
            "condition": r.fish_label, "region": r.system_label, "hic_reference": r.hic_reference_label,
            "method": "FISH–Hi-C maximum-correlation threshold", "radius_estimand": "contact_threshold_at_max_spearman_rho",
            "radius_nm": r.optimal_threshold_nm, "radius_sd_nm": np.nan, "q": np.nan, "q_sd": np.nan,
            "correlation_coefficient": r.max_spearman_rho, "correlation_type": "Spearman rho; raw unbalanced Hi-C counts",
            "status": "optimum_on_50–1000_nm_grid_10_nm_step", "uncertainty": "not computed; descriptive optimum",
            "n_replicates_or_cells": r.n_traces, "boundary_flag": bool(r.optimum_at_grid_boundary), "source_id": r.curve_id,
        })
    for _, r in dip.iterrows():
        label = str(r.group_label).replace("\n", " ")
        common.append({
            "organism": "mESC", "cell_type": "mESC", "dataset": label, "condition": r.sample_role,
            "region": "genome-wide scaling", "hic_reference": label, "method": "Polovnikov dip",
            "radius_estimand": "dip_Rc_sqrt_1350_v0kb", "radius_nm": r.dip_rc_nm,
            "radius_sd_nm": r.dip_rc_sd_nm, "q": np.nan, "q_sd": np.nan,
            "correlation_coefficient": np.nan, "correlation_type": "", "status": r.sample_role,
            "uncertainty": "sample SD across independent replicates (ddof=1)" if r.sd_available else "no SD for pooled estimate",
            "n_replicates_or_cells": r.n_replicates if pd.notna(r.n_replicates) else np.nan,
            "boundary_flag": bool(r.boundary_flag), "source_id": r.group_key,
        })
    combined = pd.DataFrame(common)
    combined.to_csv(HERE / "all_methods_radius_q_table.csv", index=False, float_format="%.10g")

    def fnum(value, digits=1):
        return "—" if pd.isna(value) else f"{value:.{digits}f}"
    lines = [
        "# Radius and recovery estimates", "",
        "The three methods estimate different quantities and should not be averaged. SD and descriptive optima are explicitly distinguished.", "",
        "| Organism | Dataset / condition | Hi-C reference | Method | Radius (nm) | SD (nm) | q | q SD | Spearman ρ |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in combined.iterrows():
        lines.append("| {organism} | {dataset}; {condition} | {ref} | {method} | {radius} | {sd} | {q} | {qsd} | {rho} |".format(
            organism=r.organism, dataset=str(r.dataset).replace("|", "/"), condition=str(r.condition).replace("|", "/"),
            ref=str(r.hic_reference).replace("|", "/"), method=r.method,
            radius=fnum(r.radius_nm), sd=fnum(r.radius_sd_nm), q=fnum(r.q, 3), qsd=fnum(r.q_sd, 3),
            rho=fnum(r.correlation_coefficient, 3)))
    (HERE / "all_methods_radius_q_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ours_table, combined


def plot_drosophila_overview(ours, maxima, manifest):
    data = ours[(ours.analysis_group == "Drosophila") & ours.estimate_available].copy()
    order = ["ORCA 700 kb\nreplicate 1", "ORCA 700 kb\nreplicate 2", "ORCA 700 kb\nmerged", "ORCA 130 kb\n2 kb to 10 kb"]
    data["x"] = data.dataset_short.map({v: i for i, v in enumerate(order)})
    data = data.sort_values("x")
    corr = maxima[maxima.system_id.eq("drosophila_A_700kb")].copy()
    corr["x"] = corr.fish_id.map({"ORCA_WT_rpt1": 0.16, "ORCA_WT_rpt2": 1.16})

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.05), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    ax.errorbar(data.x - 0.08, data.rc_nm, yerr=data.bootstrap_rc_sd_nm, fmt="o", ms=5,
                color=BLACK, ecolor=BLACK, elinewidth=1, capsize=3, capthick=0.9,
                markerfacecolor="white", markeredgewidth=1.2, label="Pairs–triples (ours)", zorder=4)
    ax.scatter(corr.x, corr.optimal_threshold_nm, marker="*", s=100, color=RED,
               edgecolor="white", linewidth=0.5, label="Maximum-correlation threshold", zorder=5)
    for _, r in corr.iterrows():
        ax.annotate(f"{r.optimal_threshold_nm:.0f} nm\nρ = {r.max_spearman_rho:.3f}",
                    (r.x, r.optimal_threshold_nm), xytext=(10, -28), textcoords="offset points",
                    fontsize=7, color=RED, ha="center")
    ax.set_xticks(range(4), order)
    ax.set_ylabel(r"Radius / $r_c$ (nm)")
    ax.set_ylim(80, 320)
    ax.set_title("Radius estimates")
    clean_axis(ax)
    panel_label(ax, "A")
    ax.legend(loc="lower left", handletextpad=0.4, borderaxespad=0.2)

    ax = axes[1]
    ax.errorbar(data.x, data.q, yerr=data.bootstrap_q_sd, fmt="o", ms=5, color=BLACK,
                ecolor=BLACK, elinewidth=1, capsize=3, capthick=0.9,
                markerfacecolor="white", markeredgewidth=1.2, zorder=4)
    for _, r in data.iterrows():
        ax.annotate(f"{r.q:.3f}", (r.x, r.q), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(range(4), order)
    ax.set_ylabel("Operational recovery, $q$")
    ax.set_ylim(0, 0.48)
    ax.set_title("Pair/triple intersection")
    clean_axis(ax)
    panel_label(ax, "B")
    fig.suptitle("Drosophila: dataset-level estimates", fontsize=11, fontweight="bold", y=1.02)
    fig.text(0.5, -0.06, "Points are original estimates; error bars are ±1 whole-cell bootstrap SD. ρ: Spearman correlation with pooled scHi-C.",
             ha="center", fontsize=7.2)
    fig.tight_layout(w_pad=2.1)
    save_figure(fig, "option1_Drosophila_radius_overview", manifest)


def plot_mesc_overview(ours, maxima, dip, dip_reps, manifest):
    selected = ours[(ours.analysis_group == "mESC") & ours.estimate_available &
                    ours.hic_protocol.eq("Lee_2023_ESC")].copy()
    order = ["Hafner 2023\nchr3", "Hafner 2023\nchr6", "Takei 2021\nrep1", "Takei 2021\nrep2",
             "Takei 2021\nmerged", "Huang 2021\n129", "Huang 2021\nCAST", "Murphy 2024\nchr6", "Jensen 2025\nchr5"]
    selected["x"] = selected.dataset_short.map({v: i for i, v in enumerate(order)})
    selected = selected.sort_values("x")
    corr = maxima[maxima.hic_reference_id.eq("lee2023_esc_pooled_schic")].copy()
    corr["x"] = corr.system_id.map({"mESC_chr3": 0.15, "mESC_chr6": 1.15})

    fig, axes = plt.subplots(2, 2, figsize=(7.15, 6.1))
    ax = axes[0, 0]
    ax.errorbar(selected.x - 0.07, selected.rc_nm, yerr=selected.bootstrap_rc_sd_nm, fmt="D", ms=4,
                color=BLUE, ecolor=BLUE, elinewidth=0.9, capsize=2.5, capthick=0.8,
                markerfacecolor="white", markeredgewidth=1.0, label="Pairs–triples (ours), Lee ESC", zorder=4)
    ax.scatter(corr.x, corr.optimal_threshold_nm, marker="*", s=85, color=RED,
               edgecolor="white", linewidth=0.45, label="Maximum-correlation threshold", zorder=5)
    for _, r in corr.iterrows():
        offset = (14, -31) if r.system_id == "mESC_chr3" else (0, 9)
        ax.annotate(f"{r.optimal_threshold_nm:.0f} nm\nρ = {r.max_spearman_rho:.3f}",
                    (r.x, r.optimal_threshold_nm), xytext=offset, textcoords="offset points",
                    fontsize=6.8, color=RED, ha="center")
    ax.set_xticks(range(len(order)), order, rotation=42, ha="right")
    ax.set_ylabel(r"Radius / $r_c$ (nm)")
    ax.set_ylim(20, 390)
    ax.set_title("Matched FISH datasets")
    clean_axis(ax)
    panel_label(ax, "A")
    ax.legend(loc="lower left")

    ax = axes[0, 1]
    ax.errorbar(selected.x, selected.q, yerr=selected.bootstrap_q_sd, fmt="D", ms=4,
                color=BLUE, ecolor=BLUE, elinewidth=0.9, capsize=2.5, capthick=0.8,
                markerfacecolor="white", markeredgewidth=1.0, zorder=4)
    ax.set_xticks(range(len(order)), order, rotation=42, ha="right")
    ax.set_ylabel("Operational recovery, $q$")
    ax.set_ylim(0, 0.43)
    ax.set_title("Pair/triple intersection (ours)")
    clean_axis(ax)
    panel_label(ax, "B")

    ax = axes[1, 0]
    dip_order = ["bonev_replicates", "scnano_replicates", "e14_replicates", "nagano_pooled", "lee_esc_pooled"]
    labels = ["Bonev bulk\nmean of 4", "scNanoHi-C\nmean of 3", "E14 bulk\nmean of 2",
              "Nagano\npooled†", "Lee ESC\npooled†"]
    for i, key in enumerate(dip_order):
        r = dip[dip.group_key.eq(key)].iloc[0]
        reps = dip_reps[dip_reps.group_key.eq(key)]
        if len(reps):
            jitter = np.linspace(-0.12, 0.12, len(reps))
            ax.scatter(i + jitter, reps.dip_Rc_nm.astype(float), s=12, color=LIGHT_GREY,
                       edgecolor=GREY, linewidth=0.35, zorder=3)
        yerr = r.dip_rc_sd_nm if pd.notna(r.dip_rc_sd_nm) else None
        ax.errorbar(i, r.dip_rc_nm, yerr=yerr, fmt="s" if r.sample_role == "replicate_mean" else "D",
                    ms=5, color=BLACK if r.sample_role == "replicate_mean" else RED,
                    ecolor=BLACK if r.sample_role == "replicate_mean" else RED,
                    elinewidth=1, capsize=3 if yerr is not None else 0,
                    markerfacecolor="white", markeredgewidth=1.1, zorder=4)
        ax.annotate(f"{r.dip_rc_nm:.1f}", (i, r.dip_rc_nm), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(range(5), labels)
    ax.set_ylabel(r"Dip $R_c$ (nm)")
    ax.set_ylim(0, 112)
    ax.set_title("Polovnikov dip estimates (mouse only)")
    clean_axis(ax)
    panel_label(ax, "C")
    ax.legend(handles=[Line2D([0], [0], marker="s", color=BLACK, markerfacecolor="white", lw=1, label="Replicate mean ± SD"),
                       Line2D([0], [0], marker="D", color=RED, markerfacecolor="white", lw=0, label="Pooled; no SD"),
                       Line2D([0], [0], marker="o", color=GREY, markerfacecolor=LIGHT_GREY, lw=0, ms=4, label="Individual replicate")],
              loc="upper right", ncol=1)
    ax.text(0.01, 0.97, "† dip $T$ at search boundary", transform=ax.transAxes, fontsize=6.8, va="top")

    ax = axes[1, 1]
    m = maxima[maxima.system_id.str.startswith("mESC")].copy()
    refs = ["lee2023_esc_pooled_schic", "e14_bulk_wt_merged", "e14_bulk_wt_1", "e14_bulk_wt_2"]
    styles = [("Pooled scHi-C", BLACK, "o"), ("Bulk merged", RED, "D"), ("Bulk rep1", GREY, "o"), ("Bulk rep2", "#BDBDBD", "o")]
    offsets = [-0.18, -0.06, 0.06, 0.18]
    for ref, off, (label, color, marker) in zip(refs, offsets, styles):
        sub = m[m.hic_reference_id.eq(ref)].copy()
        sub["x"] = sub.system_id.map({"mESC_chr3": 0, "mESC_chr6": 1}) + off
        ax.scatter(sub.x, sub.optimal_threshold_nm, s=42 if ref != "e14_bulk_wt_merged" else 48,
                   marker=marker, color=color, facecolor="white" if "rep" in ref else color,
                   edgecolor=color, linewidth=0.9, label=label, zorder=4)
        for _, r in sub.iterrows():
            ax.annotate(f"{r.optimal_threshold_nm:.0f}", (r.x, r.optimal_threshold_nm), xytext=(0, 7),
                        textcoords="offset points", fontsize=6.5, ha="center", color=color)
    ax.set_xticks([0, 1], ["Hafner chr3", "Hafner chr6"])
    ax.set_ylabel("Optimal FISH threshold (nm)")
    ax.set_ylim(230, 455)
    ax.set_title("Maximum FISH–Hi-C correlation")
    clean_axis(ax)
    panel_label(ax, "D")
    ax.legend(loc="lower center", ncol=4, columnspacing=0.65, handletextpad=0.3, fontsize=6.2)

    fig.suptitle("mESC: complementary radius estimands", fontsize=11, fontweight="bold", y=1.005)
    fig.text(0.5, -0.025, "Pair/triple error bars: ±1 whole-cell bootstrap SD. Correlation optima are descriptive; no SD was computed.",
             ha="center", fontsize=7.2)
    fig.tight_layout(h_pad=2.5, w_pad=2.4)
    save_figure(fig, "option1_mESC_radius_overview", manifest)


def plot_forest(group, ours, manifest):
    data = ours[(ours.analysis_group == group) & ours.estimate_available].copy()
    if group == "Drosophila":
        order = ["ORCA 700 kb\nreplicate 1", "ORCA 700 kb\nreplicate 2", "ORCA 700 kb\nmerged", "ORCA 130 kb\n2 kb to 10 kb"]
        data["_dataset"] = data.dataset_short.map({v: i for i, v in enumerate(order)})
        data["_protocol"] = 0
        figsize = (7.15, 3.0)
    else:
        dataset_order = ["Hafner 2023\nchr3", "Hafner 2023\nchr6", "Takei 2021\nrep1", "Takei 2021\nrep2",
                         "Takei 2021\nmerged", "Huang 2021\n129", "Huang 2021\nCAST", "Murphy 2024\nchr6", "Jensen 2025\nchr5"]
        protocol_order = {"Nagano_scHi-C": 0, "scNanoHi-C|all": 1, "scNanoHi-C|direct_only": 2, "Lee_2023_ESC|all": 3}
        data["_dataset"] = data.dataset_short.map({v: i for i, v in enumerate(dataset_order)})
        data["_protocol"] = data.protocol_key.map(protocol_order)
        figsize = (7.15, 9.8)
    data = data.sort_values(["_dataset", "_protocol"], ascending=[False, True]).reset_index(drop=True)
    data["y"] = np.arange(len(data))
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})

    # Subtle grouping bands make a long all-dataset forest plot readable.
    if group == "mESC":
        for dataset in sorted(data._dataset.unique()):
            idx = data.index[data._dataset.eq(dataset)]
            if int(dataset) % 2 == 0:
                for ax in axes:
                    ax.axhline(idx.min() - 0.5, color="#EEEEEE", lw=0.45, zorder=0)
        for ax in axes:
            ax.axhline(len(data) - 0.5, color="#EEEEEE", lw=0.45, zorder=0)

    for _, r in data.iterrows():
        color = PROTOCOL_COLORS[r.protocol_key]
        marker = PROTOCOL_MARKERS[r.protocol_key]
        for ax, value, sd in [(axes[0], r.rc_nm, r.bootstrap_rc_sd_nm), (axes[1], r.q, r.bootstrap_q_sd)]:
            ax.errorbar(value, r.y, xerr=sd, fmt=marker, ms=3.8, color=color, ecolor=color,
                        elinewidth=0.8, capsize=2.0, capthick=0.7, markerfacecolor="white",
                        markeredgewidth=0.9, zorder=3)
    axes[0].set_xlabel(r"$r_c$ (nm)")
    axes[1].set_xlabel("Operational recovery, $q$")
    axes[0].set_title("Pair/triple intersection radius")
    axes[1].set_title("Recovery at intersection")
    axes[0].set_yticks(data.y, data.forest_label)
    axes[0].set_ylim(-0.8, len(data) - 0.2)
    axes[0].set_xlim(left=0)
    axes[1].set_xlim(0, max(0.72, float((data.q + data.bootstrap_q_sd).max()) * 1.08))
    for ax in axes:
        clean_axis(ax, grid="x")
        ax.tick_params(axis="y", length=0)
    panel_label(axes[0], "A")
    panel_label(axes[1], "B")
    if group == "mESC":
        handles = [Line2D([0], [0], marker=PROTOCOL_MARKERS[k], color=PROTOCOL_COLORS[k], markerfacecolor="white",
                          lw=0.8, ms=4.5, label=label) for k, label in [
                              ("Nagano_scHi-C", "Nagano scHi-C"), ("scNanoHi-C|all", "scNanoHi-C, all"),
                              ("scNanoHi-C|direct_only", "scNanoHi-C, direct only"), ("Lee_2023_ESC|all", "Lee 2023 ESC")]]
        fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.015), columnspacing=1.2)
    fig.suptitle(f"{group}: all available pair/triple estimates", fontsize=11, fontweight="bold", y=1.035 if group == "mESC" else 1.04)
    fig.text(0.5, -0.025 if group == "mESC" else -0.06,
             "Original estimates with ±1 whole-cell bootstrap SD (1,000 resamples; conditional on a unique valid intersection).",
             ha="center", fontsize=7.2)
    fig.tight_layout(w_pad=1.5)
    save_figure(fig, f"option2_{group}_rc_q_forest_sd", manifest)


def plot_correlation_curves(curves, maxima, manifest):
    systems = [("drosophila_A_700kb", "Drosophila ORCA 700 kb"),
               ("mESC_chr3", "mESC Hafner chr3"), ("mESC_chr6", "mESC Hafner chr6")]
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.85))
    for idx, (ax, (system, title)) in enumerate(zip(axes, systems)):
        sub = curves[curves.system_id.eq(system)]
        max_sub = maxima[maxima.system_id.eq(system)]
        if system.startswith("drosophila"):
            series = [("ORCA_WT_rpt1", BLACK, "Replicate 1", -15),
                      ("ORCA_WT_rpt2", RED, "Replicate 2", 18)]
            for fish_id, color, label, dx in series:
                s = sub[sub.fish_id.eq(fish_id)].sort_values("threshold_nm")
                ax.plot(s.threshold_nm, s.spearman_rho, color=color, lw=1.25, label=label)
                m = max_sub[max_sub.fish_id.eq(fish_id)].iloc[0]
                ax.scatter(m.optimal_threshold_nm, m.max_spearman_rho, marker="*", s=65, color=color,
                           edgecolor="white", linewidth=0.35, zorder=4)
                ax.annotate(f"{m.optimal_threshold_nm:.0f} nm\nρ={m.max_spearman_rho:.3f}",
                            (m.optimal_threshold_nm, m.max_spearman_rho), xytext=(dx, -31),
                            textcoords="offset points", ha="center", fontsize=6.4, color=color,
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.3})
        else:
            refs = [("lee2023_esc_pooled_schic", BLACK, "-", "Pooled scHi-C"),
                    ("e14_bulk_wt_merged", RED, "--", "Bulk merged"),
                    ("e14_bulk_wt_1", GREY, ":", "Bulk rep1"),
                    ("e14_bulk_wt_2", "#B2B2B2", "-.", "Bulk rep2")]
            for ref, color, ls, label in refs:
                s = sub[sub.hic_reference_id.eq(ref)].sort_values("threshold_nm")
                ax.plot(s.threshold_nm, s.spearman_rho, color=color, lw=1.2, ls=ls, label=label)
                m = max_sub[max_sub.hic_reference_id.eq(ref)].iloc[0]
                ax.scatter(m.optimal_threshold_nm, m.max_spearman_rho, marker="*", s=60, color=color,
                           edgecolor="white", linewidth=0.35, zorder=4)
            # Annotate primary scHi-C and merged-bulk optima; all values remain in the table.
            for ref in ["lee2023_esc_pooled_schic", "e14_bulk_wt_merged"]:
                m = max_sub[max_sub.hic_reference_id.eq(ref)].iloc[0]
                offset = (15, 10) if "schic" in ref else (0, -22)
                ax.annotate(f"{m.optimal_threshold_nm:.0f} nm; ρ={m.max_spearman_rho:.3f}",
                            (m.optimal_threshold_nm, m.max_spearman_rho), xytext=offset,
                            textcoords="offset points", ha="center", fontsize=6.4,
                            color=BLACK if "schic" in ref else RED,
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.3})
        lo = float(sub.spearman_rho.min())
        hi = float(max_sub.max_spearman_rho.max())
        span = hi - lo
        ax.set_ylim(lo - 0.08 * span, hi + 0.20 * span)
        ax.set_xlim(50, 1000)
        ax.set_xticks([50, 250, 500, 750, 1000])
        ax.set_xlabel("FISH contact threshold (nm)")
        if idx == 0:
            ax.set_ylabel("Spearman ρ")
        ax.set_title(title)
        clean_axis(ax, grid="both")
        panel_label(ax, chr(65 + idx))
        ax.legend(loc="lower left", fontsize=6.5)
        n_pairs = int(max_sub.n_pairs.iloc[0])
        ax.text(0.99, 0.97, f"{n_pairs:,} locus pairs", transform=ax.transAxes, fontsize=6.5, ha="right", va="top")
    fig.suptitle("FISH contact probability versus raw, unbalanced Hi-C counts", fontsize=10.5, fontweight="bold", y=1.04)
    fig.text(0.5, -0.09, "Stars mark the maximum on the 50–1,000 nm grid (10 nm steps). Optima are descriptive; no confidence intervals were computed.",
             ha="center", fontsize=7.1)
    fig.tight_layout(w_pad=1.6)
    save_figure(fig, "option3_FISH_HiC_correlation_curves", manifest)


def main():
    manifest = {"status": "running", "font": {}, "sources": {}, "figures": {}, "tables": [], "checks": {}}
    family = setup_style()
    ours, curves, maxima, dip, dip_reps = load_inputs()
    ours_table, combined = export_tables(ours, maxima, dip)
    manifest["font"] = {"family": family, "mathtext": "cm", "pdf_fonttype": 42, "svg_fonttype": "none"}
    manifest["sources"] = {key: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)} for key, path in SOURCES.items()}
    manifest["tables"] = ["pairs_triples_rc_q_table.csv", "all_methods_radius_q_table.csv", "all_methods_radius_q_table.md"]
    manifest["checks"] = {
        "ours_rows": int(len(ours)), "ours_valid": int(ours.estimate_available.sum()),
        "ours_unavailable_retained_as_na": int((~ours.estimate_available).sum()),
        "correlation_optima": int(len(maxima)), "mouse_dip_rows": int(len(dip)),
        "combined_rows": int(len(combined)), "drosophila_bulk_correlation_available": False,
        "uncertainty": "Pair/triple: conditional whole-cell bootstrap SD. Dip: sample SD across independent replicates where available. Correlation: no SD.",
        "q_definition": "Operational recovery at the original q2/q3 intersection; not biochemical ligation probability.",
    }
    plot_drosophila_overview(ours, maxima, manifest)
    plot_mesc_overview(ours, maxima, dip, dip_reps, manifest)
    plot_forest("Drosophila", ours, manifest)
    plot_forest("mESC", ours, manifest)
    plot_correlation_curves(curves, maxima, manifest)
    manifest["status"] = "passed"
    (HERE / "requested_visualizations_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "figures": len(manifest["figures"]),
                      "tables": manifest["tables"], "combined_rows": len(combined)}, indent=2))


if __name__ == "__main__":
    main()
