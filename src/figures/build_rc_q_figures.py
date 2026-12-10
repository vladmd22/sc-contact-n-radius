"""Final pairwise r_c/q estimates, whole-cell bootstrap, and PNAS-style figures.

The point is the original pooled additive-count q2/q3 intersection (MC=1,
minimum genomic separation=1). Intervals are 2.5/97.5 percentiles conditional
on bootstrap replicates with a unique valid intersection. FISH curves are
resampled jointly across radii; independent experiments use separate Hi-C cell
resampling. Original no-solution comparisons remain NA.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "src" / "figures"
CACHE_ROOT = ROOT / "data" / "processed"  # canonical per-cell tables (deduplicated)
PER_TRACE_ALIASES = {"Murphy_2024": "murphy_fish_per_trace.csv.gz",
                     "Jensen_2025_CARGO_VPR": "jensen_fish_per_trace.csv.gz"}
CACHE = HERE / "cache"
SUP = ROOT / "data" / "processed" / "supplementary_figures"
MATCHED = ROOT / "data" / "processed" / "matched_recovery"
sys.path.insert(0, str(ROOT / "src" / "analysis"))
sys.path.insert(0, str(ROOT / "src" / "analysis" / "theory"))
import bootstrap_recovery as mr
from recovery import solve_all_intersections

SEED = 20261207
MESC_RADII = mr.MESC_RADII
DROS_RADII = mr.DROS_RADII
PROTOCOLS = [
    ("Nagano_scHi-C", "all"),
    ("scNanoHi-C", "all"),
    ("scNanoHi-C", "direct_only"),
    ("Lee_2023_ESC", "all"),
]


def add_populations():
    """Build only the 22 comparisons absent from matched_recovery."""
    mr.POPULATIONS.clear()
    mr.HIC.clear()
    mr.COMPARISONS.clear()
    fish_metrics = ["edges", "eligible_pairs", "closed_triples", "connected"]

    # Drosophila 2-kb ORCA graph coarsened onto the 10-kb, 130-kb grid.
    dros = pd.read_csv(SUP / "source_data" / "fig07_drosophila_graph_metrics.csv.gz")
    fish = dros[dros.dataset.eq("Drosophila ORCA coarsened") & dros.region.eq("130 kb")].copy()
    assert set(fish.replicate) == {"2kb_rpt1"}
    fish["connected"] = fish.n_closed_triples + fish.n_open_triples
    mr.fish_population("Dros130|2kb_rpt1", fish, ["cell"], DROS_RADII,
                       ["n_pairs", "n_possible_pairs", "n_closed_triples", "connected"])
    hic = dros[dros.dataset.eq("Drosophila scHi-C") & dros.region.eq("130 kb") & dros.radius_nm.eq(100)].copy()
    hic["connected_triples"] = hic.n_closed_triples + hic.n_open_triples
    hic = hic.rename(columns={"n_pairs": "edges", "n_possible_pairs": "possible_pairs",
                              "n_closed_triples": "closed_triples"})
    mr.hic_population("Dros130|scHi-C|all", hic, ["cell"])
    mr.add_comparison("Drosophila_130kb", "Drosophila melanogaster", "ORCA 130 kb, 2 kb coarsened to 10 kb",
                      "2kb_rpt1", "whole trace, all radii jointly", "Drosophila_130kb",
                      "130-kb ORCA region; 2 kb coarsened to 10 kb", "10 kb", 10, "scHi-C", "all",
                      ["Dros130|2kb_rpt1"], "Dros130|scHi-C|all", DROS_RADII, 1)

    # Takei: whole-cell resampling across all 20 ROIs and both haplotypes.
    fish = pd.read_csv(ROOT / "data" / "processed" / "takei_fish_per_trace.csv.gz")
    fish["connected"] = fish.closed_triples + fish.open_triples
    for rep in [1, 2]:
        subset = fish[fish.replicate.eq(rep)]
        mr.fish_population(f"Takei|rep{rep}", subset, ["cell_id"], MESC_RADII, fish_metrics,
                           sampling_group=f"Takei|rep{rep}")
    takei_hic = pd.read_csv(SUP / "cache" / "takei_hic_all_per_cell.csv.gz")
    takei_hic = takei_hic[takei_hic.resolution.eq("25 kb")]
    lee = pd.read_csv(CACHE / "lee2023_esc_per_cell.csv.gz")
    for protocol, contact in PROTOCOLS:
        if protocol == "Lee_2023_ESC":
            subset = lee[lee.region_key.str.startswith("Takei25_ROI")].copy()
            subset["dataset"] = protocol
        else:
            subset = takei_hic[takei_hic.dataset.eq(protocol) & takei_hic.contact_class.eq(contact)]
        hkey = f"Takei25|{protocol}|{contact}"
        mr.hic_population(hkey, subset, ["cell"], pool_regions=True)
        # The three merged non-Lee comparisons are reused from matched_recovery.
        reps = ["rep1", "rep2", "merged"] if protocol == "Lee_2023_ESC" else ["rep1", "rep2"]
        for rep in reps:
            parts = ["Takei|rep1", "Takei|rep2"] if rep == "merged" else [f"Takei|{rep}"]
            mr.add_comparison("Takei", "Mus musculus", "Takei 2021 mESC DNA seqFISH+", rep,
                              "whole cell across 20 ROIs and both haplotypes; replicate-stratified",
                              "Takei25kb_20ROIs", "20 ROIs x 60 loci", "25 kb", 25, protocol, contact,
                              parts, hkey, MESC_RADII, 1)

    # FISH populations reused for the new Lee 2023 comparisons.
    hafner = pd.read_csv(SUP / "cache" / "hafner_wt_trace_metrics.csv.gz")
    hafner["connected"] = hafner.closed_triples + hafner.open_triples
    for region in ["Hafner30_chr3", "Hafner30_chr6"]:
        mr.fish_population(f"Hafner|{region}", hafner[hafner.region_key.eq(region)], ["trace_id"],
                           MESC_RADII, fish_metrics)
        subset = lee[lee.region_key.eq(region)].copy()
        subset["dataset"] = "Lee_2023_ESC"
        hkey = f"Hafner|{region}|Lee_2023_ESC|all"
        mr.hic_population(hkey, subset, ["cell"])
        mr.add_comparison("Hafner", "Mus musculus", "Hafner 2023 WT multiplexed FISH", "WT pooled traces",
                          "whole trace, all radii jointly", region, region.replace("Hafner30_", ""),
                          "30 kb", 30, "Lee_2023_ESC", "all", [f"Hafner|{region}"], hkey, MESC_RADII, 1)

    huang = pd.read_csv(MATCHED / "cache" / "huang_fish_per_trace.csv.gz")
    huang["connected"] = huang.closed_triples + huang.open_triples
    for accession in sorted(huang.accession.unique()):
        for allele in ["129", "CAST"]:
            subset = huang[huang.accession.eq(accession) & huang.allele.eq(allele)]
            mr.fish_population(f"Huang|{accession}|{allele}", subset, ["cell_id"], MESC_RADII,
                               fish_metrics, sampling_group=f"Huang|{accession}")
    subset = lee[lee.region_key.eq("Huang5kb_Sox2")].copy()
    subset["dataset"] = "Lee_2023_ESC"
    mr.hic_population("Huang|Lee_2023_ESC|all", subset, ["cell"])
    for allele in ["129", "CAST"]:
        parts = [f"Huang|{acc}|{allele}" for acc in sorted(huang.accession.unique())]
        mr.add_comparison("Huang", "Mus musculus", "Huang 2021 engineered Sox2 multiplexed DNA-FISH",
                          f"{allele} allele, accession-stratified", "whole cell; same cell draw for both alleles",
                          "Huang5kb_Sox2", "Sox2-super-enhancer, 41 reference bins", "5 kb", 5,
                          "Lee_2023_ESC", "all", parts, "Huang|Lee_2023_ESC|all", MESC_RADII, 1)

    # Murphy and Jensen: accession-stratified traces and matched Hi-C grids.
    raw_hic = pd.concat([pd.read_csv(CACHE_ROOT / "murphy_jensen_nagano_hic_per_cell.csv.gz"),
                         pd.read_csv(CACHE_ROOT / "murphy_jensen_scnano_hic_per_cell.csv.gz")], ignore_index=True)
    for family, filename, region, region_label in [
        ("Murphy", "Murphy_2024.csv", "Murphy", "chr6:52.090-52.350 Mb; 52 loci"),
        ("Jensen", "Jensen_2025_CARGO_VPR.csv", "Jensen", "chr5:98.151-98.351 Mb; 40 loci; CARGO-VPR activated"),
    ]:
        fish = pd.read_csv(ROOT / "data" / "processed" / PER_TRACE_ALIASES[Path(filename).stem])
        fish["connected"] = fish.closed_triples + fish.open_triples
        parts = []
        for accession in sorted(fish.accession.unique()):
            name = f"{family}|{accession}"
            mr.fish_population(name, fish[fish.accession.eq(accession)], ["trace_id"], MESC_RADII,
                               fish_metrics, sampling_group=name)
            parts.append(name)
        for protocol, contact in PROTOCOLS:
            if protocol == "Lee_2023_ESC":
                subset = lee[lee.region_key.eq(region)].copy()
                subset["dataset"] = protocol
            else:
                subset = raw_hic[raw_hic.region_key.eq(region) & raw_hic.dataset.eq(protocol) &
                                 raw_hic.contact_class.eq(contact)]
            hkey = f"{family}|{protocol}|{contact}"
            mr.hic_population(hkey, subset, ["cell"])
            label = "pooled biological replicates" if family == "Murphy" else "CARGO-VPR activated"
            dataset = f"{family} {'2024' if family == 'Murphy' else '2025'} multiplexed DNA-FISH"
            mr.add_comparison(family, "Mus musculus", dataset, label,
                              "accession-stratified whole trace, all radii jointly", region, region_label,
                              "5 kb", 5, protocol, contact, parts, hkey, MESC_RADII, 1)
    assert len(mr.COMPARISONS) == 22, len(mr.COMPARISONS)


def original_estimates():
    rows, curves = [], []
    for comp in mr.COMPARISONS:
        f, h, (q2, q3) = mr.original_curves(comp)
        result = solve_all_intersections(comp.radii, q2, q3)
        status, rc, q = mr.bootstrap_status(result)
        row = dict(comp.meta)
        row.update(original_status=status, original_rc_nm=rc, original_q=q,
                   n_intersections=len(result.intersections),
                   n_valid_intersections=len(result.valid_intersections),
                   n_nonfinite_segments=result.n_nonfinite_segments)
        rows.append(row)
        for radius, a, b in zip(comp.radii, q2, q3):
            curves.append(dict(comparison_id=comp.meta["comparison_id"], radius_nm=radius, q2=a, q3=b))
    pd.DataFrame(curves).to_csv(CACHE / "new_original_curves.csv", index=False)
    return rows


def regression_checks(rows):
    new = pd.DataFrame(rows)
    # Separate-replicate Takei intersections must reproduce the established curves.
    reference = pd.read_csv(SUP / "source_data" / "fig01_takei_pooled_intersections.csv")
    reference = reference[reference.region_key.eq("Takei25kb_ALL") & reference.resolution.eq("25 kb") &
                          reference.min_count.eq(1) & reference.fish_replicate.isin(["rep1", "rep2"])].copy()
    current = new[new.family.eq("Takei") & new.fish_group.isin(["rep1", "rep2"]) &
                  ~new.hic_protocol.eq("Lee_2023_ESC")].copy()
    merged = current.merge(reference, left_on=["hic_protocol", "contact_class", "fish_group"],
                           right_on=["dataset", "contact_class", "fish_replicate"], validate="1:1")
    assert len(merged) == 6
    assert np.allclose(merged.original_rc_nm, merged.radius, rtol=1e-12, atol=1e-12)
    assert np.allclose(merged.original_q, merged.q, rtol=1e-12, atol=1e-12)
    # Coarsened ORCA point regression against the previously computed direct curve.
    reference = pd.read_csv(ROOT / "data" / "processed" / "simple_recovery" / "results_min_count_1.csv")
    ref = reference[reference.comparison_id.str.startswith("Drosophila_2to10kb_130kb|")].iloc[0]
    row = new[new.family.eq("Drosophila_130kb")].iloc[0]
    assert np.isclose(row.original_rc_nm, ref.rc_nm, rtol=1e-12, atol=1e-12)
    assert np.isclose(row.original_q, ref.q, rtol=1e-12, atol=1e-12)
    # Lee chr3 is an unchanged-grid regression; chr6 deliberately uses the
    # validated excluded-bin grid and therefore is not equated to the old value.
    reference = pd.read_csv(ROOT / "data" / "processed" / "mouse" / "rc_q_estimates.csv")
    ref = reference[reference.comparison_id.eq("Hafner_WT__chr3__Lee_2023_ESC") &
                    reference.min_count.eq(1)].iloc[0]
    row = new[new.family.eq("Hafner") & new.region_key.eq("Hafner30_chr3") &
              new.hic_protocol.eq("Lee_2023_ESC")].iloc[0]
    assert np.isclose(row.original_rc_nm, ref.rc_nm, rtol=1e-12, atol=1e-12)
    assert np.isclose(row.original_q, ref.q, rtol=1e-12, atol=1e-12)
    print("Original-point regressions passed: 6 Takei + 1 Drosophila + 1 Lee/Hafner chr3", flush=True)


def run_bootstrap(rows, n_bootstrap):
    fish_boot = {}
    fish_seeds = {}
    for name in sorted({part for comp in mr.COMPARISONS for part in comp.fish_parts}):
        population = mr.POPULATIONS[name]
        fish_seeds[name] = mr.stable_seed(population.sampling_group)
        fish_boot[name] = mr.sample_counts(population, n_bootstrap)
        print("Bootstrap FISH", name, population.n, "units", flush=True)
    hic_boot = {}
    hic_seeds = {}
    for name in sorted({comp.hic_key for comp in mr.COMPARISONS}):
        hic_seeds[name] = mr.stable_seed(mr.HIC[name].sampling_group)
        hic_boot[name] = mr.sample_counts(mr.HIC[name], n_bootstrap)
        print("Bootstrap Hi-C", name, mr.HIC[name].n, "cells", flush=True)
    originals = {row["comparison_id"]: row for row in rows}
    estimates, replicates = [], []
    for index, comp in enumerate(mr.COMPARISONS):
        f = sum((fish_boot[x] for x in comp.fish_parts), np.zeros((n_bootstrap, len(comp.radii), 4)))
        h = hic_boot[comp.hic_key][:, 0, :]
        q2 = h[:, 0, None] / f[:, :, 0] * f[:, :, 1] / h[:, 1, None]
        q3 = np.divide(h[:, 2, None] * f[:, :, 3], h[:, 3, None] * f[:, :, 2],
                       out=np.full(f.shape[:2], np.nan), where=(f[:, :, 2] > 0) & (h[:, 3, None] > 0))
        rc_values, q_values = [], []
        counts = {"unique_valid": 0, "no_valid_intersection": 0, "nonunique_valid": 0}
        for b in range(n_bootstrap):
            result = solve_all_intersections(comp.radii, q2[b], q3[b])
            status, rc, q = mr.bootstrap_status(result)
            counts[status] += 1
            replicates.append(dict(comparison_id=comp.meta["comparison_id"], bootstrap=b, status=status,
                                   rc_nm=rc, q=q, n_intersections=len(result.intersections),
                                   n_valid_intersections=len(result.valid_intersections),
                                   n_nonfinite_segments=result.n_nonfinite_segments))
            if status == "unique_valid":
                rc_values.append(rc)
                q_values.append(q)
        rc_mean, rc_sd, rc_lo, rc_hi = mr.summarize(rc_values)
        q_mean, q_sd, q_lo, q_hi = mr.summarize(q_values)
        row = dict(originals[comp.meta["comparison_id"]])
        row.update(n_bootstrap=n_bootstrap, seed=SEED,
                   fish_bootstrap_seeds=";".join(f"{part}:{fish_seeds[part]}" for part in comp.fish_parts),
                   hic_bootstrap_seed=hic_seeds[comp.hic_key],
                   n_unique_valid=counts["unique_valid"], n_no_valid=counts["no_valid_intersection"],
                   n_nonunique=counts["nonunique_valid"], unique_valid_fraction=counts["unique_valid"] / n_bootstrap,
                   bootstrap_rc_mean_nm=rc_mean, bootstrap_rc_sd_nm=rc_sd,
                   bootstrap_rc_p2_5_nm=rc_lo, bootstrap_rc_p97_5_nm=rc_hi,
                   bootstrap_q_mean=q_mean, bootstrap_q_sd=q_sd,
                   bootstrap_q_p2_5=q_lo, bootstrap_q_p97_5=q_hi,
                   uncertainty_condition="conditional on unique valid intersection",
                   q_interpretation="operational recovery, not biochemical ligation probability")
        estimates.append(row)
        print(f"Roots {index + 1}/22 {comp.meta['comparison_id']} unique={counts['unique_valid']} "
              f"rc={row['original_rc_nm']:.3f} q={row['original_q']:.4f}", flush=True)
    estimates = pd.DataFrame(estimates)
    estimates.to_csv(CACHE / "new_estimates.csv", index=False)
    pd.DataFrame(replicates).to_csv(CACHE / "new_bootstrap_replicates.csv.gz", index=False)
    return estimates


def panel_metadata(row):
    family, region, group = row.family, row.region_key, row.fish_group
    if family == "Hafner":
        panel = "hafner_chr3" if region.endswith("chr3") else "hafner_chr6"
        title = "Hafner et al. 2023 | " + ("chr3" if region.endswith("chr3") else "chr6") + " | 30 kb"
    elif family == "Takei":
        panel = "takei_" + group
        title = "Takei et al. 2021 | " + group + " | 25 kb"
    elif family == "Huang":
        allele = "129" if "129" in group else "CAST"
        panel = "huang_" + allele
        title = "Huang et al. 2021 | " + allele + " | 5 kb"
    elif family == "Murphy":
        panel, title = "murphy", "Murphy et al. 2024 | chr6 | 5 kb"
    elif family == "Jensen":
        panel, title = "jensen", "Jensen et al. 2025 | chr5 | 5 kb"
    elif family == "Drosophila_130kb":
        panel, title = "dros_130", "130 kb | ORCA 2 kb coarsened to 10 kb"
    else:
        panel, title = "dros_700", "700 kb | native 10 kb"
    return pd.Series({"panel_id": panel, "panel_title": title, "analysis_group": "Drosophila" if "Drosophila" in family else "mESC"})


def assemble_table(new):
    old = pd.read_csv(MATCHED / "matched_recovery_estimates.csv")
    old = old[old.min_count.eq(1) & ((old.family.eq("Drosophila")) |
              (old.family.eq("Takei") & old.fish_group.eq("merged whole cells")) |
              old.family.isin(["Hafner", "Huang"]))].copy()
    # Recompute intersection bookkeeping for the reused MC1 comparisons too.
    curves = pd.read_csv(MATCHED / "matched_recovery_original_curves.csv")
    info = []
    for comparison_id in old.comparison_id:
        group = curves[curves.comparison_id.eq(comparison_id)].sort_values("radius_nm")
        assert len(group) in (11, 13)
        result = solve_all_intersections(group.radius_nm, group.q2, group.q3)
        status, rc, q = mr.bootstrap_status(result)
        source = old[old.comparison_id.eq(comparison_id)].iloc[0]
        assert source.original_status == status
        assert np.isclose(source.original_rc_nm, rc, rtol=1e-12, atol=1e-12, equal_nan=True)
        assert np.isclose(source.original_q, q, rtol=1e-12, atol=1e-12, equal_nan=True)
        info.append(dict(comparison_id=comparison_id, n_intersections=len(result.intersections),
                         n_valid_intersections=len(result.valid_intersections),
                         n_nonfinite_segments=result.n_nonfinite_segments))
    old = old.merge(pd.DataFrame(info), on="comparison_id", validate="1:1")
    old["source_comparison_id"] = old.comparison_id
    old.loc[old.family.eq("Takei"), "fish_group"] = "merged"
    new = new.copy()
    new["source_comparison_id"] = new.comparison_id
    old["fish_bootstrap_seeds"] = "reused matched_recovery populations; stable SHA-256 rule"
    old["hic_bootstrap_seed"] = np.nan
    assert len(old) == 18 and len(new) == 22
    table = pd.concat([old, new], ignore_index=True, sort=False)
    table = pd.concat([table, table.apply(panel_metadata, axis=1)], axis=1)
    table["comparison_id"] = table.family + "|" + table.fish_group + "|" + table.region_key + "|" + table.hic_protocol + "|" + table.contact_class + "|MC1"
    assert table.comparison_id.is_unique and len(table) == 40
    table["hic_label"] = table.hic_protocol.map({
        "Nagano_scHi-C": "Nagano scHi-C", "scNanoHi-C": "scNanoHi-C", "Lee_2023_ESC": "Lee 2023 ESC",
        "scHi-C": "Drosophila scHi-C"})
    table["hic_label"] = np.where(table.hic_protocol.eq("scNanoHi-C"),
                                  table.hic_label + " (" + table.contact_class + ")", table.hic_label)
    table = table.rename(columns={"original_status": "status", "original_rc_nm": "rc_nm", "original_q": "q",
                                  "n_unique_valid": "n_bootstrap_unique_valid",
                                  "n_no_valid": "n_bootstrap_no_valid",
                                  "n_nonunique": "n_bootstrap_nonunique"})
    table["rc_ci_low_nm"] = table.bootstrap_rc_p2_5_nm
    table["rc_ci_high_nm"] = table.bootstrap_rc_p97_5_nm
    table["q_ci_low"] = table.bootstrap_q_p2_5
    table["q_ci_high"] = table.bootstrap_q_p97_5
    table["estimate_available"] = table.status.eq("unique_valid")
    valid = table.estimate_available
    assert np.isfinite(table.loc[valid, ["rc_nm", "q"]]).all().all()
    assert ((table.loc[valid, "q"] > 0) & (table.loc[valid, "q"] <= 1)).all()
    assert table.loc[~valid, ["rc_nm", "q"]].isna().all().all()
    assert table.loc[~valid, "n_bootstrap"].eq(1000).all()
    assert np.isfinite(table.loc[valid, ["rc_ci_low_nm", "rc_ci_high_nm", "q_ci_low", "q_ci_high"]]).all().all()
    assert (table.loc[valid, "rc_ci_low_nm"] <= table.loc[valid, "rc_ci_high_nm"]).all()
    assert (table.loc[valid, "q_ci_low"] <= table.loc[valid, "q_ci_high"]).all()
    assert ((table.n_bootstrap_unique_valid + table.n_bootstrap_no_valid + table.n_bootstrap_nonunique) == table.n_bootstrap).all()
    order = ["hafner_chr3", "hafner_chr6", "takei_rep1", "takei_rep2", "takei_merged",
             "huang_129", "huang_CAST", "murphy", "jensen", "dros_700", "dros_130"]
    protocol_order = {"Nagano_scHi-C": 0, "scNanoHi-C": 1, "Lee_2023_ESC": 3, "scHi-C": 0}
    table["_panel_order"] = table.panel_id.map({x: i for i, x in enumerate(order)})
    table["_protocol_order"] = table.hic_protocol.map(protocol_order) + table.contact_class.eq("direct_only") * 1.5
    table["_fish_order"] = table.fish_group.map({"rep1": 0, "rep2": 1, "merged": 2}).fillna(0)
    table = (table.sort_values(["_panel_order", "_protocol_order", "_fish_order", "fish_group"])
             .drop(columns=["_panel_order", "_protocol_order", "_fish_order"]))
    columns = ["comparison_id", "source_comparison_id", "analysis_group", "panel_id", "panel_title", "organism", "fish_dataset", "fish_group",
               "fish_sampling_unit", "region_key", "region_label", "resolution", "resolution_kb", "hic_protocol", "hic_label",
               "contact_class", "min_count", "min_sep", "n_fish_units", "n_hic_cells", "radii_nm", "status", "estimate_available",
               "rc_nm", "q", "n_intersections", "n_valid_intersections", "n_nonfinite_segments", "n_bootstrap", "seed",
               "fish_bootstrap_seeds", "hic_bootstrap_seed", "n_bootstrap_unique_valid", "n_bootstrap_no_valid", "n_bootstrap_nonunique",
               "unique_valid_fraction", "bootstrap_rc_mean_nm", "bootstrap_rc_sd_nm", "rc_ci_low_nm", "rc_ci_high_nm",
               "bootstrap_q_mean", "bootstrap_q_sd", "q_ci_low", "q_ci_high", "uncertainty_condition", "q_interpretation"]
    for column in columns:
        if column not in table:
            table[column] = np.nan
    table[columns].to_csv(HERE / "rc_q_estimates.csv", index=False, float_format="%.15g")
    compact = ["comparison_id", "analysis_group", "panel_title", "fish_group", "region_label", "hic_label",
               "status", "rc_nm", "q", "rc_ci_low_nm", "rc_ci_high_nm", "q_ci_low", "q_ci_high",
               "n_fish_units", "n_hic_cells", "n_bootstrap", "n_bootstrap_unique_valid", "unique_valid_fraction"]
    table[compact].to_csv(HERE / "rc_q_table.csv", index=False, float_format="%.15g")
    return table[columns]


def setup_plotting():
    """Compatibility wrapper for the shared main-figure style."""
    from plot_style import setup_plotting as apply_style
    return apply_style()


def plot_mesc(table, plt):
    colors = {"scNanoHi-C|direct_only": "#FD9BED", "Lee_2023_ESC": "#75A025"}
    annotation_colors = {"scNanoHi-C|direct_only": "#B34B96", "Lee_2023_ESC": "#55751B"}
    markers = {"scNanoHi-C|direct_only": "^", "Lee_2023_ESC": "D"}
    labels = {"scNanoHi-C|direct_only": "scNanoHi-C, direct only",
              "Lee_2023_ESC": "Lee et al. 2023"}
    short_labels = {"scNanoHi-C|direct_only": "scNanoHi-C", "Lee_2023_ESC": "scHi-C"}
    keys = list(colors)
    panels = ["hafner_chr3", "hafner_chr6", "takei_rep1", "takei_rep2", "takei_merged",
              "huang_129", "huang_CAST", "murphy", "jensen"]
    mesc = table[table.analysis_group.eq("mESC")].copy()
    selected = ((mesc.hic_protocol.eq("scNanoHi-C") & mesc.contact_class.eq("direct_only")) |
                mesc.hic_protocol.eq("Lee_2023_ESC"))
    mesc = mesc[selected]
    valid = mesc[mesc.estimate_available]
    assert len(valid) == 18
    xmin = min(valid.rc_nm.min(), valid.rc_ci_low_nm.min())
    xmax = max(valid.rc_nm.max(), valid.rc_ci_high_nm.max())
    ymax = max(valid.q.max(), valid.q_ci_high.max())
    xpad = (xmax - xmin) * 0.09
    xlim = (max(0, xmin - xpad), xmax + xpad)
    ylim = (0, min(1.02, max(0.15, ymax * 1.16)))
    fig, axes = plt.subplots(3, 3, figsize=(7.35, 7.55), sharex=True, sharey=True)
    for i, (ax, panel) in enumerate(zip(axes.flat, panels)):
        group = mesc[mesc.panel_id.eq(panel)]
        assert len(group) == 2 and group.estimate_available.all()
        ax.set_title(group.panel_title.iloc[0], pad=4, fontweight="normal")
        ax.text(-0.20, 1.035, chr(97 + i), transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False)
        for key in keys:
            protocol, contact = key.split("|") if "|" in key else (key, "all")
            row = group[group.hic_protocol.eq(protocol) & group.contact_class.eq(contact)]
            assert len(row) == 1, (panel, key, len(row))
            row = row.iloc[0]
            color = colors[key]
            xerr = np.array([[max(0, row.rc_nm - row.rc_ci_low_nm)], [max(0, row.rc_ci_high_nm - row.rc_nm)]])
            yerr = np.array([[max(0, row.q - row.q_ci_low)], [max(0, row.q_ci_high - row.q)]])
            ax.errorbar(row.rc_nm, row.q, xerr=xerr, yerr=yerr, fmt=markers[key], ms=4.3,
                        mfc=color, mec="white", mew=0.45, ecolor=color, elinewidth=0.75,
                        capsize=1.8, capthick=0.65, alpha=0.95, zorder=3)
            dx = -12 if key.startswith("scNano") else 12
            dy = -8 if key.startswith("scNano") else 8
            if row.q < 0.08 * ylim[1]:
                dy = 8
            ax.annotate(short_labels[key], (row.rc_nm, row.q), xytext=(dx, dy),
                        textcoords="offset points", fontsize=6, color=annotation_colors[key],
                        ha="center", va="center", zorder=5)
        if i >= 6:
            ax.set_xlabel(r"Capture radius $r_c$ (nm)")
        if i % 3 == 0:
            ax.set_ylabel(r"Contact recovery $q$")
    handles = [plt.Line2D([], [], color=colors[k], marker=markers[k], lw=0.8, ms=4.5, label=labels[k]) for k in keys]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.006), handlelength=1.4, columnspacing=2.0)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.955, bottom=0.105, wspace=0.16, hspace=0.32)
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(HERE / f"mESC_rc_q_scatter.{suffix}", dpi=600 if suffix == "png" else None)
    plt.close(fig)


def plot_drosophila(table, plt):
    group = table[table.analysis_group.eq("Drosophila")].copy()
    assert len(group) == 4
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), sharex=True, sharey=True)
    xmin, xmax = group.rc_ci_low_nm.min(), group.rc_ci_high_nm.max()
    ymin, ymax = group.q_ci_low.min(), group.q_ci_high.max()
    xpad, ypad = 0.09 * (xmax - xmin), 0.13 * (ymax - ymin)
    xlim = (max(0, xmin - xpad), xmax + xpad)
    ylim = (max(0, ymin - ypad), ymax + ypad)
    colors = {"rep1": "#0279EE", "rep2": "#FF9400", "merged": "#75A025", "2kb_rpt1": "#FD9BED"}
    markers = {"rep1": "o", "rep2": "s", "merged": "D", "2kb_rpt1": "^"}
    for i, panel in enumerate(["dros_700", "dros_130"]):
        ax = axes[i]
        subset = group[group.panel_id.eq(panel)]
        replicate_order = ["rep1", "rep2", "merged"] if panel == "dros_700" else ["2kb_rpt1"]
        subset = subset.set_index("fish_group").loc[replicate_order].reset_index()
        ax.set_title(subset.panel_title.iloc[0], pad=5)
        ax.text(-0.17, 1.03, chr(97 + i), transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
        for _, row in subset.iterrows():
            xerr = np.array([[max(0, row.rc_nm - row.rc_ci_low_nm)], [max(0, row.rc_ci_high_nm - row.rc_nm)]])
            yerr = np.array([[max(0, row.q - row.q_ci_low)], [max(0, row.q_ci_high - row.q)]])
            label = r"2 kb $\rightarrow$ 10 kb" if row.fish_group == "2kb_rpt1" else row.fish_group
            ax.errorbar(row.rc_nm, row.q, xerr=xerr, yerr=yerr, fmt=markers[row.fish_group], ms=5,
                        mfc=colors[row.fish_group], mec="white", mew=0.5, ecolor=colors[row.fish_group],
                        elinewidth=0.9, capsize=2, capthick=0.75, label=label, zorder=3)
        ax.set_xlabel(r"Capture radius $r_c$ (nm)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.legend(frameon=False, loc="best", handlelength=1.4)
    axes[0].set_ylabel(r"Contact recovery $q$")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.17, wspace=0.25)
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(HERE / f"Drosophila_rc_q_scatter.{suffix}", dpi=600 if suffix == "png" else None)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--assemble-only", action="store_true")
    parser.add_argument("--regression-only", action="store_true")
    args = parser.parse_args()
    started = time.time()
    if args.plot_only:
        table = pd.read_csv(HERE / "rc_q_estimates.csv")
    elif args.assemble_only:
        table = assemble_table(pd.read_csv(CACHE / "new_estimates.csv"))
    else:
        required_hic = [CACHE / name for name in [
            'lee2023_esc_hic_per_cell.csv.gz',
            'murphy_jensen_nagano_per_cell.csv.gz',
            'murphy_jensen_scnano_per_cell.csv.gz',
        ]]
        missing_hic = [str(path) for path in required_hic if not path.is_file()]
        if missing_hic:
            raise FileNotFoundError(
                'Compact per-cell Hi-C inputs are missing. Restore the packaged files '
                'before running the pairwise analysis:\n' + '\n'.join(missing_hic))
        add_populations()
        rows = original_estimates()
        regression_checks(rows)
        if args.regression_only:
            print(pd.DataFrame(rows)[["family", "fish_group", "hic_protocol", "contact_class",
                                      "original_status", "original_rc_nm", "original_q"]].to_string(index=False))
            return
        new = run_bootstrap(rows, args.n_bootstrap)
        table = assemble_table(new)
    plt = setup_plotting()
    plot_mesc(table, plt)
    plot_drosophila(table, plt)
    metadata = dict(status="complete", n_comparisons=len(table), n_mesc=int(table.analysis_group.eq("mESC").sum()),
                    n_drosophila=int(table.analysis_group.eq("Drosophila").sum()),
                    n_available=int(table.estimate_available.sum()), n_unavailable=int((~table.estimate_available).sum()),
                    n_bootstrap=int(table.n_bootstrap.max()), seed_base=SEED, min_count=1, min_sep=1,
                    estimand="pooled additive-count q2/q3 intersection",
                    uncertainty="whole-cell bootstrap 2.5/97.5 percentiles conditional on a unique valid intersection",
                    no_solution_policy="original rc and q are NA; no conditional mean is substituted",
                    nagano_mapping="individual mm9 fend liftOver; unique same-chromosome plus-strand hits; source-chromosome filtered",
                    scnano_deduplication="read_name plus sorted alignment-index pair; all and direct_only retained separately",
                    lee_cells="94 QC-passing ESC cells; 1-kb contacts aggregated to measured target grids",
                    takei_pooling="20 independent ROI graphs pooled within each whole Hi-C cell before cell pooling",
                    unavailable_comparison_ids=table.loc[~table.estimate_available, "comparison_id"].tolist(),
                    font="CMU Serif; mathtext cm", runtime_seconds=time.time() - started)
    (HERE / "analysis_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
