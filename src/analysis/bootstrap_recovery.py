"""Matched FISH/scHi-C recovery estimates with joint whole-cell bootstrap.

The original pooled-count point estimates are regression-tested before any
bootstrap is run. FISH radius curves are resampled jointly. Takei cells are
resampled across all 20 ROIs and both haplotypes. Multi-accession populations
are stratified by accession/replicate before pooling. Unpaired Hi-C cells are
resampled independently. Nagano cells are resampled within each source cell-cycle
phase; MIN_COUNT 1 and 2 share cohort draws.

Standard deviations and percentile intervals are conditional on a unique valid
intersection; no-valid and nonunique outcomes are retained and counted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "data" / "processed" / "matched_recovery"
CACHE = HERE / "cache"
SUP = ROOT / "data" / "processed" / "supplementary_figures"
sys.path.insert(0, str(ROOT / "src" / "analysis" / "theory"))
from recovery import solve_all_intersections
# Avoid pyarrow/raw-data imports when the packaged Huang cache is present.
MESC_RADII = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 750, 1000], dtype=float)
DROS_RADII = np.array([100, 150, 200, 250, 300, 350, 400, 500, 600, 700, 800, 900, 1000], dtype=float)
NAGANO_PHASES = ["G1", "early-S", "late-S/G2", "post-M", "pre-M"]
NAGANO_MAIN_PHASES = ["G1", "early-S", "late-S/G2"]
NAGANO_QC_COUNTS = {"G1": 404, "early-S": 882, "late-S/G2": 649, "post-M": 29, "pre-M": 28}
NAGANO_REFERENCE = CACHE / "nagano_pooled_original_curves.csv"
SEED = 20261207
COUNT_NAMES = ["edges", "pairs", "closed", "connected"]
IDENTITY = ["family", "comparison_id", "organism", "fish_dataset", "fish_group", "fish_sampling_unit",
            "region_key", "region_label", "resolution", "resolution_kb", "hic_protocol", "cell_cycle",
            "contact_class", "min_count", "min_sep", "n_fish_units", "n_hic_cells", "radii_nm"]


@dataclass
class TensorPopulation:
    tensor: np.ndarray  # cells x radius/MC x four additive graph counts
    unit_ids: np.ndarray
    sampling_group: str

    @property
    def n(self):
        return int(self.tensor.shape[0])


@dataclass
class Comparison:
    meta: dict
    radii: np.ndarray
    fish_parts: list[str]
    hic_key: str


POPULATIONS: dict[str, TensorPopulation] = {}
HIC: dict[str, TensorPopulation] = {}
COMPARISONS: list[Comparison] = []


def stable_seed(label: str) -> int:
    number = int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:4], "little")
    return (SEED + number) % (2**32)


def tensor_from_long(frame, id_columns, slice_column, slices, metric_columns):
    """Create a fully populated cell x slice x metric additive-count tensor."""
    frame = frame.copy()
    frame["unit_id"] = frame[id_columns].astype(str).agg("|".join, axis=1)
    ids = np.array(sorted(frame.unit_id.unique()), dtype=object)
    grouped = frame.groupby(["unit_id", slice_column], sort=False)[metric_columns].sum()
    id_lookup = {key: i for i, key in enumerate(ids)}
    slice_lookup = {float(key): i for i, key in enumerate(slices)}
    output = np.zeros((len(ids), len(slices), len(metric_columns)), dtype=np.int64)
    seen = np.zeros(output.shape[:2], dtype=bool)
    for key, row in grouped.iterrows():
        unit, value = key
        i, j = id_lookup[unit], slice_lookup[float(value)]
        output[i, j] = row.to_numpy(np.int64)
        seen[i, j] = True
    assert seen.all(), (id_columns, slice_column, "incomplete cell-radius/MC grid", int((~seen).sum()))
    assert (output >= 0).all()
    assert (output[..., 0] <= output[..., 1]).all()
    assert (output[..., 2] <= output[..., 3]).all()
    return output, ids


def fish_population(name, frame, id_columns, radii, metrics, sampling_group=None):
    tensor, ids = tensor_from_long(frame, id_columns, "radius_nm", radii, metrics)
    POPULATIONS[name] = TensorPopulation(tensor, ids, sampling_group or name)
    return POPULATIONS[name]


def hic_population(name, frame, id_columns, pool_regions=False):
    metrics = ["edges", "possible_pairs", "closed_triples", "connected_triples"]
    group_columns = id_columns + (["region_key"] if pool_regions else []) + ["min_count"]
    # Multiple regions are first pooled within each whole cell, then cells are pooled.
    if pool_regions:
        frame = frame.groupby(group_columns, as_index=False)[metrics].sum()
    tensor, ids = tensor_from_long(frame, id_columns, "min_count", [1, 2], metrics)
    HIC[name] = TensorPopulation(tensor, ids, name.rsplit("|mc", 1)[0])
    return HIC[name]


@lru_cache(maxsize=1)
def nagano_annotation():
    """Load the processed QC-passing phases, or derive them from the source table."""
    processed = ROOT / "data" / "processed" / "nagano_cell_cycle_annotation.csv"
    if processed.is_file():
        annotation = pd.read_csv(processed, usecols=["cell", "cell_cycle"], dtype={"cell": str})
    else:
        filename = Path("downloads/nagano/GSE94489_2i_diploids_features_table.txt.gz")
        candidates = [ROOT / filename, ROOT.parent / filename]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(
                "Nagano cell-cycle annotation not found; expected the processed CSV or source table: "
                + " or ".join(map(str, [processed, *candidates]))
            )
        source = pd.read_csv(path, sep="\t", usecols=["cell_nm", "group", "passed_qc"])
        source = source[source.group.notna() & source.passed_qc.eq(1)].copy()
        annotation = pd.DataFrame({
            "cell": source.cell_nm.astype(str).str.replace(".", "_", regex=False),
            "cell_cycle": source.group,
        })
    assert annotation.cell.is_unique and annotation.cell_cycle.notna().all()
    counts = annotation.cell_cycle.value_counts().to_dict()
    assert counts == NAGANO_QC_COUNTS, counts
    return annotation[["cell", "cell_cycle"]]


def annotate_nagano(frame):
    """Attach source cell-cycle labels and fail on any unmatched Hi-C cell."""
    frame = frame.copy()
    frame["cell"] = frame.cell.astype(str).str.replace(".", "_", regex=False)
    frame = frame.merge(nagano_annotation(), on="cell", how="left", validate="many_to_one")
    assert frame.cell_cycle.notna().all(), "Unannotated Nagano cells"
    return frame


def hic_cell_cycle_populations(base_key, frame, id_columns, pool_regions=False):
    """Create independent whole-cell populations for each requested Nagano phase."""
    dataset = frame.dataset.unique().tolist()
    assert len(dataset) == 1, dataset
    if dataset[0] == "Nagano_scHi-C":
        frame = annotate_nagano(frame)
        phases = NAGANO_PHASES
    else:
        phases = ["all"]
    result = []
    for phase in phases:
        subset = frame[frame.cell_cycle.eq(phase)].copy() if phase != "all" else frame.copy()
        assert not subset.empty, (base_key, phase)
        hic_key = f"{base_key}|{phase}" if phase != "all" else base_key
        hic_population(hic_key, subset, id_columns, pool_regions=pool_regions)
        assert HIC[hic_key].n == (NAGANO_QC_COUNTS[phase] if phase != "all" else HIC[hic_key].n)
        result.append((phase, hic_key))
    return result


def add_comparison(family, organism, fish_dataset, fish_group, fish_unit, region_key, region_label,
                   resolution, resolution_kb, protocol, contact_class, fish_parts, hic_key, radii, mc,
                   cell_cycle="all"):
    fish_units = sum(POPULATIONS[x].n for x in fish_parts)
    key = f"{family}|{fish_group}|{region_key}|{protocol}|{cell_cycle}|{contact_class}|MC{mc}"
    meta = dict(family=family, comparison_id=key, organism=organism, fish_dataset=fish_dataset,
                fish_group=fish_group, fish_sampling_unit=fish_unit, region_key=region_key,
                region_label=region_label, resolution=resolution, resolution_kb=resolution_kb,
                hic_protocol=protocol, cell_cycle=cell_cycle, contact_class=contact_class,
                min_count=mc, min_sep=1, n_fish_units=fish_units, n_hic_cells=HIC[hic_key].n,
                radii_nm=";".join(str(int(x)) for x in radii))
    COMPARISONS.append(Comparison(meta, np.asarray(radii, dtype=float), fish_parts, hic_key))


def build_comparisons():
    dros = pd.read_csv(ROOT / "data" / "processed" / "drosophila_graph_metrics.csv.gz")
    fish_metrics = ["n_pairs", "n_possible_pairs", "n_closed_triples", "n_open_triples"]
    fish = dros[dros.dataset.eq("Drosophila ORCA native") & dros.region.eq("700 kb")].copy()
    fish["connected"] = fish.n_closed_triples + fish.n_open_triples
    fish_metrics[3] = "connected"
    for source_rep, label in [("10kb_rpt1", "rep1"), ("10kb_rpt2", "rep2")]:
        subset = fish[fish.replicate.eq(source_rep)]
        fish_population(f"Dros|{label}", subset, ["cell"], DROS_RADII, fish_metrics)
    hic = dros[dros.dataset.eq("Drosophila scHi-C") & dros.region.eq("700 kb")].copy()
    hic = hic[hic.radius_nm.eq(DROS_RADII[0])].copy()
    hic["connected_triples"] = hic.n_closed_triples + hic.n_open_triples
    hic = hic.rename(columns={"n_pairs": "edges", "n_possible_pairs": "possible_pairs",
                              "n_closed_triples": "closed_triples"})
    hic_population("Dros|700kb|scHi-C|all", hic, ["cell"])
    for rep, parts in [("rep1", ["Dros|rep1"]), ("rep2", ["Dros|rep2"]),
                       ("merged", ["Dros|rep1", "Dros|rep2"])]:
        for mc in [1, 2]:
            add_comparison("Drosophila", "Drosophila melanogaster", "ORCA 700 kb native 10 kb", rep,
                           "whole trace, all radii jointly", "Drosophila_700kb", "700-kb ORCA region", "10 kb", 10,
                           "scHi-C", "all", parts, "Dros|700kb|scHi-C|all", DROS_RADII, mc)

    fish = pd.read_csv(SUP / "cache" / "hafner_wt_trace_metrics.csv.gz")
    fish["connected"] = fish.closed_triples + fish.open_triples
    hic = pd.read_csv(SUP / "cache" / "hic_all_regions_per_cell.csv.gz")
    hic = hic[hic.resolution.eq("30 kb") & hic.min_sep.eq(1)].copy()
    for region in ["Hafner30_chr3", "Hafner30_chr6"]:
        fish_population(f"Hafner|{region}", fish[fish.region_key.eq(region)], ["trace_id"], MESC_RADII,
                        ["edges", "eligible_pairs", "closed_triples", "connected"])
        for dataset in ["Nagano_scHi-C", "scNanoHi-C"]:
            classes = ["all"] if dataset == "Nagano_scHi-C" else ["all", "direct_only"]
            for contact_class in classes:
                subset = hic[hic.region_key.eq(region) & hic.dataset.eq(dataset) & hic.contact_class.eq(contact_class)]
                base_key = f"Hafner|{region}|{dataset}|{contact_class}"
                for phase, hkey in hic_cell_cycle_populations(base_key, subset, ["cell"]):
                    for mc in [1, 2]:
                        add_comparison("Hafner", "Mus musculus", "Hafner 2023 WT multiplexed FISH", "WT pooled traces",
                                       "whole trace, all radii jointly", region, region.replace("Hafner30_", ""), "30 kb", 30,
                                       dataset, contact_class, [f"Hafner|{region}"], hkey, MESC_RADII, mc, phase)

    fish = pd.read_csv(ROOT / "data" / "processed" / "takei_fish_per_trace.csv.gz")
    for rep in [1, 2]:
        subset = fish[fish.replicate.eq(rep)].copy()
        subset["connected"] = subset.closed_triples + subset.open_triples
        fish_population(f"Takei|rep{rep}", subset, ["cell_id"], MESC_RADII,
                        ["edges", "eligible_pairs", "closed_triples", "connected"], sampling_group=f"Takei|rep{rep}")
    hic = pd.read_csv(SUP / "cache" / "takei_hic_all_per_cell.csv.gz")
    hic = hic[hic.resolution.eq("25 kb")].copy()
    for dataset in ["Nagano_scHi-C", "scNanoHi-C"]:
        classes = ["all"] if dataset == "Nagano_scHi-C" else ["all", "direct_only"]
        for contact_class in classes:
            subset = hic[hic.dataset.eq(dataset) & hic.contact_class.eq(contact_class)]
            base_key = f"Takei|20ROIs|{dataset}|{contact_class}"
            for phase, hkey in hic_cell_cycle_populations(base_key, subset, ["cell"], pool_regions=True):
                for mc in [1, 2]:
                    add_comparison("Takei", "Mus musculus", "Takei 2021 mESC DNA seqFISH+", "merged whole cells",
                                   "whole cell across 20 ROIs and both haplotypes", "Takei25kb_20ROIs", "20 ROIs x 60 loci",
                                   "25 kb", 25, dataset, contact_class, ["Takei|rep1", "Takei|rep2"], hkey,
                                   MESC_RADII, mc, phase)

    if not ((CACHE / 'huang_fish_per_trace.csv.gz').is_file() and
            (CACHE / 'huang_hic_per_cell.csv.gz').is_file()):
        from prepare_huang import main as prepare_huang
        prepare_huang()
    fish = pd.read_csv(CACHE / "huang_fish_per_trace.csv.gz")
    fish["connected"] = fish.closed_triples + fish.open_triples
    for accession in sorted(fish.accession.unique()):
        for allele in ["129", "CAST"]:
            subset = fish[fish.accession.eq(accession) & fish.allele.eq(allele)]
            name = f"Huang|{accession}|{allele}"
            # sampling_group deliberately excludes allele: both alleles of a cell are jointly retained.
            fish_population(name, subset, ["cell_id"], MESC_RADII,
                            ["edges", "eligible_pairs", "closed_triples", "connected"],
                            sampling_group=f"Huang|{accession}")
    hic = pd.read_csv(CACHE / "huang_hic_per_cell.csv.gz")
    for dataset in ["Nagano_scHi-C", "scNanoHi-C"]:
        classes = ["all"] if dataset == "Nagano_scHi-C" else ["all", "direct_only"]
        for contact_class in classes:
            subset = hic[hic.dataset.eq(dataset) & hic.contact_class.eq(contact_class)]
            base_key = f"Huang|Sox2|{dataset}|{contact_class}"
            for phase, hkey in hic_cell_cycle_populations(base_key, subset, ["cell"]):
                for allele in ["129", "CAST"]:
                    parts = [f"Huang|{acc}|{allele}" for acc in sorted(fish.accession.unique())]
                    for mc in [1, 2]:
                        add_comparison("Huang", "Mus musculus", "Huang 2021 engineered Sox2 multiplexed DNA-FISH",
                                       f"{allele} allele, accession-stratified", "whole cell; same cell draw for both alleles",
                                       "Huang5kb_Sox2", "Sox2–super-enhancer, 41 reference bins", "5 kb", 5, dataset,
                                       contact_class, parts, hkey, MESC_RADII, mc, phase)
    assert len(COMPARISONS) == 76, len(COMPARISONS)


def sum_counts(population):
    return population.tensor.sum(axis=0, dtype=np.int64)


def original_curves(comparison):
    f = sum((sum_counts(POPULATIONS[x]) for x in comparison.fish_parts),
            np.zeros((len(comparison.radii), 4), dtype=np.int64))
    h = HIC[comparison.hic_key].tensor[:, comparison.meta["min_count"] - 1].sum(axis=0, dtype=np.int64)
    return f, h, curve_values(f, h)


def curve_values(f, h):
    q2 = h[0] / f[:, 0] * f[:, 1] / h[1]
    q3 = np.divide(h[2] * f[:, 3], h[3] * f[:, 2], out=np.full(len(f), np.nan), where=(f[:, 2] > 0) & (h[3] > 0))
    return q2, q3


def pooled_nagano_id(meta):
    return (f"{meta['family']}|{meta['fish_group']}|{meta['region_key']}|"
            f"{meta['hic_protocol']}|{meta['contact_class']}|MC{meta['min_count']}")


def pooled_nagano_curves(comparisons):
    """Sum phase Hi-C counts only; retain one copy of each repeated FISH curve."""
    groups = {}
    for comp in comparisons:
        if comp.meta["hic_protocol"] == "Nagano_scHi-C":
            groups.setdefault(pooled_nagano_id(comp.meta), []).append(comp)
    rows = []
    for comparison_id, comps in groups.items():
        assert [comp.meta["cell_cycle"] for comp in comps] == NAGANO_PHASES
        radii = comps[0].radii
        fish, hic, _ = original_curves(comps[0])
        pooled_hic = np.zeros(4, dtype=np.int64)
        for comp in comps:
            current_fish, current_hic, _ = original_curves(comp)
            assert np.array_equal(comp.radii, radii)
            assert np.array_equal(current_fish, fish), comparison_id
            pooled_hic += current_hic
        q2, q3 = curve_values(fish, pooled_hic)
        for i, radius in enumerate(radii):
            rows.append(dict(comparison_id=comparison_id, family=comps[0].meta["family"],
                             radius_nm=radius, q2=q2[i], q3=q3[i]))
    return pd.DataFrame(rows)


def nagano_regression_checks(comparisons):
    """Verify that the five phase curves exactly reconstruct every old pooled curve."""
    pooled = pooled_nagano_curves(comparisons)
    reference = pd.read_csv(NAGANO_REFERENCE)
    reference = reference[reference.comparison_id.isin(pooled.comparison_id)].copy()
    merged = pooled.merge(reference[["comparison_id", "radius_nm", "q2", "q3"]],
                          on=["comparison_id", "radius_nm"], suffixes=("_new", "_old"),
                          validate="1:1")
    assert len(merged) == len(pooled) and len(merged) == len(reference)
    assert np.allclose(merged.q2_new, merged.q2_old, rtol=1e-12, atol=1e-12, equal_nan=True)
    assert np.allclose(merged.q3_new, merged.q3_old, rtol=1e-12, atol=1e-12, equal_nan=True)
    checks = []
    for comparison_id, group in merged.groupby("comparison_id", sort=False):
        checks.append(dict(family=group.family.iloc[0], comparison=comparison_id, n_radii=len(group),
                           max_abs_q2_difference=float(np.max(np.abs(group.q2_new - group.q2_old))),
                           max_abs_q3_difference=float(np.nanmax(np.abs(group.q3_new - group.q3_old))),
                           passed=True))
    return checks


def regression_check(original_rows):
    current = pd.DataFrame(original_rows)
    checks = []
    specifications = [
        ("Drosophila", "fig01_drosophila_recovery.csv", ["fish_group", "min_count", "radius_nm"],
         {"replicate": "fish_group"}),
        ("Hafner", "fig01_mesc_recovery.csv", ["hic_protocol", "region_key", "contact_class", "min_count", "radius_nm"],
         {"dataset": "hic_protocol"}),
        ("Takei", "fig01_takei_pooled_recovery.csv", ["hic_protocol", "fish_group", "contact_class", "min_count", "radius_nm"],
         {"dataset": "hic_protocol", "fish_replicate": "fish_group"}),
    ]
    for family, filename, keys, rename in specifications:
        new = current[current.family.eq(family) & ~current.hic_protocol.eq("Nagano_scHi-C")].copy()
        if family == "Drosophila":
            new["fish_group"] = new.fish_group.replace({"rep1": "10kb_rpt1", "rep2": "10kb_rpt2"})
        if family == "Takei":
            new["fish_group"] = "merged"
        old = pd.read_csv(SUP / "source_data" / filename).copy()
        if family == "Takei":
            old = old[old.resolution.eq("25 kb")].copy()
        old = old.rename(columns=rename)
        if "hic_protocol" in old:
            old = old[~old.hic_protocol.eq("Nagano_scHi-C")].copy()
        for column in ["min_count", "radius_nm"]:
            old[column] = pd.to_numeric(old[column])
            new[column] = pd.to_numeric(new[column])
        merged = new.merge(old[keys + ["q2", "q3"]], on=keys, suffixes=("_new", "_old"), validate="1:1")
        expected = {"Drosophila": 6, "Hafner": 8, "Takei": 4}[family]
        assert len(new) == expected * (13 if family == "Drosophila" else 11), (family, len(new))
        assert len(merged) == len(new), (family, len(merged), len(new))
        for q in ["q2", "q3"]:
            diff = np.abs(merged[f"{q}_new"] - merged[f"{q}_old"])
            assert np.allclose(merged[f"{q}_new"], merged[f"{q}_old"], rtol=1e-12, atol=1e-12, equal_nan=True), (family, q, np.nanmax(diff))
        for key, group in merged.groupby(keys[:-1]):
            row = dict(family=family, comparison=";".join(map(str, key)), n_radii=len(group),
                       max_abs_q2_difference=float(np.max(np.abs(group.q2_new - group.q2_old))),
                       max_abs_q3_difference=float(np.nanmax(np.abs(group.q3_new - group.q3_old))), passed=True)
            checks.append(row)
    checks.extend(nagano_regression_checks(COMPARISONS))
    assert len(checks) == 28, len(checks)
    pd.DataFrame(checks).to_csv(HERE / "point_estimate_regression.csv", index=False)
    print("Exact curve regressions passed:", len(checks), "comparisons (18 unchanged + 10 pooled Nagano)", flush=True)


def sample_counts(population, n_bootstrap):
    """Multinomial cell counts are exactly equivalent to n iid draws with replacement."""
    rng = np.random.default_rng(stable_seed(population.sampling_group))
    shape = (n_bootstrap,) + population.tensor.shape[1:]
    result = np.empty(shape, dtype=np.float64)
    probabilities = np.full(population.n, 1.0 / population.n)
    for start in range(0, n_bootstrap, 50):
        stop = min(start + 50, n_bootstrap)
        weights = rng.multinomial(population.n, probabilities, size=stop - start)
        result[start:stop] = np.einsum("bn,nrc->brc", weights, population.tensor, optimize=True)
    return result


def bootstrap_status(result):
    if result.unique_valid_point:
        return "unique_valid", result.point_estimate.radius, result.point_estimate.q
    if len(result.valid_intersections) == 0:
        return "no_valid_intersection", np.nan, np.nan
    return "nonunique_valid", np.nan, np.nan


def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan, np.nan, np.nan
    return float(values.mean()), float(values.std(ddof=1)), *map(float, np.percentile(values, [2.5, 97.5]))


def run_bootstrap(n_bootstrap, original_rows):
    fish_boot = {}
    for name in sorted({part for comp in COMPARISONS for part in comp.fish_parts}):
        fish_boot[name] = sample_counts(POPULATIONS[name], n_bootstrap)
        print("Bootstrapped FISH", name, POPULATIONS[name].n, "units", flush=True)
    hic_boot = {}
    for name in sorted({comp.hic_key for comp in COMPARISONS}):
        hic_boot[name] = sample_counts(HIC[name], n_bootstrap)
        print("Bootstrapped Hi-C", name, HIC[name].n, "cells", flush=True)
    original = {row["comparison_id"]: row for row in original_rows}
    estimates, replicates, curve_reps = [], [], []
    for index, comp in enumerate(COMPARISONS):
        f = sum((fish_boot[x] for x in comp.fish_parts), np.zeros((n_bootstrap, len(comp.radii), 4)))
        h = hic_boot[comp.hic_key][:, comp.meta["min_count"] - 1, :]
        q2 = h[:, 0, None] / f[:, :, 0] * f[:, :, 1] / h[:, 1, None]
        q3 = np.divide(h[:, 2, None] * f[:, :, 3], h[:, 3, None] * f[:, :, 2],
                       out=np.full(f.shape[:2], np.nan), where=(f[:, :, 2] > 0) & (h[:, 3, None] > 0))
        rc_values, q_values = [], []
        for b in range(n_bootstrap):
            result = solve_all_intersections(comp.radii, q2[b], q3[b])
            status, rc, q = bootstrap_status(result)
            replicates.append(dict(comparison_id=comp.meta["comparison_id"], bootstrap=b, status=status,
                                   rc_nm=rc, q=q, n_intersections=len(result.intersections),
                                   n_valid_intersections=len(result.valid_intersections),
                                   n_nonfinite_segments=result.n_nonfinite_segments))
            if status == "unique_valid":
                rc_values.append(rc)
                q_values.append(q)
            for ri, radius in enumerate(comp.radii):
                curve_reps.append(dict(comparison_id=comp.meta["comparison_id"], bootstrap=b,
                                       radius_nm=radius, q2=q2[b, ri], q3=q3[b, ri]))
        rep_frame = pd.DataFrame([x for x in replicates if x["comparison_id"] == comp.meta["comparison_id"]])
        status_counts = rep_frame.status.value_counts()
        rc_mean, rc_sd, rc_lo, rc_hi = summarize(rc_values)
        q_mean, q_sd, q_lo, q_hi = summarize(q_values)
        orig = original[comp.meta["comparison_id"]]
        row = dict(comp.meta)
        row.update(original_status=orig["original_status"], original_rc_nm=orig["original_rc_nm"], original_q=orig["original_q"],
                   n_bootstrap=n_bootstrap, seed=SEED, n_unique_valid=int(status_counts.get("unique_valid", 0)),
                   n_no_valid=int(status_counts.get("no_valid_intersection", 0)),
                   n_nonunique=int(status_counts.get("nonunique_valid", 0)),
                   unique_valid_fraction=float(status_counts.get("unique_valid", 0) / n_bootstrap),
                   bootstrap_rc_mean_nm=rc_mean, bootstrap_rc_sd_nm=rc_sd, bootstrap_rc_p2_5_nm=rc_lo, bootstrap_rc_p97_5_nm=rc_hi,
                   bootstrap_q_mean=q_mean, bootstrap_q_sd=q_sd, bootstrap_q_p2_5=q_lo, bootstrap_q_p97_5=q_hi,
                   uncertainty_condition="conditional on unique valid intersection",
                   q_interpretation="operational recovery, not biochemical ligation probability")
        estimates.append(row)
        print(f"Roots {index + 1}/{len(COMPARISONS)} {comp.meta['comparison_id']} unique={row['n_unique_valid']} rc={orig['original_rc_nm']:.3f} SD={rc_sd:.3f}", flush=True)
    pd.DataFrame(estimates).to_csv(HERE / "matched_recovery_estimates.csv", index=False)
    pd.DataFrame(replicates).to_csv(HERE / "bootstrap_replicates.csv.gz", index=False)
    pd.DataFrame(curve_reps).to_csv(HERE / "bootstrap_recovery_curves.csv.gz", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--regression-only", action="store_true")
    args = parser.parse_args()
    started = time.time()
    build_comparisons()
    original_rows = []
    for comp in COMPARISONS:
        f, h, (q2, q3) = original_curves(comp)
        result = solve_all_intersections(comp.radii, q2, q3)
        status, rc, q = bootstrap_status(result)
        for ri, radius in enumerate(comp.radii):
            row = dict(comp.meta)
            row.update(radius_nm=radius, q2=q2[ri], q3=q3[ri], fish_edges=f[ri, 0], fish_pairs=f[ri, 1],
                       fish_closed=f[ri, 2], fish_connected=f[ri, 3], hic_edges=h[0], hic_pairs=h[1],
                       hic_closed=h[2], hic_connected=h[3], original_status=status, original_rc_nm=rc, original_q=q)
            original_rows.append(row)
    pd.DataFrame(original_rows).to_csv(HERE / "matched_recovery_original_curves.csv", index=False)
    regression_check(original_rows)
    # Each curve row repeats its comparison's original intersection; retain one estimate per comparison.
    original_estimates = [dict(next(row for row in original_rows if row["comparison_id"] == comp.meta["comparison_id"]),
                               n_intersections=len(solve_all_intersections(comp.radii, *original_curves(comp)[2]).intersections))
                          for comp in COMPARISONS]
    pd.DataFrame(original_estimates).drop(columns=["radius_nm", "q2", "q3", "fish_edges", "fish_pairs",
                                                   "fish_closed", "fish_connected", "hic_edges", "hic_pairs",
                                                   "hic_closed", "hic_connected"]).to_csv(HERE / "original_intersection_estimates.csv", index=False)
    if args.regression_only:
        print("Regression-only run complete", len(COMPARISONS), "comparisons", flush=True)
        return
    if args.n_bootstrap < 2:
        raise ValueError("At least two bootstrap replicates are required for SD")
    run_bootstrap(args.n_bootstrap, original_rows)
    metadata = dict(status="completed", n_bootstrap=args.n_bootstrap, seed=SEED, runtime_seconds=time.time() - started,
                    n_comparisons=len(COMPARISONS), n_existing_curve_regressions=28,
                    n_unchanged_curve_regressions=18, n_pooled_nagano_regressions=10,
                    estimand="pooled graph-count ratios",
                    fish_bootstrap="joint across all radii; replicate/accession-stratified whole-cell resampling",
                    hic_bootstrap="independent whole-cell resampling within each Nagano phase; regional counts summed within cell before pooling for Takei",
                    nagano_phases=NAGANO_PHASES, nagano_phase_counts=NAGANO_QC_COUNTS,
                    paired_modalities=False, min_count_paired_cohorts=True,
                    uncertainty="mean, sample SD and 2.5/97.5 percentiles conditional on unique valid intersection",
                    no_solution_policy="retained as no_valid_intersection or nonunique_valid; never silently discarded",
                    q_interpretation="operational recovery, not biochemical ligation probability")
    (HERE / "analysis_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
