"""Minimum-count sensitivity with whole-cell 95% bootstrap intervals.

The analysis covers 11 designs: Drosophila (3), Hafner (4), Takei (2), and Murphy
HoxA (2), each at min_count = 1, 2, 3, 4, and 5. Nagano is restricted to exactly
404 QC-passing G1 cells and scNanoHi-C to direct-only contacts. Murphy uses its
measured 52-locus HoxA FISH reference and native integer Hi-C count matrices, not a
relabelled Huang comparison. All 55 estimates are kept in the source data.

The supplementary figure (Supplementary Fig. S11) displays the Drosophila, Hafner,
and Takei designs (9) at min_count = 1-4 in a 3 x 2 grid of square panels (a)-(f);
the Murphy HoxA designs and min_count = 5 remain in the source data only.

Original pooled-count estimates use the same q2/q3 intersection as the main
analysis. For every threshold independently, FISH sampling units and Hi-C
cells are resampled with replacement (1,000 repetitions by default). FISH
radii are sampled jointly; accessions/replicates are stratified and Takei
regions are pooled within each cell before resampling. Percentile intervals
are conditional on a unique valid intersection. All random streams are
deterministic and separately labelled.

Only retained processed inputs are required. FISH is a distance graph and
has no read-count threshold; only the Hi-C minimum pair count changes.

``--plot-only`` redraws the figure, caption, and manifest entries from the saved
``results/source_data/figS_min_count_recovery.csv`` without recomputing anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
HERE = PROCESSED / "min_count_recovery"
RESULTS = ROOT / "results"
SOURCE_PATH = RESULTS / "source_data" / "figS_min_count_recovery.csv"
CURVES_PATH = RESULTS / "source_data" / "figS_min_count_recovery_curves.csv"
FIGURE_PATH = RESULTS / "figures" / "figS_min_count_recovery.png"
MANIFEST_PATH = RESULTS / "source_data" / "figS_min_count_recovery_manifest.json"
CAPTION_PATH = RESULTS / "figures" / "figS_min_count_recovery_caption.txt"
REGRESSION_CURVES_PATH = RESULTS / "source_data" / "figS_min_count_recovery_regression_curves.csv"
REGRESSION_ROOTS_PATH = RESULTS / "source_data" / "figS_min_count_recovery_regression_intersections.csv"
MATCHED = PROCESSED / "matched_recovery"
OLD_CURVES_PATH = MATCHED / "matched_recovery_original_curves.csv"
OLD_ESTIMATES_PATH = MATCHED / "original_intersection_estimates.csv"
COMBINED_CACHE = HERE / "hic_per_cell_mc1_5.csv.gz"
FIGURE_CACHE = ROOT / "src" / "figures" / "cache"
MURPHY_CACHE = FIGURE_CACHE / "fig3b_depth"
PAIRWISE_ESTIMATES = ROOT / "src" / "figures" / "supplementary_pairwise_estimates.csv"
PAIRWISE_CURVES = FIGURE_CACHE / "supplementary_pairwise" / "new_original_curves.csv"
MIN_COUNTS = (1, 2, 3, 4, 5)
DISPLAY_FAMILIES = ("Drosophila", "Hafner", "Takei")
DISPLAY_MIN_COUNTS = (1, 2, 3, 4)
DEFAULT_BOOTSTRAP = 1000
COUNT_COLUMNS = ["edges", "possible_pairs", "closed_triples", "connected_triples"]
HIC_METRICS = ["edges", "possible_pairs", "closed_triples", "connected_triples"]
MURPHY_NPZ = {
    "Nagano_scHi-C": "Nagano_2017_scHi-C_G1_matrices.npz",
    "scNanoHi-C": "Li_2023_scNanoHi-C_direct_matrices.npz",
}
MURPHY_RADII = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 750, 1000], dtype=float)

sys.path.insert(0, str(ROOT / "src" / "analysis"))
sys.path.insert(0, str(ROOT / "src" / "analysis" / "theory"))
import bootstrap_recovery as mr  # noqa: E402
from recovery import solve_all_intersections  # noqa: E402

HIC_FRAMES: dict[str, pd.DataFrame] = {}
HIC_ARCHIVES: dict[str, list[str]] = {}


def validate_settings(n_bootstrap: int) -> None:
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 2:
        raise ValueError("n_bootstrap must be an integer >= 2")
    if MIN_COUNTS != tuple(range(1, 6)):
        raise ValueError("This analysis requires ordered thresholds 1 through 5")


def load_combined_hic(data_root: Path) -> pd.DataFrame:
    """Load the immutable per-cell cache and enforce cohort/contact filters."""
    path = data_root / "min_count_recovery" / "hic_per_cell_mc1_5.csv.gz"
    frame = pd.read_csv(path, low_memory=False)
    expected = 20 * 5 + 1992 * 23 * 5 + 288 * 23 * 2 * 5
    assert len(frame) == expected and set(frame.min_count) == set(MIN_COUNTS)
    nagano = frame.dataset.eq("Nagano_scHi-C")
    frame.loc[nagano, "cell"] = frame.loc[nagano, "cell"].astype(str).str.replace(".", "_", regex=False)
    annotation_path = data_root / "nagano_cell_cycle_annotation.csv"
    annotation = pd.read_csv(annotation_path, usecols=["cell", "cell_cycle"], dtype={"cell": str})
    assert annotation.cell.is_unique and annotation.cell_cycle.value_counts().to_dict() == mr.NAGANO_QC_COUNTS
    cells = frame.loc[nagano, ["cell"]].drop_duplicates()
    cells = cells.merge(annotation, on="cell", how="left", validate="1:1")
    assert cells.cell_cycle.notna().all()
    g1 = set(cells.loc[cells.cell_cycle.eq("G1"), "cell"])
    assert len(g1) == 404
    selected = frame[
        (frame.dataset.eq("scHi-C")
         | (nagano & frame.cell.isin(g1))
         | (frame.dataset.eq("scNanoHi-C") & frame.contact_class.eq("direct_only")))
        & ~frame.region_key.str.startswith("Huang")
    ].copy()
    selected["cell_cycle"] = "all"
    selected.loc[selected.dataset.eq("Nagano_scHi-C"), "cell_cycle"] = "G1"
    assert selected.loc[selected.dataset.eq("Nagano_scHi-C"), "cell"].nunique() == 404
    assert selected.loc[selected.dataset.eq("scNanoHi-C"), "cell"].nunique() == 288
    assert selected.loc[selected.dataset.eq("scNanoHi-C"), "contact_class"].eq("direct_only").all()
    assert not selected.region_key.str.startswith("Huang").any()
    print(f"Loaded retained Hi-C counts: {len(selected):,} rows; Nagano G1 = 404; scNano direct = 288", flush=True)
    return selected


def murphy_per_cell(protocol: str) -> pd.DataFrame:
    """Expand native symmetric integer matrices into thresholded graph counts."""
    path = MURPHY_CACHE / MURPHY_NPZ[protocol]
    with np.load(path, allow_pickle=False) as cache:
        matrices = cache["matrices"].astype(np.int64)
        cells = cache["cells"].astype(str)
        archives = cache["archives"].astype(str)
        depths = cache["native_offdiagonal_valid_pairs"].astype(np.int64)
    n_cells, n_bins, n_bins_2 = matrices.shape
    assert n_bins == n_bins_2 == 52
    assert len(np.unique(cells)) == n_cells
    assert n_cells == (404 if protocol == "Nagano_scHi-C" else 288)
    assert (matrices == matrices.transpose(0, 2, 1)).all()
    assert (np.diagonal(matrices, axis1=1, axis2=2) == 0).all()
    assert np.array_equal(depths, np.triu(matrices, k=1).sum(axis=(1, 2)))
    contact = "all" if protocol == "Nagano_scHi-C" else "direct_only"
    phase = "G1" if protocol == "Nagano_scHi-C" else "all"
    rows = []
    for min_count in MIN_COUNTS:
        adjacency = (matrices >= min_count).astype(np.int64)
        degree = adjacency.sum(axis=2)
        edges = degree.sum(axis=1) // 2
        connected = (degree * (degree - 1) // 2).sum(axis=1)
        closed = np.einsum("tij,tjk,tki->t", adjacency, adjacency, adjacency, optimize=True) // 2
        for index, cell in enumerate(cells):
            rows.append(dict(
                dataset=protocol, archive=archives[index], cell=cell,
                region_key="Murphy", resolution="5 kb", chrom="chr6",
                contact_class=contact, cell_cycle=phase, regional_depth=int(depths[index]),
                n_bins=n_bins, min_count=min_count, min_sep=1, n_nodes=n_bins,
                edges=int(edges[index]), possible_pairs=n_bins * (n_bins - 1) // 2,
                triangles=int(closed[index] // 3), connected_triples=int(connected[index]),
                closed_triples=int(closed[index]), open_triples=int(connected[index] - closed[index]),
            ))
    result = pd.DataFrame(rows)
    assert len(result) == n_cells * len(MIN_COUNTS)
    return result


def add_hic_population(name: str, frame: pd.DataFrame, pool_regions: bool = False) -> None:
    """Create a cell x threshold x count tensor, optionally pooling ROIs within cells."""
    frame = frame.copy()
    HIC_ARCHIVES[name] = sorted(frame.archive.astype(str).unique())
    if pool_regions:
        frame = frame.groupby(["cell", "min_count"], as_index=False)[HIC_METRICS + ["regional_depth"]].sum()
    tensor, ids = mr.tensor_from_long(frame, ["cell"], "min_count", MIN_COUNTS, HIC_METRICS)
    mr.HIC[name] = mr.TensorPopulation(tensor, ids, name)
    HIC_FRAMES[name] = frame


def add_murphy_fish() -> None:
    """Load accession-stratified per-trace Murphy HoxA count tensors."""
    path = MURPHY_CACHE / "murphy_fish_count_tables.npz"
    with np.load(path, allow_pickle=False) as cache:
        radii = cache["radii_nm"].astype(float)
        assert np.array_equal(radii, MURPHY_RADII)
        accessions = sorted({key.split("_trace_ids")[0] for key in cache.files if key.endswith("_trace_ids")})
        assert [x.removeprefix("accession_") for x in accessions] == ["4DNFI7XAFWPA", "4DNFIKV75N54"]
        for prefix in accessions:
            ids = cache[prefix + "_trace_ids"].astype(str)
            edges = cache[prefix + "_edges"].astype(np.int64)
            connected = cache[prefix + "_connected"].astype(np.int64)
            closed = cache[prefix + "_closed"].astype(np.int64)
            possible = cache[prefix + "_possible"].astype(np.int64)
            assert edges.shape == connected.shape == closed.shape == (len(ids), len(radii))
            assert possible.shape == (len(ids),) and len(np.unique(ids)) == len(ids)
            tensor = np.stack([edges, np.repeat(possible[:, None], len(radii), axis=1), closed, connected], axis=2)
            name = "Murphy|" + prefix.removeprefix("accession_")
            mr.POPULATIONS[name] = mr.TensorPopulation(tensor, ids, name)


def build_comparisons(hic: pd.DataFrame, data_root: Path) -> None:
    """Construct exactly 11 comparisons and their bootstrap populations."""
    mr.POPULATIONS.clear()
    mr.HIC.clear()
    mr.COMPARISONS.clear()
    HIC_FRAMES.clear()
    HIC_ARCHIVES.clear()

    # Drosophila: native ORCA graphs and the common 20-cell scHi-C cohort.
    dros = pd.read_csv(data_root / "drosophila_graph_metrics.csv.gz")
    fish = dros[dros.dataset.eq("Drosophila ORCA native") & dros.region.eq("700 kb")].copy()
    fish["connected"] = fish.n_closed_triples + fish.n_open_triples
    for source_rep, label in [("10kb_rpt1", "rep1"), ("10kb_rpt2", "rep2")]:
        mr.fish_population(f"Dros|{label}", fish[fish.replicate.eq(source_rep)], ["cell"], mr.DROS_RADII,
                           ["n_pairs", "n_possible_pairs", "n_closed_triples", "connected"])
    selected = hic[hic.region_key.eq("Drosophila_700kb")]
    add_hic_population("Dros|700kb|scHi-C|all", selected)
    for rep, parts in [("rep1", ["Dros|rep1"]), ("rep2", ["Dros|rep2"]),
                       ("merged", ["Dros|rep1", "Dros|rep2"])]:
        mr.add_comparison("Drosophila", "Drosophila melanogaster", "ORCA 700 kb native 10 kb", rep,
                          "whole trace, all radii jointly", "Drosophila_700kb", "700-kb ORCA region", "10 kb", 10,
                          "scHi-C", "all", parts, "Dros|700kb|scHi-C|all", mr.DROS_RADII, 1)

    # Hafner: two regions, each compared with Nagano G1 and scNano direct only.
    hafner = pd.read_csv(data_root / "hafner_fish_per_trace.csv.gz")
    hafner["connected"] = hafner.closed_triples + hafner.open_triples
    for region in ["Hafner30_chr3", "Hafner30_chr6"]:
        mr.fish_population(f"Hafner|{region}", hafner[hafner.region_key.eq(region)], ["trace_id"], mr.MESC_RADII,
                           ["edges", "eligible_pairs", "closed_triples", "connected"])
        for protocol, contact, phase in [("Nagano_scHi-C", "all", "G1"), ("scNanoHi-C", "direct_only", "all")]:
            selected = hic[hic.region_key.eq(region) & hic.dataset.eq(protocol) & hic.contact_class.eq(contact)]
            hkey = f"Hafner|{region}|{protocol}|{contact}" + ("|G1" if phase == "G1" else "")
            add_hic_population(hkey, selected)
            mr.add_comparison("Hafner", "Mus musculus", "Hafner 2023 WT multiplexed FISH", "WT pooled traces",
                              "whole trace, all radii jointly", region, region.replace("Hafner30_", ""), "30 kb", 30,
                              protocol, contact, [f"Hafner|{region}"], hkey, mr.MESC_RADII, 1, phase)

    # Takei: pool all 20 ROIs and both haplotypes within each whole cell.
    takei = pd.read_csv(data_root / "takei_fish_per_trace.csv.gz")
    takei["connected"] = takei.closed_triples + takei.open_triples
    for rep in [1, 2]:
        mr.fish_population(f"Takei|rep{rep}", takei[takei.replicate.eq(rep)], ["cell_id"], mr.MESC_RADII,
                           ["edges", "eligible_pairs", "closed_triples", "connected"], sampling_group=f"Takei|rep{rep}")
    for protocol, contact, phase in [("Nagano_scHi-C", "all", "G1"), ("scNanoHi-C", "direct_only", "all")]:
        selected = hic[hic.region_key.str.startswith("Takei25_ROI") & hic.dataset.eq(protocol) &
                       hic.contact_class.eq(contact)]
        assert selected.region_key.nunique() == 20
        hkey = f"Takei|20ROIs|{protocol}|{contact}" + ("|G1" if phase == "G1" else "")
        add_hic_population(hkey, selected, pool_regions=True)
        mr.add_comparison("Takei", "Mus musculus", "Takei 2021 mESC DNA seqFISH+", "merged whole cells",
                          "whole cell across 20 ROIs and both haplotypes; replicate-stratified", "Takei25kb_20ROIs",
                          "20 ROIs x 60 loci", "25 kb", 25, protocol, contact, ["Takei|rep1", "Takei|rep2"], hkey,
                          mr.MESC_RADII, 1, phase)

    # Murphy HoxA: actual 52-locus FISH traces and native Hi-C count matrices.
    add_murphy_fish()
    parts = ["Murphy|4DNFI7XAFWPA", "Murphy|4DNFIKV75N54"]
    for protocol, contact, phase in [("Nagano_scHi-C", "all", "G1"), ("scNanoHi-C", "direct_only", "all")]:
        hkey = f"Murphy|{protocol}|{contact}" + ("|G1" if phase == "G1" else "")
        add_hic_population(hkey, murphy_per_cell(protocol))
        mr.add_comparison("Murphy", "Mus musculus", "Murphy 2024 multiplexed DNA-FISH", "pooled biological replicates",
                          "accession-stratified whole trace, all radii jointly", "Murphy",
                          "chr6:52.090-52.350 Mb; 52 measured HoxA loci", "5 kb", 5, protocol, contact, parts, hkey,
                          mr.MESC_RADII, 1, phase)

    assert len(mr.COMPARISONS) == 11
    assert len(mr.POPULATIONS) == 8 and len(mr.HIC) == 9
    assert sum(comp.meta["family"] == "Drosophila" for comp in mr.COMPARISONS) == 3
    assert sum(comp.meta["family"] == "Hafner" for comp in mr.COMPARISONS) == 4
    assert sum(comp.meta["family"] == "Takei" for comp in mr.COMPARISONS) == 2
    assert sum(comp.meta["family"] == "Murphy" for comp in mr.COMPARISONS) == 2
    for comp in mr.COMPARISONS:
        expected = 404 if comp.meta["hic_protocol"] == "Nagano_scHi-C" else (
            288 if comp.meta["hic_protocol"] == "scNanoHi-C" else 20)
        assert comp.meta["n_hic_cells"] == expected


def provenance(comp: mr.Comparison) -> dict:
    meta = comp.meta
    family, protocol = meta["family"], meta["hic_protocol"]
    if family == "Murphy":
        hic_source = (MURPHY_CACHE / MURPHY_NPZ[protocol]).relative_to(ROOT).as_posix()
        fish_source = (MURPHY_CACHE / "murphy_fish_count_tables.npz").relative_to(ROOT).as_posix()
        count_source = "Native symmetric integer Hi-C pair-count matrices; each threshold applied directly"
    else:
        hic_source = COMBINED_CACHE.relative_to(ROOT).as_posix()
        fish_source = {
            "Drosophila": "data/processed/drosophila_graph_metrics.csv.gz",
            "Hafner": "data/processed/hafner_fish_per_trace.csv.gz",
            "Takei": "data/processed/takei_fish_per_trace.csv.gz",
        }[family]
        count_source = "Processed original mapped/aggregated integer pair counts; each threshold applied directly"
    mapping = {
        "Nagano_scHi-C": "Validated mm9-to-mm10 fragment-end mapping; corrected G1 annotation",
        "scNanoHi-C": "Native mm10 midpoints; read-name/alignment-pair deduplication; direct contacts only",
        "scHi-C": "Original unbalanced Drosophila integer pair counts on the native 10-kb grid",
    }[protocol]
    return dict(
        design_id=meta["comparison_id"].rsplit("|MC", 1)[0],
        source_archives=";".join(HIC_ARCHIVES[comp.hic_key]), hic_source_path=hic_source,
        hic_mapping_provenance=mapping, hic_count_provenance=count_source,
        fish_source_path=fish_source,
        fish_graph_provenance="Per-sampling-unit integer distance-graph counts; all radii resampled jointly",
        fish_min_count="not_applicable", fish_threshold_note="FISH distance graphs have no read-count threshold",
        analysis_script="src/figures/supplementary_min_count_recovery.py",
        point_estimate_only=False, bootstrap_performed=True,
    )


def original_counts(comp: mr.Comparison, min_count: int) -> tuple[np.ndarray, np.ndarray]:
    fish = sum((mr.POPULATIONS[name].tensor.sum(axis=0, dtype=np.int64) for name in comp.fish_parts),
               np.zeros((len(comp.radii), 4), dtype=np.int64))
    hic = mr.HIC[comp.hic_key].tensor[:, min_count - 1].sum(axis=0, dtype=np.int64)
    return fish, hic


def build_results(n_bootstrap: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute 55 original estimates, radius curves, and threshold-specific CIs."""
    fish_boot = {}
    fish_seeds = {}
    for name in sorted({part for comp in mr.COMPARISONS for part in comp.fish_parts}):
        population = mr.POPULATIONS[name]
        fish_seeds[name] = mr.stable_seed(population.sampling_group)
        fish_boot[name] = mr.sample_counts(population, n_bootstrap)
        print(f"Bootstrap FISH {name}: {population.n} units", flush=True)
    hic_boot = {}
    hic_seeds = {}
    for name in sorted({comp.hic_key for comp in mr.COMPARISONS}):
        population = mr.HIC[name]
        hic_seeds[name] = mr.stable_seed(population.sampling_group)
        hic_boot[name] = mr.sample_counts(population, n_bootstrap)
        print(f"Bootstrap Hi-C {name}: {population.n} cells x {len(MIN_COUNTS)} thresholds", flush=True)

    curves, estimates = [], []
    for number, comp in enumerate(mr.COMPARISONS, 1):
        f_original, _ = original_counts(comp, 1)
        f_boot = sum((fish_boot[name] for name in comp.fish_parts),
                     np.zeros((n_bootstrap, len(comp.radii), 4), dtype=float))
        h_boot_all = hic_boot[comp.hic_key]
        for min_count in MIN_COUNTS:
            f, h = original_counts(comp, min_count)
            assert np.array_equal(f, f_original)
            with np.errstate(divide="ignore", invalid="ignore"):
                q2, q3 = mr.curve_values(f, h)
            result = solve_all_intersections(comp.radii, q2, q3)
            status, rc, pc = mr.bootstrap_status(result)
            current = HIC_FRAMES[comp.hic_key]
            current = current[current.min_count.eq(min_count)]
            meta = dict(comp.meta)
            comparison_id = meta["comparison_id"].rsplit("|MC", 1)[0] + f"|MC{min_count}"
            identity = meta | dict(comparison_id=comparison_id, min_count=min_count)
            for index, radius in enumerate(comp.radii):
                curves.append(identity | dict(
                    radius_nm=radius, q2=q2[index], q3=q3[index],
                    fish_edges=int(f[index, 0]), fish_pairs=int(f[index, 1]),
                    fish_closed=int(f[index, 2]), fish_connected=int(f[index, 3]),
                    hic_edges=int(h[0]), hic_pairs=int(h[1]), hic_closed=int(h[2]), hic_connected=int(h[3]),
                    hic_regional_depth=int(current.regional_depth.sum()),
                ))

            h_boot = h_boot_all[:, min_count - 1, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                q2_boot = h_boot[:, 0, None] / f_boot[:, :, 0] * f_boot[:, :, 1] / h_boot[:, 1, None]
                q3_boot = np.divide(
                    h_boot[:, 2, None] * f_boot[:, :, 3], h_boot[:, 3, None] * f_boot[:, :, 2],
                    out=np.full(f_boot.shape[:2], np.nan),
                    where=(f_boot[:, :, 2] > 0) & (h_boot[:, 3, None] > 0),
                )
            counts = {"unique_valid": 0, "no_valid_intersection": 0, "nonunique_valid": 0}
            rc_values, pc_values = [], []
            for bootstrap in range(n_bootstrap):
                replicate = solve_all_intersections(comp.radii, q2_boot[bootstrap], q3_boot[bootstrap])
                replicate_status, replicate_rc, replicate_pc = mr.bootstrap_status(replicate)
                counts[replicate_status] += 1
                if replicate_status == "unique_valid":
                    rc_values.append(replicate_rc)
                    pc_values.append(replicate_pc)
            rc_mean, rc_sd, rc_low, rc_high = mr.summarize(rc_values)
            pc_mean, pc_sd, pc_low, pc_high = mr.summarize(pc_values)
            estimates.append(identity | dict(
                status=status, rc_nm=rc, p_c=pc,
                n_intersections=len(result.intersections), n_valid_intersections=len(result.valid_intersections),
                n_nonfinite_segments=result.n_nonfinite_segments,
                n_hic_cells_with_edges=int(current.groupby("cell").edges.sum().gt(0).sum()),
                hic_regional_depth=int(current.regional_depth.sum()), hic_edges=int(h[0]),
                hic_possible_pairs=int(h[1]), hic_closed_triples=int(h[2]), hic_connected_triples=int(h[3]),
                n_bootstrap=n_bootstrap, seed=mr.SEED,
                fish_bootstrap_seeds=";".join(f"{part}:{fish_seeds[part]}" for part in comp.fish_parts),
                hic_bootstrap_seed=hic_seeds[comp.hic_key],
                n_bootstrap_unique_valid=counts["unique_valid"],
                n_bootstrap_no_valid=counts["no_valid_intersection"],
                n_bootstrap_nonunique=counts["nonunique_valid"],
                unique_valid_fraction=counts["unique_valid"] / n_bootstrap,
                bootstrap_rc_mean_nm=rc_mean, bootstrap_rc_sd_nm=rc_sd,
                rc_ci_low_nm=rc_low, rc_ci_high_nm=rc_high,
                bootstrap_p_c_mean=pc_mean, bootstrap_p_c_sd=pc_sd,
                p_c_ci_low=pc_low, p_c_ci_high=pc_high,
                uncertainty_condition="95% percentile interval conditional on a unique valid intersection",
                q_interpretation="Operational contact recovery; not a direct biochemical ligation probability",
                **provenance(comp),
            ))
        print(f"Recovery design {number}/11: {comp.meta['comparison_id']}", flush=True)

    curves = pd.DataFrame(curves)
    estimates = pd.DataFrame(estimates)
    assert len(estimates) == 55 and estimates.comparison_id.is_unique
    assert len(curves) == 3 * 5 * 13 + 8 * 5 * 11 == 635
    assert estimates.n_hic_cells_with_edges.between(0, estimates.n_hic_cells).all()
    assert estimates.loc[estimates.status.ne("unique_valid"), ["rc_nm", "p_c"]].isna().all().all()
    assert np.isfinite(estimates.loc[estimates.status.eq("unique_valid"), ["rc_nm", "p_c"]]).all().all()
    for low, high in [("rc_ci_low_nm", "rc_ci_high_nm"), ("p_c_ci_low", "p_c_ci_high")]:
        both = estimates[[low, high]].notna().all(axis=1)
        assert (estimates[low].notna() == estimates[high].notna()).all()
        assert (estimates.loc[both, low] <= estimates.loc[both, high]).all()
    return curves, estimates


def max_finite_difference(a, b) -> float:
    difference = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    difference = difference[np.isfinite(difference)]
    return float(difference.max()) if len(difference) else 0.0


def original_regressions(curves: pd.DataFrame, estimates: pd.DataFrame,
                         data_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Regression-test unchanged designs and the true Murphy HoxA MC1 inputs."""
    curve_checks, root_checks = [], []
    count_columns = ["fish_edges", "fish_pairs", "fish_closed", "fish_connected",
                     "hic_edges", "hic_pairs", "hic_closed", "hic_connected"]

    # Nine retained legacy designs retain exact MC1 and MC2 curves/intersections.
    new = curves[curves.family.ne("Murphy") & curves.min_count.isin([1, 2])].copy()
    old = pd.read_csv(data_root / "matched_recovery" / "matched_recovery_original_curves.csv")
    old = old[old.comparison_id.isin(new.comparison_id)].copy()
    merged = new.merge(old, on=["comparison_id", "radius_nm"], suffixes=("_new", "_old"), validate="1:1")
    assert len(new) == len(old) == len(merged) == 210
    for comparison_id, group in merged.groupby("comparison_id", sort=False):
        counts_exact = all(np.array_equal(group[x + "_new"].to_numpy(), group[x + "_old"].to_numpy())
                           for x in count_columns)
        q2_difference = max_finite_difference(group.q2_new, group.q2_old)
        q3_difference = max_finite_difference(group.q3_new, group.q3_old)
        passed = (counts_exact and np.allclose(group.q2_new, group.q2_old, rtol=0, atol=1e-12, equal_nan=True)
                  and np.allclose(group.q3_new, group.q3_old, rtol=0, atol=1e-12, equal_nan=True))
        curve_checks.append(dict(reference="matched_recovery MC1/MC2", comparison_id=comparison_id,
                                 family=group.family_new.iloc[0], min_count=int(group.min_count_new.iloc[0]),
                                 n_radii=len(group), max_abs_q2_difference=q2_difference,
                                 max_abs_q3_difference=q3_difference, source_counts_exact=counts_exact, passed=passed))

    new_estimates = estimates[estimates.family.ne("Murphy") & estimates.min_count.isin([1, 2])].copy()
    old_estimates = pd.read_csv(data_root / "matched_recovery" / "original_intersection_estimates.csv")
    old_estimates = old_estimates[old_estimates.comparison_id.isin(new_estimates.comparison_id)]
    roots = new_estimates.merge(old_estimates, on="comparison_id", suffixes=("_new", "_old"), validate="1:1")
    assert len(roots) == 18
    for row in roots.itertuples(index=False):
        rc_difference = max_finite_difference([row.rc_nm], [row.original_rc_nm])
        pc_difference = max_finite_difference([row.p_c], [row.original_q])
        passed = (row.status == row.original_status and row.n_intersections_new == row.n_intersections_old
                  and np.allclose([row.rc_nm], [row.original_rc_nm], rtol=0, atol=1e-10, equal_nan=True)
                  and np.allclose([row.p_c], [row.original_q], rtol=0, atol=1e-12, equal_nan=True))
        root_checks.append(dict(reference="matched_recovery MC1/MC2", comparison_id=row.comparison_id,
                                family=row.family_new, min_count=row.min_count_new, status_new=row.status,
                                status_old=row.original_status, max_abs_rc_difference_nm=rc_difference,
                                max_abs_pc_difference=pc_difference, passed=passed))

    # Murphy is independently checked against the established G1/direct analysis.
    murphy = curves[curves.family.eq("Murphy") & curves.min_count.eq(1)].copy()
    old_murphy = pd.read_csv(PAIRWISE_CURVES)
    old_murphy = old_murphy[old_murphy.comparison_id.isin(murphy.comparison_id)]
    murphy_merged = murphy.merge(old_murphy, on=["comparison_id", "radius_nm"], suffixes=("_new", "_old"), validate="1:1")
    assert len(murphy_merged) == 22
    for comparison_id, group in murphy_merged.groupby("comparison_id", sort=False):
        q2_difference = max_finite_difference(group.q2_new, group.q2_old)
        q3_difference = max_finite_difference(group.q3_new, group.q3_old)
        passed = (np.allclose(group.q2_new, group.q2_old, rtol=0, atol=1e-12, equal_nan=True)
                  and np.allclose(group.q3_new, group.q3_old, rtol=0, atol=1e-12, equal_nan=True))
        curve_checks.append(dict(reference="Murphy G1/direct MC1", comparison_id=comparison_id, family="Murphy",
                                 min_count=1, n_radii=len(group), max_abs_q2_difference=q2_difference,
                                 max_abs_q3_difference=q3_difference, source_counts_exact=True, passed=passed))

    reference = pd.read_csv(PAIRWISE_ESTIMATES)
    reference = reference[reference.comparison_id.isin(murphy.comparison_id)]
    assert len(reference) == 2 and set(reference.n_hic_cells) == {288, 404}
    murphy_roots = estimates[estimates.family.eq("Murphy") & estimates.min_count.eq(1)].merge(
        reference, on="comparison_id", suffixes=("_new", "_old"), validate="1:1")
    for row in murphy_roots.itertuples(index=False):
        rc_difference = max_finite_difference([row.rc_nm_new], [row.rc_nm_old])
        pc_difference = max_finite_difference([row.p_c], [row.q])
        passed = (row.status_new == row.status_old and row.n_hic_cells_new == row.n_hic_cells_old
                  and np.allclose([row.rc_nm_new], [row.rc_nm_old], rtol=0, atol=1e-10, equal_nan=True)
                  and np.allclose([row.p_c], [row.q], rtol=0, atol=1e-12, equal_nan=True))
        root_checks.append(dict(reference="Murphy G1/direct MC1", comparison_id=row.comparison_id, family="Murphy",
                                min_count=1, status_new=row.status_new, status_old=row.status_old,
                                max_abs_rc_difference_nm=rc_difference, max_abs_pc_difference=pc_difference, passed=passed))

    curve_checks = pd.DataFrame(curve_checks)
    root_checks = pd.DataFrame(root_checks)
    assert len(curve_checks) == 20 and curve_checks.passed.all(), curve_checks[~curve_checks.passed]
    assert len(root_checks) == 20 and root_checks.passed.all(), root_checks[~root_checks.passed]
    curve_checks.to_csv(REGRESSION_CURVES_PATH, index=False)
    root_checks.to_csv(REGRESSION_ROOTS_PATH, index=False)
    print("Original regressions passed: 20 curves and 20 intersections", flush=True)
    return curve_checks, root_checks


def displayed_estimates(estimates: pd.DataFrame) -> pd.DataFrame:
    """Rows shown in the supplementary figure: three families, thresholds 1-4."""
    return estimates[estimates.family.isin(DISPLAY_FAMILIES) & estimates.min_count.isin(DISPLAY_MIN_COUNTS)]


def plot_figure(estimates: pd.DataFrame, n_bootstrap: int) -> None:
    """Supplementary Fig. S11: 3 x 2 grid of square panels (a)-(f), min_count 1-4.

    Rows are Drosophila, Hafner, and Takei; columns are r_c and p_c. Whiskers are
    asymmetric 95% bootstrap intervals; lower-rail symbols mark thresholds without a
    unique valid intersection. Axes are placed explicitly (inches) so every subplot
    is exactly square.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    shown = displayed_estimates(estimates)
    xmax = max(DISPLAY_MIN_COUNTS)
    xlim = (0.75, xmax + 0.25)
    fs_tick, fs_label, fs_col, fs_letter, fs_note, fs_leg, fs_title = 9.5, 10.5, 11.5, 13, 9, 9, 12
    colors = {"blue": "#0072B2", "orange": "#D55E00", "green": "#009E73", "purple": "#7B3294"}
    dros_style = {"rep1": ("blue", "o"), "rep2": ("orange", "s"), "merged": ("green", "s")}
    protocol_color = {"Nagano_scHi-C": "blue", "scNanoHi-C": "purple"}
    ylim = {"rc_nm": (0, 1050), "p_c": (0, 1.05)}
    yticks = {"rc_nm": np.arange(0, 1001, 200), "p_c": np.arange(0, 1.001, 0.25)}
    rail = {metric: 0.025 * ylim[metric][1] for metric in ylim}
    ylabel = {"rc_nm": r"$r_c$ (nm)", "p_c": r"$p_c$ (source q)"}
    low_high = {"rc_nm": ("rc_ci_low_nm", "rc_ci_high_nm"), "p_c": ("p_c_ci_low", "p_c_ci_high")}
    params = {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
              "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
              "xtick.major.size": 4, "ytick.major.size": 4, "xtick.labelsize": fs_tick,
              "ytick.labelsize": fs_tick, "figure.facecolor": "white", "savefig.facecolor": "white"}

    sq, left, mid_gap, right, row_gap = 1.58, 0.98, 0.98, 0.32, 0.27
    top, bottom_ax, legend_h = 0.60, 0.55, 1.12
    width = left + sq + mid_gap + sq + right
    height = top + 3 * sq + 2 * row_gap + bottom_ax + legend_h

    with plt.rc_context(params):
        fig = plt.figure(figsize=(width, height))
        fig.text(0.5, 1 - 0.07 / height, "Matched-recovery sensitivity to the Hi-C minimum pair count",
                 ha="center", va="top", fontsize=fs_title)
        axes = {}
        for i, family in enumerate(DISPLAY_FAMILIES):
            family_data = shown[shown.family.eq(family)]
            valid = [int(family_data[family_data.min_count.eq(mc)].status.eq("unique_valid").sum())
                     for mc in DISPLAY_MIN_COUNTS]
            for j, metric in enumerate(["rc_nm", "p_c"]):
                x0 = left + j * (sq + mid_gap)
                y0 = legend_h + bottom_ax + (2 - i) * (sq + row_gap)
                ax = fig.add_axes([x0 / width, y0 / height, sq / width, sq / height])
                ax.set_box_aspect(1)
                axes[(i, j)] = ax
                lo_col, hi_col = low_high[metric]
                for _, design in family_data.groupby("design_id", sort=False):
                    design = design.sort_values("min_count")
                    first = design.iloc[0]
                    if family == "Drosophila":
                        color_key, marker = dros_style[first.fish_group]
                    else:
                        color_key, marker = protocol_color[first.hic_protocol], "o"
                    dashed = family == "Hafner" and first.region_key.endswith("chr6")
                    if dashed:
                        marker = "s"
                    color = colors[color_key]
                    ok = design[design.status.eq("unique_valid")]
                    x = ok.min_count.to_numpy(float)
                    y = ok[metric].to_numpy(float)
                    lo, hi = ok[lo_col].to_numpy(float), ok[hi_col].to_numpy(float)
                    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=color, elinewidth=1.3,
                                capsize=3.6, capthick=1.0, alpha=0.55, zorder=2)
                    ax.plot(x, y, color=color, lw=1.5, ls=(0, (5.55 / 1.5, 2.4 / 1.5)) if dashed else "-",
                            alpha=0.95, zorder=3)
                    ax.plot(x, y, ls="none", marker=marker, ms=5.6 if marker == "s" else 6.2,
                            mfc="white", mec=color, mew=1.3, alpha=0.95, zorder=4)
                    for status, symbol, size in [("no_valid_intersection", "x", 6.5), ("nonunique_valid", "+", 7)]:
                        gap = design[design.status.eq(status)].min_count.to_numpy(float)
                        if len(gap):
                            ax.plot(gap, np.full(len(gap), rail[metric]), ls="none", marker=symbol,
                                    ms=size, mec=color, mew=1.2, zorder=1)
                ax.set_xlim(*xlim)
                ax.set_ylim(*ylim[metric])
                ax.set_xticks(DISPLAY_MIN_COUNTS)
                ax.set_yticks(yticks[metric])
                if metric == "p_c":
                    ax.set_yticklabels([f"{t:.2f}" for t in yticks[metric]])
                for spine in ("top", "right"):
                    ax.spines[spine].set_visible(False)
                if i < len(DISPLAY_FAMILIES) - 1:
                    ax.tick_params(labelbottom=False)
                else:
                    ax.set_xlabel("Hi-C minimum pair count", fontsize=10, labelpad=3)
                ax.set_ylabel(f"{family}\n{ylabel[metric]}", fontsize=fs_label, labelpad=4)
                ax.text(0.04, 0.965, "Unique valid: " + "/".join(map(str, valid)), transform=ax.transAxes,
                        ha="left", va="top", fontsize=fs_note, color="#444444")
                ax.annotate(f"({'abcdef'[i * 2 + j]})", xy=(0, 1), xycoords="axes fraction",
                            xytext=(-(left - 0.05) * 72, 6), textcoords="offset points",
                            fontsize=fs_letter, fontweight="bold", ha="left", va="bottom")
        for j, title in enumerate(["Interaction radius", "Source recovery"]):
            axes[(0, j)].set_title(title, fontsize=fs_col, pad=7)

        def handle(color, marker="o", ls="-"):
            return Line2D([], [], color=color, lw=1.5, ls=ls, marker=marker, ms=6, mfc="white", mew=1.3)

        grey = "#333333"
        entries = [
            (handle(colors["blue"]), "Drosophila rep1"), (handle(colors["orange"]), "Drosophila rep2"),
            (handle(colors["green"]), "Drosophila merged"), (handle(colors["blue"]), "Nagano G1 (404 cells)"),
            (handle(colors["purple"]), "scNano direct only"), (handle(grey), "Hafner chr3"),
            (handle(grey, "s", (0, (5, 2.2))), "Hafner chr6"),
            (Line2D([], [], color="#555555", marker="|", ls="none", ms=9, mew=1.2), "95% bootstrap CI"),
            (Line2D([], [], color="#555555", marker="x", ls="none", ms=6.5, mew=1.2), "No valid intersection"),
            (Line2D([], [], color="#555555", marker="+", ls="none", ms=7, mew=1.2), "Nonunique valid intersections"),
        ]
        fig.legend([e[0] for e in entries], [e[1] for e in entries], loc="lower center",
                   bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=fs_leg, frameon=False, handlelength=2.4,
                   columnspacing=1.6, labelspacing=0.45, handletextpad=0.6)
        FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
        for extension in ["png", "pdf", "svg"]:
            fig.savefig(FIGURE_PATH.with_suffix("." + extension), dpi=450 if extension == "png" else None)
        plt.close(fig)
    print(f"Saved {FIGURE_PATH.with_suffix('').relative_to(ROOT).as_posix()}.png/.pdf/.svg", flush=True)


def build_caption(n_bootstrap: int) -> str:
    return (
        "Supplementary Fig. | Dependence of matched-recovery estimates on the Hi-C minimum pair count. "
        "Interaction radius r_c (left; panels a, c, e) and source recovery p_c (the source q; right; panels b, d, f) "
        "are shown for 9 designs at min_count = 1, 2, 3 and 4: Drosophila (3; top row), Hafner (4; middle row), "
        "and Takei (2; bottom row). "
        "Nagano includes exactly 404 QC-passing G1 cells; scNanoHi-C includes only direct contacts (288 cells). "
        f"Whiskers are asymmetric 95% percentile confidence intervals from {n_bootstrap:,} deterministic whole-cell "
        "bootstrap repetitions at each threshold, conditional on a unique valid intersection. FISH traces are "
        "resampled jointly across radii with accession/replicate stratification; Takei regions are pooled within "
        "each cell before resampling. Only unique valid original intersections receive numerical r_c and p_c "
        "values; no-valid and nonunique outcomes remain visible as gaps and lower-rail symbols. FISH uses "
        "distance graphs and has no read-count threshold. The Murphy HoxA designs and min_count = 5 are "
        "computed but not displayed; they are kept in the source data."
    )


def displayed_scope() -> dict:
    return dict(families=list(DISPLAY_FAMILIES), min_counts=list(DISPLAY_MIN_COUNTS),
                n_designs=9, design_counts={"Drosophila": 3, "Hafner": 4, "Takei": 2},
                panels="3 x 2 grid of square subplots, panels (a)-(f)",
                not_displayed="Murphy HoxA designs (2) and min_count = 5; present in the source data")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_analysis(n_bootstrap: int = DEFAULT_BOOTSTRAP, data_root: Path | None = None) -> pd.DataFrame:
    started = time.time()
    validate_settings(n_bootstrap)
    data_root = (data_root or PROCESSED).resolve()
    hic = load_combined_hic(data_root)
    build_comparisons(hic, data_root)
    curves, estimates = build_results(n_bootstrap)
    curve_checks, root_checks = original_regressions(curves, estimates, data_root)
    SOURCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    curves.to_csv(CURVES_PATH, index=False)
    estimates.to_csv(SOURCE_PATH, index=False)
    plot_figure(estimates, n_bootstrap)
    caption = build_caption(n_bootstrap)
    CAPTION_PATH.write_text(caption + "\n", encoding="utf-8")
    outputs = [SOURCE_PATH, CURVES_PATH, REGRESSION_CURVES_PATH, REGRESSION_ROOTS_PATH,
               *sorted(FIGURE_PATH.parent.glob("figS_min_count_recovery.*"))]
    manifest = dict(
        status="completed", generated_utc=datetime.now(timezone.utc).isoformat(),
        runtime_seconds=time.time() - started, min_counts=list(MIN_COUNTS), n_bootstrap=n_bootstrap,
        seed_base=mr.SEED, n_designs=11, n_point_estimates=len(estimates), n_curve_rows=len(curves),
        design_counts={"Drosophila": 3, "Hafner": 4, "Takei": 2, "Murphy": 2},
        displayed=displayed_scope(),
        nagano_scope="G1 only; exactly 404 QC-passing cells",
        scnano_scope="direct_only contacts only; 288 cells", scnano_all_pairs_included=False,
        murphy_reference="Murphy 2024 HoxA; chr6:52.090-52.350 Mb; 52 measured 5-kb loci",
        huang_included=False, fish_threshold_policy="FISH distance graphs have no read-count threshold",
        estimand="Pooled graph-count ratios; p_c is source q at a unique valid q2/q3 intersection",
        uncertainty=("2.5th/97.5th whole-cell bootstrap percentiles at every threshold, conditional on a unique "
                     "valid intersection; FISH and Hi-C sampling units resampled independently"),
        no_solution_policy="No-valid and nonunique original outcomes retain missing r_c/p_c and visible figure gaps",
        regressions=dict(original_curves=len(curve_checks), original_intersections=len(root_checks), all_passed=True,
                         max_abs_q2_difference=float(curve_checks.max_abs_q2_difference.max()),
                         max_abs_q3_difference=float(curve_checks.max_abs_q3_difference.max()),
                         max_abs_rc_difference_nm=float(root_checks.max_abs_rc_difference_nm.max()),
                         max_abs_pc_difference=float(root_checks.max_abs_pc_difference.max())),
        status_counts={str(mc): estimates[estimates.min_count.eq(mc)].status.value_counts().to_dict()
                       for mc in MIN_COUNTS},
        processed_inputs=[COMBINED_CACHE.relative_to(ROOT).as_posix(),
                          "data/processed/drosophila_graph_metrics.csv.gz",
                          "data/processed/hafner_fish_per_trace.csv.gz", "data/processed/takei_fish_per_trace.csv.gz",
                          (MURPHY_CACHE / "murphy_fish_count_tables.npz").relative_to(ROOT).as_posix(),
                          *[ (MURPHY_CACHE / name).relative_to(ROOT).as_posix() for name in MURPHY_NPZ.values() ]],
        caption=caption,
        outputs={path.relative_to(ROOT).as_posix(): dict(bytes=path.stat().st_size, sha256=sha256(path))
                 for path in outputs if path.is_file()},
    )
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items()
                      if key in ["status", "runtime_seconds", "n_designs", "n_point_estimates", "n_curve_rows",
                                 "regressions", "status_counts"]}, indent=2), flush=True)
    return estimates


def plot_only() -> pd.DataFrame:
    """Redraw the figure and caption from the saved source table; refresh manifest entries."""
    estimates = pd.read_csv(SOURCE_PATH)
    n_bootstrap = int(estimates.n_bootstrap.iloc[0])
    plot_figure(estimates, n_bootstrap)
    caption = build_caption(n_bootstrap)
    CAPTION_PATH.write_text(caption + "\n", encoding="utf-8")
    if MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest.update(displayed=displayed_scope(), caption=caption,
                        figure_regenerated_utc=datetime.now(timezone.utc).isoformat())
        for path in sorted(FIGURE_PATH.parent.glob("figS_min_count_recovery.*")):
            manifest["outputs"][path.relative_to(ROOT).as_posix()] = dict(bytes=path.stat().st_size,
                                                                          sha256=sha256(path))
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return estimates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP,
                        help="Whole-cell bootstrap repetitions per threshold (default: 1000)")
    parser.add_argument("--data-root", type=Path,
                        help="Optional processed-data root (default: repository data/processed)")
    parser.add_argument("--plot-only", action="store_true",
                        help="Redraw figure/caption from the saved source table without recomputing")
    args = parser.parse_args()
    if args.plot_only:
        plot_only()
    else:
        run_analysis(n_bootstrap=args.n_bootstrap, data_root=args.data_root)


if __name__ == "__main__":
    main()
