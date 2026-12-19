"""Supplementary sensitivity analysis for capture radius and contact recovery.

Rows: HCT116 localization noise, HCT116 cell number at matched native sparsity,
Nagano G1 scHi-C cell number (404 QC-passing cells), Lee 2023 mESC regional
valid-pair depth, and artificial HCT116 sparsity in initially complete cells.
Error bars are sample SDs over independent replicates with a unique valid
q2/q3 intersection.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "src" / "figures"
CACHE = HERE / "cache"
OUTPUT_DIR = ROOT / "results" / "figures"
SOURCE_DIR = ROOT / "results" / "source_data"
sys.path.insert(0, str(ROOT / "src" / "figures"))
import transitivity_workflow as w

SEED = 20261208
RADII = w.MOUSE_RADII.copy()
COUNTS = w.COUNT_COLUMNS
FISH_ACCESSION = "HCT116_chr21-34-37Mb_untreated"
FISH_PKL = ROOT / "data" / "processed" / "fish" / "human_bintu" / "human_bintu_2018_hct116_chr21_34_37mb_untreated.pkl"
FISH_METRICS = ROOT / "data" / "processed" / "preprocessing_notebooks" / "outputs" / "06_Human_Bintu_FISH_Preprocessing" / "per_trace_metrics.csv.gz"
NOISE_LEVELS = [0, 25, 50, 100, 200, 250]
FISH_CELL_LEVELS = [20, 50, 100, 200, 500, 1000, 2000]
NAGANO_G1_N = 404
NAGANO_G1_CACHE = CACHE / "nagano_g1_cells.csv"
NAGANO_HIC = CACHE / "hic_all_regions_per_cell.csv.gz"
NAGANO_FISH = CACHE / "hafner_wt_trace_metrics.csv.gz"
NAGANO_CELL_LEVELS = [20, 50, 100, 200, 400]
NAGANO_SWEEP_LEVELS = [*NAGANO_CELL_LEVELS, NAGANO_G1_N]
LEE_CONTACT_LEVELS = [1000, 2500, 5000, 7500, 10000, 12000]
SPARSITY_LEVELS = [0, 20, 40, 60, 80]
TRUE_RADIUS = 300.0
TRUE_Q = 0.2
N_DESIGN_CELLS = 60
SPARSITY_TOLERANCE = 0.0005

ROW_ORDER = ["fish_noise", "fish_cells", "nagano_cells", "lee_contacts", "fish_sparsity"]
ROW_LABEL = {
    "fish_noise": "FISH localization noise",
    "fish_cells": "FISH cell number",
    "nagano_cells": "Nagano G1 scHi-C cell number",
    "lee_contacts": "Lee 2023 mESC contact depth",
    "fish_sparsity": "FISH artificial sparsity",
}


def load_nagano_g1_cells() -> set[str]:
    """Load the verified 404-cell G1 cohort derived from the GEO QC table."""
    frame = pd.read_csv(NAGANO_G1_CACHE)
    assert len(frame) == NAGANO_G1_N and frame.cell_id.nunique() == NAGANO_G1_N
    assert frame.group.eq("G1").all() and frame.passed_qc.eq(1).all()
    return set(frame.cell_id.astype(str).str.replace(".", "_", regex=False))


def stable_seed(label: str) -> int:
    return w.stable_seed("main_sensitivity|" + label)


def adjacency_counts(adjacency: np.ndarray) -> np.ndarray:
    """Fast additive graph counts for small (65--96 node) undirected graphs."""
    a = np.asarray(adjacency, dtype=np.uint8)
    np.fill_diagonal(a, 0)
    n = len(a)
    degree = a.sum(axis=1, dtype=np.int64)
    edges = int(degree.sum() // 2)
    # At most 95 paths of length two pass through a node, so uint8 cannot overflow.
    closed = int(((a @ a) * a).sum(dtype=np.int64) // 2)
    connected = int((degree * (degree - 1) // 2).sum())
    return np.array([edges, n * (n - 1) // 2, closed, connected], dtype=np.int64)


def coordinate_counts(xyz: np.ndarray, radii: np.ndarray = RADII) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=float)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    distances = squareform(pdist(xyz))
    result = []
    for radius in radii:
        adjacency = (distances <= radius).astype(np.uint8)
        result.append(adjacency_counts(adjacency))
    return np.asarray(result, dtype=np.int64)


def recover(fish: np.ndarray, hic: np.ndarray) -> dict:
    fish = np.asarray(fish, dtype=np.int64)
    hic = np.asarray(hic, dtype=np.int64)
    q2 = w.safe_divide(hic[0] * fish[:, 1], hic[1] * fish[:, 0])
    q3 = w.safe_divide(hic[2] * fish[:, 3], hic[3] * fish[:, 2])
    roots, status = w.solve_intersections(RADII, q2, q3)
    valid = [root for root in roots if root["valid"]]
    point = valid[0] if status == "unique_valid" else {"radius_nm": np.nan, "q": np.nan}
    return {"status": status, "rc_nm": point["radius_nm"], "q": point["q"],
            "n_intersections": len(roots), "n_valid_intersections": len(valid)}


def replicate_row(row_id: str, region: str, x: float, replicate: int, seed: int,
                  fish: np.ndarray, hic: np.ndarray, **extra) -> dict:
    return {"row_id": row_id, "region": region, "x": float(x), "replicate": int(replicate),
            "seed": int(seed), **recover(fish, hic), **extra}


def fish_tensor_from_cache() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not FISH_METRICS.is_file():
        data = w.load_fish(FISH_PKL)
        ids = np.asarray(data["trace_ids"], dtype=int)
        detected = np.isfinite(data["coordinates_nm"]).all(axis=2).sum(axis=1)
        tensor = np.asarray(
            [coordinate_counts(xyz) for xyz in data["coordinates_nm"]],
            dtype=np.int64,
        )
        return ids, detected, tensor
    columns = ["trace_id", "radius_nm", "n_detected", "edges", "eligible_pairs",
               "closed_triples", "open_triples", "accession"]
    metrics = pd.read_csv(FISH_METRICS, usecols=columns)
    metrics = metrics[metrics.accession.eq(FISH_ACCESSION)].copy()
    ids = np.sort(metrics.trace_id.unique())
    tensor = np.empty((len(ids), len(RADII), 4), dtype=np.int64)
    for k, column in enumerate(["edges", "eligible_pairs", "closed_triples"]):
        tensor[:, :, k] = metrics.pivot(index="trace_id", columns="radius_nm", values=column).loc[ids, RADII]
    connected = metrics.assign(connected_triples=metrics.closed_triples + metrics.open_triples)
    tensor[:, :, 3] = connected.pivot(index="trace_id", columns="radius_nm", values="connected_triples").loc[ids, RADII]
    detected = metrics[metrics.radius_nm.eq(RADII[0])].set_index("trace_id").loc[ids, "n_detected"].to_numpy(dtype=int)
    return ids, detected, tensor


def stratified_subset(detected: np.ndarray, n: int, rng: np.random.Generator,
                      allowed: np.ndarray | None = None) -> np.ndarray:
    """Sample whole cells without replacement, stratified by detected-locus count."""
    if allowed is None:
        allowed = np.arange(len(detected))
    values, counts = np.unique(detected[allowed], return_counts=True)
    raw = counts * n / counts.sum()
    allocation = np.floor(raw).astype(int)
    remainder = n - allocation.sum()
    if remainder:
        order = np.argsort(-(raw - allocation), kind="stable")
        allocation[order[:remainder]] += 1
    selected = []
    for value, number in zip(values, allocation):
        if number == 0:
            continue
        stratum = allowed[detected[allowed] == value]
        selected.extend(rng.choice(stratum, size=number, replace=False).tolist())
    return np.asarray(sorted(selected), dtype=int)


def sparsity_matched_subset(detected: np.ndarray, n: int, seed: int,
                            allowed: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    if allowed is None:
        allowed = np.arange(len(detected))
    target = 1.0 - detected[allowed].mean() / 83
    target_sum = int(round(detected[allowed].mean() * n))
    selected = stratified_subset(detected, n, rng, allowed)
    # Largest-remainder stratum allocation can shift the total by a few loci.
    # Find the best whole-cell swap directly; an exact swap is usually available.
    for _ in range(20):
        delta = target_sum - int(detected[selected].sum())
        if delta == 0:
            break
        unselected = np.setdiff1d(allowed, selected)
        outgoing_values = np.unique(detected[selected])
        rng.shuffle(outgoing_values)
        best_error = abs(delta)
        best_swap = None
        for outgoing_value in outgoing_values:
            incoming_values = detected[unselected]
            errors = delta + outgoing_value - incoming_values
            candidate = int(np.argmin(np.abs(errors)))
            if abs(errors[candidate]) < best_error:
                positions = np.flatnonzero(detected[selected] == outgoing_value)
                best_error = abs(int(errors[candidate]))
                best_swap = (int(rng.choice(positions)), int(unselected[candidate]))
                if best_error == 0:
                    break
        if best_swap is None:
            break
        position, incoming = best_swap
        selected[position] = incoming
    sparsity = 1.0 - detected[selected].mean() / 83
    if abs(sparsity - target) > SPARSITY_TOLERANCE:
        raise RuntimeError(f"Could not match sparsity for N={n}, seed={seed}")
    return np.sort(selected), float(sparsity)


def synthetic_reference(data: dict, indices: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fixed Bernoulli-thinned empirical FISH graphs, generated once for all FISH rows."""
    rng = np.random.default_rng(stable_seed("HCT116|synthetic_reference"))
    hic = np.zeros(4, dtype=np.int64)
    depths = []
    for index in indices:
        xyz = data["coordinates_nm"][index]
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        distances = squareform(pdist(xyz))
        truth = distances <= TRUE_RADIUS
        np.fill_diagonal(truth, False)
        upper = np.triu(truth, 1)
        retained = np.triu(rng.random(truth.shape) < TRUE_Q, 1) & upper
        synthetic = retained | retained.T
        counts = adjacency_counts(synthetic)
        hic += counts
        depths.append(int(counts[0]))
    metadata = {"n_cells": len(indices), "true_radius_nm": TRUE_RADIUS, "true_q": TRUE_Q,
                "hic_counts": hic.tolist(), "median_edges_per_cell": float(np.median(depths)),
                "observation_model": "independent Bernoulli edge retention on empirical FISH graphs"}
    return hic, metadata


def prepare_fish_design() -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    data = w.load_fish(FISH_PKL)
    ids, detected, tensor = fish_tensor_from_cache()
    assert np.array_equal(np.asarray(data["trace_ids"], dtype=int), ids)
    assert len(ids) == 11631 and data["coordinates_nm"].shape == (11631, 83, 3)
    complete = np.flatnonzero(detected == 83)
    assert len(complete) == 595
    noise_idx, noise_sparsity = sparsity_matched_subset(detected, N_DESIGN_CELLS, stable_seed("HCT116|noise_cells"))
    complete_idx = np.sort(np.random.default_rng(stable_seed("HCT116|complete_cells")).choice(
        complete, N_DESIGN_CELLS, replace=False))
    excluded = np.setdiff1d(np.arange(len(ids)), np.union1d(noise_idx, complete_idx))
    reference_idx, reference_sparsity = sparsity_matched_subset(
        detected, N_DESIGN_CELLS, stable_seed("HCT116|reference_cells"), allowed=excluded)
    hic, reference_meta = synthetic_reference(data, reference_idx)
    analysis_idx = np.setdiff1d(np.arange(len(ids)), reference_idx)
    # Regression: the fast coordinate implementation reproduces cached additive counts.
    fresh = np.sum([coordinate_counts(data["coordinates_nm"][i]) for i in noise_idx], axis=0)
    assert np.array_equal(fresh, tensor[noise_idx].sum(axis=0))
    design_meta = {
        "region": "HCT116 chr21:34.6-37.1 Mb untreated",
        "n_source_cells": len(ids), "n_loci": 83,
        "full_cohort_sparsity": float(1 - detected.mean() / 83),
        "sparsity_tolerance": SPARSITY_TOLERANCE,
        "n_complete_cells_available": len(complete),
        "noise_cell_ids": ids[noise_idx].tolist(), "noise_cell_sparsity": noise_sparsity,
        "complete_cell_ids": ids[complete_idx].tolist(),
        "reference_cell_ids": ids[reference_idx].tolist(), "reference_cell_sparsity": reference_sparsity,
        "n_cell_sweep_cohort": len(analysis_idx),
        **reference_meta,
    }
    return data, detected, tensor, noise_idx, complete_idx, {"hic": hic, "_analysis_idx": analysis_idx, **design_meta}


def run_fish_noise(data: dict, noise_idx: np.ndarray, hic: np.ndarray,
                   n_replicates: int) -> pd.DataFrame:
    rows = []
    baseline = np.sum([coordinate_counts(data["coordinates_nm"][i]) for i in noise_idx], axis=0)
    rows.append(replicate_row("fish_noise", "chr21:34.6-37.1Mb", 0, 0, stable_seed("noise|0"),
                              baseline, hic, n_cells=len(noise_idx), realized_noise_nm=0.0))
    for noise in NOISE_LEVELS[1:]:
        for rep in range(n_replicates):
            seed = stable_seed(f"noise|{noise}|{rep}")
            rng = np.random.default_rng(seed)
            fish = np.zeros((len(RADII), 4), dtype=np.int64)
            squared_displacement, n_coordinates = 0.0, 0
            displacement_sum = 0.0
            for index in noise_idx:
                original = data["coordinates_nm"][index]
                detected = np.isfinite(original).all(axis=1)
                noisy = original.copy()
                error = rng.normal(scale=noise / 1.6, size=(detected.sum(), 3))
                noisy[detected] += error
                norms = np.linalg.norm(error, axis=1)
                displacement_sum += norms.sum()
                squared_displacement += (norms ** 2).sum()
                n_coordinates += len(norms)
                fish += coordinate_counts(noisy)
            rows.append(replicate_row("fish_noise", "chr21:34.6-37.1Mb", noise, rep, seed, fish, hic,
                                      n_cells=len(noise_idx), realized_noise_nm=displacement_sum / n_coordinates,
                                      realized_rms_displacement_nm=np.sqrt(squared_displacement / n_coordinates)))
        print(f"FISH noise {noise} nm complete", flush=True)
    return pd.DataFrame(rows)


def run_fish_cells(detected: np.ndarray, tensor: np.ndarray, hic: np.ndarray,
                   analysis_idx: np.ndarray, n_replicates: int) -> tuple[pd.DataFrame, dict]:
    rows = []
    for n in FISH_CELL_LEVELS:
        for rep in range(n_replicates):
            seed = stable_seed(f"fish_cells|{n}|{rep}")
            selected, sparsity = sparsity_matched_subset(detected, n, seed, allowed=analysis_idx)
            rows.append(replicate_row("fish_cells", "chr21:34.6-37.1Mb", n, rep, seed,
                                      tensor[selected].sum(axis=0), hic, n_cells=n,
                                      realized_sparsity=sparsity))
        print(f"FISH cells {n} complete", flush=True)
    baseline_fish = tensor[analysis_idx].sum(axis=0)
    baseline = {"row_id": "fish_cells", "region": "chr21:34.6-37.1Mb",
                "reference_description": f"all {len(analysis_idx):,} held-out native-sparsity HCT116 cells",
                **recover(baseline_fish, hic)}
    return pd.DataFrame(rows), baseline


def run_fish_sparsity(data: dict, complete_idx: np.ndarray, hic: np.ndarray,
                      n_replicates: int) -> pd.DataFrame:
    rows = []
    xyz = data["coordinates_nm"][complete_idx]
    baseline = np.sum([coordinate_counts(cell) for cell in xyz], axis=0)
    rows.append(replicate_row("fish_sparsity", "chr21:34.6-37.1Mb", 0, 0, stable_seed("sparsity|0"),
                              baseline, hic, n_cells=len(xyz), realized_sparsity=0.0))
    n_loci = xyz.shape[1]
    for rep in range(n_replicates):
        seed = stable_seed(f"sparsity|{rep}")
        rng = np.random.default_rng(seed)
        orders = np.asarray([rng.permutation(n_loci) for _ in range(len(xyz))])
        for percent in SPARSITY_LEVELS[1:]:
            m = int(round(n_loci * percent / 100))
            fish = np.zeros((len(RADII), 4), dtype=np.int64)
            for cell_index, original in enumerate(xyz):
                masked = original.copy()
                masked[orders[cell_index, :m]] = np.nan
                fish += coordinate_counts(masked)
            rows.append(replicate_row("fish_sparsity", "chr21:34.6-37.1Mb", percent, rep, seed,
                                      fish, hic, n_cells=len(xyz), realized_sparsity=m / n_loci))
        if (rep + 1) % 10 == 0 or rep + 1 == n_replicates:
            print(f"FISH sparsity replicate {rep + 1}/{n_replicates}", flush=True)
    return pd.DataFrame(rows)


def mouse_fish_counts(region: str) -> np.ndarray:
    """Pool the same Hafner WT traces used by the matched-recovery estimates."""
    metrics = pd.read_csv(NAGANO_FISH)
    subset = metrics[metrics.dataset.eq("Hafner WT 30 kb") &
                     metrics.region_key.eq(f"Hafner30_{region}")].copy()
    assert not subset.empty
    subset["connected_triples"] = subset.closed_triples + subset.open_triples
    pooled = subset.groupby("radius_nm")[["edges", "eligible_pairs", "closed_triples",
                                          "connected_triples"]].sum().reindex(RADII)
    assert np.array_equal(pooled.index.to_numpy(dtype=float), RADII)
    assert pooled.notna().all().all()
    return pooled.to_numpy(dtype=np.int64)


def run_nagano_cells(n_replicates: int) -> tuple[pd.DataFrame, list[dict]]:
    """Sample only the 404 verified G1 cells from matched-recovery graph counts."""
    metrics = pd.read_csv(NAGANO_HIC)
    rows, baselines = [], []
    expected = pd.read_csv(HERE / "rc_q_estimates_cell_cycle.csv")
    g1_cells = load_nagano_g1_cells()
    hic_columns = ["edges", "possible_pairs", "closed_triples", "connected_triples"]
    for region in ["chr3", "chr6"]:
        subset = metrics[metrics.dataset.eq("Nagano_scHi-C") &
                         metrics.region_key.eq(f"Hafner30_{region}") &
                         metrics.resolution.eq("30 kb") & metrics.contact_class.eq("all") &
                         metrics.min_count.eq(1) & metrics.min_sep.eq(1)].copy()
        subset["cell"] = subset.cell.astype(str).str.replace(".", "_", regex=False)
        assert len(subset) == 1992 and subset.cell.nunique() == 1992
        subset = subset[subset.cell.isin(g1_cells)].sort_values("cell").reset_index(drop=True)
        assert len(subset) == NAGANO_G1_N and subset.cell.nunique() == NAGANO_G1_N
        assert set(subset.cell) == g1_cells
        cells = subset.cell.to_numpy()
        tensor = subset[hic_columns].to_numpy(dtype=np.int64)
        fish = mouse_fish_counts(region)
        for n in NAGANO_SWEEP_LEVELS:
            for rep in range(1 if n == NAGANO_G1_N else n_replicates):
                seed = stable_seed(f"nagano|{region}|G1|{n}|{rep}")
                if n == NAGANO_G1_N:
                    selected = np.arange(NAGANO_G1_N)
                else:
                    selected = np.random.default_rng(seed).choice(
                        NAGANO_G1_N, size=n, replace=False)
                rows.append(replicate_row("nagano_cells", region, n, rep, seed,
                                          fish, tensor[selected].sum(axis=0), n_cells=n,
                                          cell_cycle="G1",
                                          cell_ids=";".join(cells[selected]) if n <= 50 else ""))
        baseline = recover(fish, tensor.sum(axis=0))
        target = expected[(expected.region_label.eq(region)) & expected.hic_protocol.eq("Nagano_scHi-C") &
                          expected.cell_cycle.eq("G1") & expected.contact_class.eq("all") &
                          expected.min_count.eq(1) & expected.min_sep.eq(1)].iloc[0]
        assert target.n_hic_cells == NAGANO_G1_N
        assert baseline["status"] == "unique_valid"
        assert np.isclose(baseline["rc_nm"], target.rc_nm, rtol=1e-12, atol=1e-10)
        assert np.isclose(baseline["q"], target.q, rtol=1e-12, atol=1e-12)
        baselines.append({"row_id": "nagano_cells", "region": region, "cell_cycle": "G1",
                          "reference_description": f"all {NAGANO_G1_N} QC-passing Nagano G1 cells",
                          **baseline})
        print(f"Nagano G1 cells {region} complete ({NAGANO_G1_N} cells)", flush=True)
    return pd.DataFrame(rows), baselines


def lee_regional_pixels(region: str) -> tuple[dict, np.ndarray]:
    dataset_dir = ROOT / "data" / "processed" / "schic" / "mouse_lee2023_1kb_mm10"
    cells = pd.read_csv(dataset_dir / "cells.csv")
    cells = cells[cells.group.eq("ESC")].sort_values("cell_id").reset_index(drop=True)
    assert len(cells) == 94
    mapping = pd.read_csv(ROOT / "data" / "processed" / "mouse" / f"coordinate_map_{region}_Lee_2023_ESC.csv")
    bins = pd.read_csv(dataset_dir / "bins.csv.gz", usecols=["bin_id"])
    target_map = np.full(int(bins.bin_id.max()) + 1, -1, dtype=np.int32)
    original_map = np.full_like(target_map, -1)
    target_map[mapping.bin_id.to_numpy(dtype=int)] = mapping.target_index.to_numpy(dtype=int)
    original_map[mapping.bin_id.to_numpy(dtype=int)] = mapping.original_index.to_numpy(dtype=int)
    n_target = int(mapping.target_index.max()) + 1
    pixels = []
    for cell_number, cell in enumerate(cells.itertuples(index=False)):
        current = w.select_hic_pixels(ROOT / cell.output_path, target_map=target_map,
                                      original_map=original_map, n_target=n_target)
        keep = (current["sep"] >= 1) & (current["count"] > 0)
        pixels.append({"i": current["i"][keep], "j": current["j"][keep],
                       "count": current["count"][keep], "n": n_target})
    return {"cells": cells.cell_id.to_numpy(), "pixels": pixels, "n_target": n_target}, cells.cell_id.to_numpy()


def lee_full_counts(pixels_data: dict) -> np.ndarray:
    return np.sum(
        [np.array([w.sparse_counts(p["i"], p["j"], p["n"])[key] for key in COUNTS], dtype=np.int64)
         for p in pixels_data["pixels"]], axis=0)


def run_lee_contacts(n_replicates: int) -> tuple[pd.DataFrame, list[dict]]:
    rows, baselines = [], []
    metrics = pd.read_csv(ROOT / "data" / "processed" / "mouse" / "hic_region_graph_metrics.csv")
    expected = pd.read_csv(ROOT / "data" / "processed" / "mouse" / "rc_q_estimates.csv")
    for region in ["chr3", "chr6"]:
        pixels_data, _ = lee_regional_pixels(region)
        pixels = pixels_data["pixels"]
        n_cells = len(pixels)
        i = np.concatenate([p["i"] for p in pixels])
        j = np.concatenate([p["j"] for p in pixels])
        counts = np.concatenate([p["count"] for p in pixels])
        cell_index = np.concatenate([np.full(len(p["count"]), k, dtype=int) for k, p in enumerate(pixels)])
        offsets = np.searchsorted(cell_index, np.arange(n_cells + 1))
        full = int(counts.sum())
        expected_depth = 18392 if region == "chr3" else 12607
        assert full == expected_depth, (region, full)
        fish = mouse_fish_counts(region)
        hic_full = lee_full_counts(pixels_data)
        cached = metrics[(metrics.region.eq(region)) & metrics.protocol.eq("Lee 2023 ESC") &
                         metrics.min_count.eq(1) & metrics.min_sep.eq(1)].sort_values("cell")
        assert np.array_equal(hic_full, cached[COUNTS].sum().to_numpy(dtype=np.int64))
        levels = [x for x in LEE_CONTACT_LEVELS if x < full] + [full]
        for depth in levels:
            for rep in range(1 if depth == full else n_replicates):
                seed = stable_seed(f"lee|{region}|{depth}|{rep}")
                if depth == full:
                    hic = hic_full
                else:
                    rng = np.random.default_rng(seed)
                    kept = rng.multivariate_hypergeometric(counts, depth)
                    hic = np.zeros(4, dtype=np.int64)
                    for cell_number, p in enumerate(pixels):
                        sample = kept[offsets[cell_number]:offsets[cell_number + 1]]
                        edges = sample >= 1
                        stats = w.sparse_counts(p["i"][edges], p["j"][edges], p["n"])
                        hic += np.array([stats[key] for key in COUNTS], dtype=np.int64)
                rows.append(replicate_row("lee_contacts", region, depth, rep, seed, fish, hic,
                                          n_cells=n_cells, contacts_requested=depth, contacts_actual=depth))
        baseline = recover(fish, hic_full)
        target = expected[(expected.region.eq(region)) & expected.protocol.eq("Lee 2023 ESC") &
                          expected.min_count.eq(1)].iloc[0]
        assert baseline["status"] == "unique_valid"
        assert np.isclose(baseline["rc_nm"], target.rc_nm, rtol=1e-12, atol=1e-10)
        assert np.isclose(baseline["q"], target.q, rtol=1e-12, atol=1e-12)
        baselines.append({"row_id": "lee_contacts", "region": region,
                          "reference_description": f"all {full:,} regional valid-pair contacts in 94 ESC cells", **baseline})
        print(f"Lee contacts {region} complete", flush=True)
    return pd.DataFrame(rows), baselines


def summarize(replicates: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    rows = []
    baseline_map = {(r.row_id, r.region): r for r in baselines.itertuples(index=False)}
    for (row_id, region, x), group in replicates.groupby(["row_id", "region", "x"], sort=False):
        valid = group[group.status.eq("unique_valid")]
        baseline = baseline_map[(row_id, region)]
        row = {"row_id": row_id, "row_label": ROW_LABEL[row_id], "region": region, "x": x,
               "n_replicates": len(group), "n_unique_valid": len(valid),
               "n_no_valid": int(group.status.eq("no_valid_intersection").sum()),
               "n_nonunique": int(group.status.eq("nonunique_valid").sum()),
               "unique_valid_fraction": len(valid) / len(group),
               "rc0_nm": baseline.rc_nm, "q0": baseline.q,
               "reference_description": baseline.reference_description}
        for name, output in [("rc_nm", "rc"), ("q", "q")]:
            values = valid[name].to_numpy(dtype=float)
            mean = values.mean() if len(values) else np.nan
            sd = values.std(ddof=1) if len(values) > 1 else (0.0 if len(values) == 1 else np.nan)
            reference = baseline.rc_nm if name == "rc_nm" else baseline.q
            row[f"{output}_mean"] = mean
            row[f"{output}_sd"] = sd
            row[f"{output}_ratio"] = mean / reference
            row[f"{output}_ratio_sd"] = sd / reference
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["row_id"] = pd.Categorical(summary.row_id, ROW_ORDER, ordered=True)
    return summary.sort_values(["row_id", "region", "x"]).reset_index(drop=True)


def assert_full_g1_references(summary: pd.DataFrame) -> None:
    """Require one exact unit-ratio endpoint per region at all 404 G1 cells."""
    for region in ["chr3", "chr6"]:
        point = summary[summary.row_id.eq("nagano_cells") & summary.region.eq(region) &
                        summary.x.eq(NAGANO_G1_N)]
        assert len(point) == 1
        row = point.iloc[0]
        assert row.n_replicates == row.n_unique_valid == 1
        assert row.rc_ratio == row.q_ratio == 1
        assert row.rc_ratio_sd == row.q_ratio_sd == 0
        assert row.reference_description == "all 404 QC-passing Nagano G1 cells"


def setup_plotting():
    """Compatibility wrapper for the shared supplementary-figure style."""
    from plot_style import setup_plotting as apply_style
    return apply_style()


def plot_main(summary: pd.DataFrame, stem: str) -> None:
    plt = setup_plotting()
    from matplotlib.lines import Line2D
    from plot_style import PALETTE, add_organism_icon, panel_title
    colors = {"fish_noise": PALETTE["pairs_triples"], "fish_cells": PALETTE["p_of_s"],
              "nagano_cells": "#636363", "lee_contacts": PALETTE["correlation"],
              "fish_sparsity": PALETTE["dip"]}
    linestyles = {"chr3": "-", "chr6": "--", "chr21:34.6-37.1Mb": "-"}
    short_titles = {"fish_noise": "Localization noise", "fish_cells": "FISH cell number",
                    "nagano_cells": f"Nagano G1 cells ({NAGANO_G1_N} total)",
                    "lee_contacts": "Hi-C contact depth", "fish_sparsity": "FISH sparsity"}
    xlabels = {"fish_noise": "Mean 3-D localization error (nm)",
               "fish_cells": "Number of FISH cells",
               "nagano_cells": "Number of G1 scHi-C cells",
               "lee_contacts": "Valid pairs retained",
               "fish_sparsity": "Missing FISH loci (%)"}
    fig, axes = plt.subplots(5, 2, figsize=(7.4, 12.0))
    for row_number, row_id in enumerate(ROW_ORDER):
        for column, parameter in enumerate(["rc", "q"]):
            ax = axes[row_number, column]
            ax.axhline(1.0, color="0.72", ls="--", lw=0.75, zorder=0)
            group = summary[summary.row_id.eq(row_id)]
            for region, current in group.groupby("region", sort=False):
                current = current.sort_values("x")
                valid = np.isfinite(current[f"{parameter}_ratio"])
                current = current[valid]
                x = current.x.to_numpy(dtype=float)
                y = current[f"{parameter}_ratio"].to_numpy(dtype=float)
                error = current[f"{parameter}_ratio_sd"].fillna(0).to_numpy(dtype=float)
                ax.errorbar(x, y, yerr=error, color=colors[row_id], marker="o",
                            ls=linestyles[region], ms=4.0, mfc="white", mec=colors[row_id], mew=1.0,
                            elinewidth=0.85, capsize=2.0, capthick=0.75,
                            label=region, zorder=3)
            ax.set_xlabel(xlabels[row_id])
            ax.set_ylabel(r"$r_c/r_{c,0}$" if column == 0 else r"$p_c/p_{c,0}$")
            metric = r"$r_c$" if column == 0 else r"$p_c$"
            panel_title(ax, chr(97 + 2 * row_number + column),
                        f"{short_titles[row_id]}: {metric}")
            if row_id == "nagano_cells":
                ax.set_xscale("log", base=2)
                labels = ["400 / 404" if n == 400 else "" if n == NAGANO_G1_N else str(n)
                          for n in NAGANO_SWEEP_LEVELS]
                ax.set_xticks(NAGANO_SWEEP_LEVELS, labels=labels)
                ax.xaxis.set_minor_locator(plt.NullLocator())
                ax.set_xlim(17, 470)
            elif row_id == "fish_cells":
                ax.set_xscale("log", base=2)
                ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000],
                              labels=["20", "50", "100", "200", "500", "1k", "2k"])
                ax.xaxis.set_minor_locator(plt.NullLocator())
                ax.set_xlim(17, 2250)
            elif row_id == "fish_noise":
                ax.set_xticks([0, 50, 100, 150, 200, 250])
                ax.set_xlim(-10, 260)
            elif row_id == "lee_contacts":
                ax.set_xticks([1000, 5000, 10000, 15000])
                ax.set_xticklabels(["1,000", "5,000", "10,000", "15,000"])
                ax.set_xlim(0, 19500)
            elif row_id == "fish_sparsity":
                ax.set_xticks(SPARSITY_LEVELS)
                ax.set_xlim(-4, 84)
    # Common scales make differences among rows directly comparable.
    for column, parameter in enumerate(["rc", "q"]):
        low = np.minimum((summary[f"{parameter}_ratio"] - summary[f"{parameter}_ratio_sd"]).min(), 0.94)
        high = np.maximum((summary[f"{parameter}_ratio"] + summary[f"{parameter}_ratio_sd"]).max(), 1.06)
        padding = 0.07 * (high - low)
        for ax in axes[:, column]:
            ax.set_ylim(low - padding, high + padding)
    # Only the Nagano and Lee rows are mouse experiments; the other rows are human HCT116.
    for row_number in [ROW_ORDER.index("nagano_cells"), ROW_ORDER.index("lee_contacts")]:
        add_organism_icon(axes[row_number, 0], "mouse", zoom=0.13)
        add_organism_icon(axes[row_number, 1], "mouse", xy=(0.96, 0.72), zoom=0.13)
    region_handles = [
        Line2D([], [], color="0.25", marker="o", mfc="white", mec="0.25",
               mew=1.0, lw=0.9, ls=ls, label=label)
        for label, ls in [("chr3", "-"), ("chr6", "--")]
    ]
    fig.legend(handles=region_handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.995), handlelength=1.8, columnspacing=1.6)
    # Leave room for two-line titles and preceding x labels in every row.
    fig.subplots_adjust(left=0.095, right=0.985, top=0.935, bottom=0.06, hspace=1.2, wspace=0.30)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(OUTPUT_DIR / f"{stem}.{suffix}", dpi=600 if suffix == "png" else None)
    fig.savefig(OUTPUT_DIR / f"{stem}_preview.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-replicates", type=int, default=100)
    parser.add_argument("--stem", default="figS_sensitivity")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    started = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        summary = pd.read_csv(HERE / f"{args.stem}_summary.csv")
        plot_main(summary, args.stem)
        return
    nrep = args.n_replicates
    assert nrep >= 2
    data, detected, tensor, noise_idx, complete_idx, fish_design = prepare_fish_design()
    hic = fish_design.pop("hic")
    analysis_idx = fish_design.pop("_analysis_idx")
    all_replicates, baselines = [], []
    for row_id, function, arguments in [
        ("fish_noise", run_fish_noise, (data, noise_idx, hic, nrep)),
        ("fish_sparsity", run_fish_sparsity, (data, complete_idx, hic, nrep)),
    ]:
        result = function(*arguments)
        result.to_csv(CACHE / f"{args.stem}_{row_id}_replicates.csv.gz", index=False)
        all_replicates.append(result)
    result, baseline = run_fish_cells(detected, tensor, hic, analysis_idx, nrep)
    result.to_csv(CACHE / f"{args.stem}_fish_cells_replicates.csv.gz", index=False)
    all_replicates.append(result)
    baselines.append(baseline)
    result, baseline = run_nagano_cells(nrep)
    result.to_csv(CACHE / f"{args.stem}_nagano_cells_replicates.csv.gz", index=False)
    all_replicates.append(result)
    baselines.extend(baseline)
    result, baseline = run_lee_contacts(nrep)
    result.to_csv(CACHE / f"{args.stem}_lee_contacts_replicates.csv.gz", index=False)
    all_replicates.append(result)
    baselines.extend(baseline)
    replicates = pd.concat(all_replicates, ignore_index=True, sort=False)
    replicates.to_csv(HERE / f"{args.stem}_replicates.csv.gz", index=False)
    replicates.to_csv(SOURCE_DIR / f"{args.stem}_replicates.csv.gz", index=False)
    # Deterministic unperturbed points are also their own row references.
    for row_id, x in [("fish_noise", 0), ("fish_sparsity", 0)]:
        point = replicates[(replicates.row_id.eq(row_id)) & replicates.x.eq(x)].iloc[0]
        baselines.append({"row_id": row_id, "region": point.region,
                          "reference_description": "0 nm localization noise" if row_id == "fish_noise" else "0% artificial missing loci",
                          "status": point.status, "rc_nm": point.rc_nm, "q": point.q,
                          "n_intersections": point.n_intersections,
                          "n_valid_intersections": point.n_valid_intersections})
    baseline_frame = pd.DataFrame(baselines)
    baseline_frame.to_csv(HERE / f"{args.stem}_baselines.csv", index=False)
    baseline_frame.to_csv(SOURCE_DIR / f"{args.stem}_baselines.csv", index=False)
    summary = summarize(replicates, baseline_frame)
    summary.to_csv(HERE / f"{args.stem}_summary.csv", index=False, float_format="%.15g")
    summary.to_csv(SOURCE_DIR / f"{args.stem}_summary.csv", index=False, float_format="%.15g")
    assert np.isfinite(summary[["rc_ratio", "q_ratio", "rc_ratio_sd", "q_ratio_sd"]]).all().all()
    assert summary.groupby("row_id").ngroups == 5
    assert_full_g1_references(summary)
    plot_main(summary, args.stem)
    metadata = {
        "status": "complete", "figure_role": "supplementary", "figure_stem": args.stem,
        "seed": SEED, "n_replicates_per_stochastic_setting": nrep,
        "radii_nm": RADII.tolist(), "min_count": 1, "min_sep": 1,
        "fish_design": fish_design,
        "noise_convention": "independent XYZ Gaussian; per-axis sigma = target mean 3-D displacement / 1.6",
        "fish_cell_sampling": "whole cells without replacement from the 11,571-cell held-out cohort excluding all synthetic-reference cells; detected-count stratified; native NaN masks unchanged; mean sparsity matched to that cohort within 0.0005",
        "nagano_cell_cycle": "G1", "nagano_n_cells": NAGANO_G1_N,
        "nagano_cell_levels": NAGANO_SWEEP_LEVELS,
        "nagano_stochastic_cell_levels": NAGANO_CELL_LEVELS,
        "nagano_g1_source": "GSE94489_2i_diploids_features_table.txt.gz; group=G1 and passed_qc=1; packaged verified cell-ID cache",
        "nagano_analysis": "matched-recovery per-cell graph counts with the pooled Hafner WT 30 kb FISH reference",
        "nagano_input_files": [
            "src/figures/cache/nagano_g1_cells.csv",
            "src/figures/cache/hic_all_regions_per_cell.csv.gz",
            "src/figures/cache/hafner_wt_trace_metrics.csv.gz",
        ],
        "nagano_sampling": "independent whole-G1-cell subsets without replacement from exactly 404 QC-passing cells; stochastic levels 20/50/100/200/400; full 404-cell cohort deterministic",
        "lee_sampling": "global multivariate-hypergeometric sampling of cell-labelled matched-region off-diagonal valid-pair counts (MIN_SEP=1) before MC1 thresholding; all 94 ESC cells retained",
        "artificial_sparsity": "fixed cohort of 60 initially complete cells sampled from 595; nested uniform masks without replacement; exact rounded locus count per cell",
        "uncertainty": "sample SD among replicates with a unique valid q2/q3 intersection, conditional on fixed reference graphs; FISH noise/sparsity SDs are additionally conditional on fixed 60-cell cohorts; deterministic references have SD=0",
        "normalization": "row- and region-specific unperturbed reference listed in the baselines CSV",
        "lee_depth_note": "Processed files contain valid-pair contact counts, not raw sequencing reads.",
        "q_interpretation": "operational contact recovery, not biochemical ligation probability",
        "runtime_seconds": time.time() - started,
        "minimum_unique_valid_fraction": float(summary.unique_valid_fraction.min()),
        "summary_rows": len(summary), "replicate_rows": len(replicates),
    }
    text = json.dumps(metadata, indent=2) + "\n"
    (HERE / f"{args.stem}_manifest.json").write_text(text, encoding="utf-8")
    (SOURCE_DIR / f"{args.stem}_manifest.json").write_text(text, encoding="utf-8")
    print(json.dumps({"status": metadata["status"], "runtime_seconds": metadata["runtime_seconds"],
                      "minimum_unique_valid_fraction": metadata["minimum_unique_valid_fraction"],
                      "summary_rows": len(summary)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
