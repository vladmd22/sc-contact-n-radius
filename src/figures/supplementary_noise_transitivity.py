"""Supplementary localization-noise transitivity curves for four FISH cohorts.

Panels are (a) merged Mateo 2019 ORCA WT replicates, (b) merged Takei 2021
mESC DNA seqFISH+ replicates/ROIs/haplotypes, and (c--d) the two untreated
Bintu 2018 HCT116 regions. Pooled transitivity C(r) is shown without noise
and after independent XYZ Gaussian localization error. The gray baseline
interval is a 95% whole-cell bootstrap interval (stratified by biological
replicate for merged cohorts). Colored curves are Monte Carlo means with
16th--84th percentile intervals across noise realizations, conditional on
the saved cell cohorts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from numba import get_num_threads, set_num_threads

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "analysis"))
sys.path.insert(0, str(ROOT / "src" / "figures"))

from colleague_data import (  # noqa: E402
    DROSOPHILA_RADII,
    MOUSE_RADII,
    load_orca_coordinates,
    spatial_counts,
)
import supplementary_sensitivity_analysis as sensitivity_analysis  # noqa: E402
import transitivity_workflow as workflow  # noqa: E402

NOISE_LEVELS = [0, 25, 50, 100, 200, 250]
STEM = "figS_noise_transitivity"
SCHEMA_VERSION = "supplementary-noise-transitivity-v2"
FIGURE_DIR = ROOT / "results" / "figures"
SOURCE_DIR = ROOT / "results" / "source_data"
PROCESSED_SOURCE_DIR = ROOT / "data" / "processed" / "supplementary_figures" / "source_data"
REPLICATES_PATH = PROCESSED_SOURCE_DIR / f"{STEM}_replicates.csv.gz"
SUMMARY_PATH = PROCESSED_SOURCE_DIR / f"{STEM}_summary.csv"
MANIFEST_PATH = PROCESSED_SOURCE_DIR / f"{STEM}_manifest.json"
SENSITIVITY_MANIFEST = ROOT / "src" / "figures" / "figS_sensitivity_manifest.json"
DROSOPHILA_BASELINE = ROOT / "data" / "processed" / "drosophila_graph_metrics.csv.gz"
TAKEI_BASELINE = ROOT / "data" / "processed" / "takei_fish_per_trace.csv.gz"
SENSITIVITY_REPLICATES = SOURCE_DIR / "figS_sensitivity_replicates.csv.gz"

BINTU28_PATH = (
    ROOT / "data" / "processed" / "fish" / "human_bintu"
    / "human_bintu_2018_hct116_chr21_28_30mb_untreated.pkl"
)
BINTU34_PATH = sensitivity_analysis.FISH_PKL
DROSOPHILA_PATHS = [
    ROOT / "data" / "raw" / "fish" / f"ORCA_WT_10kb_rpt{replicate}.txt"
    for replicate in (1, 2)
]
TAKEI_DIR = ROOT / "data" / "processed" / "fish" / "mouse" / "Takei_2021_25kb"
TAKEI_PATHS = [
    TAKEI_DIR / f"mouse_takei_2021_25kb_rep{replicate}_roi{roi:02d}.pkl"
    for replicate in (1, 2)
    for roi in range(1, 21)
]

PANELS = [
    {
        "panel": "a",
        "kind": "drosophila",
        "seed_role": "drosophila",
        "dataset": "Mateo2019_Drosophila_ORCA_native_700kb_10kb_WT_rpt1_rpt2",
        "title": "(a) Mateo et al. (2019): Drosophila ORCA\nWT native 700 kb, 10 kb, replicates 1+2",
        "short_label": "Drosophila ORCA WT replicates 1+2",
    },
    {
        "panel": "b",
        "kind": "takei",
        "seed_role": "takei",
        "dataset": "Takei2021_mESC_DNA_seqFISHplus_25kb_20ROIs_both_haplotypes",
        "title": "(b) Takei et al. (2021): mESC DNA seqFISH+\n25 kb, replicates 1+2, 20 ROIs, both haplotypes",
        "short_label": "mESC DNA seqFISH+ 20 ROIs",
    },
    {
        "panel": "c",
        "kind": "bintu28",
        # Preserve the original panel-a random stream after moving to panel c.
        "seed_role": "a",
        "dataset": "Bintu2018_HCT116_chr21_28_30Mb_untreated",
        "title": "(c) Bintu et al. (2018): HCT116\nchr21:28–30 Mb, untreated, 30 kb",
        "short_label": "HCT116 28–30 Mb",
    },
    {
        "panel": "d",
        "kind": "bintu34",
        # Preserve the original panel-b bootstrap role; noise uses figS_sensitivity.
        "seed_role": "b",
        "sensitivity_regression": True,
        "dataset": "Bintu2018_HCT116_chr21_34_37Mb_untreated",
        "title": "(d) Bintu et al. (2018): HCT116\nchr21:34.6–37.1 Mb, untreated, 30 kb",
        "short_label": "HCT116 34.6–37.1 Mb",
    },
]
PANEL_BY_KIND = {config["kind"]: config for config in PANELS}
EXPECTED_SUMMARY_ROWS = 6 * (13 + 11 + 11 + 11)


def stable_seed(label: str) -> int:
    return workflow.stable_seed("supplementary_noise|" + label)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def input_record(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required input: {path}")
    return {
        "path": relative_path(path),
        "sha256": sha256(path),
        "size_bytes": path.stat().st_size,
    }


def load_payload(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing coordinate payload: {path}")
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    coords = np.asarray(payload["coordinates_nm"], dtype=float)
    if coords.ndim != 3 or coords.shape[2] != 3:
        raise ValueError(f"Invalid coordinate array in {path}: {coords.shape}")
    if len(payload["trace_ids"]) != len(coords) or len(payload["cell_ids"]) != len(coords):
        raise ValueError(f"Trace metadata does not match coordinates in {path}")
    return payload


def largest_remainder_allocation(sizes: np.ndarray, total: int) -> np.ndarray:
    """Deterministic proportional allocation with stable largest remainders."""
    sizes = np.asarray(sizes, dtype=np.int64)
    total = min(int(total), int(sizes.sum()))
    raw = sizes * total / sizes.sum()
    allocation = np.floor(raw).astype(np.int64)
    remainder = total - int(allocation.sum())
    if remainder:
        order = np.argsort(-(raw - allocation), kind="stable")
        allocation[order[:remainder]] += 1
    return allocation


def sensitivity_cohort_indices(payload: dict) -> np.ndarray:
    ids = np.asarray(payload["trace_ids"], dtype=str)
    manifest = json.loads(SENSITIVITY_MANIFEST.read_text(encoding="utf-8"))
    desired = np.asarray(manifest["fish_design"]["noise_cell_ids"], dtype=str)
    indices = np.flatnonzero(np.isin(ids, desired))
    if len(indices) != 60 or set(ids[indices]) != set(desired):
        raise AssertionError("The HCT116 34.6–37.1 Mb noise cohort does not match figS_sensitivity")
    return indices


def prepare_bintu(config: dict, cohort_size: int) -> dict:
    path = BINTU28_PATH if config["kind"] == "bintu28" else BINTU34_PATH
    payload = load_payload(path)
    ids_all = np.asarray(payload["trace_ids"], dtype=str)
    if config.get("sensitivity_regression"):
        indices = sensitivity_cohort_indices(payload)
        selection = "Exact figS_sensitivity 60-cell noise cohort; no new cohort sampling"
    else:
        if cohort_size <= 0:
            raise ValueError("cohort_size must be positive")
        n = min(cohort_size, len(ids_all))
        rng = np.random.default_rng(stable_seed(f"cohort|{config['seed_role']}"))
        indices = np.sort(rng.choice(len(ids_all), size=n, replace=False))
        selection = (
            f"Fixed {n}-cell simple random sample without replacement; "
            f"seed role {config['seed_role']!r} retained from original panel a"
        )
    ids = ids_all[indices]
    coords = np.asarray(payload["coordinates_nm"], dtype=float)[indices]
    inputs = [path]
    if config.get("sensitivity_regression"):
        inputs.extend([SENSITIVITY_MANIFEST, SENSITIVITY_REPLICATES])
    n_cells = len(ids)
    return {
        "coords": coords,
        "radii": MOUSE_RADII.copy(),
        "trace_ids": ids,
        "cell_ids": ids.copy(),
        "cell_strata": np.zeros(n_cells, dtype=np.int64),
        "group_order": np.arange(n_cells),
        "group_offsets": np.arange(n_cells),
        "input_paths": inputs,
        "selection": selection,
        "baseline_validation": {"status": "not applicable"},
    }


def prepare_drosophila(cohort_size: int) -> dict:
    if cohort_size <= 0:
        raise ValueError("cohort_size must be positive")
    payloads = [load_orca_coordinates(path, 70) for path in DROSOPHILA_PATHS]
    allocation = largest_remainder_allocation(
        np.asarray([len(payload["trace_ids"]) for payload in payloads]), cohort_size
    )
    rng = np.random.default_rng(stable_seed("cohort|drosophila"))
    coords_parts, id_parts, strata_parts, trace_tables = [], [], [], []
    for replicate, (payload, n_select) in enumerate(zip(payloads, allocation), start=1):
        n_available = len(payload["trace_ids"])
        selected = np.sort(rng.choice(n_available, size=int(n_select), replace=False))
        source_ids = np.asarray(payload["trace_ids"], dtype=str)[selected]
        coords_parts.append(np.asarray(payload["coordinates_nm"], dtype=float)[selected])
        id_parts.append(np.asarray([f"rpt{replicate}:{value}" for value in source_ids]))
        strata_parts.append(np.full(len(selected), replicate, dtype=np.int64))
        trace_tables.append(
            pd.DataFrame(
                {
                    "replicate": f"10kb_rpt{replicate}",
                    "cell": source_ids,
                    "trace_id": id_parts[-1],
                }
            )
        )
    ids = np.concatenate(id_parts)
    n_cells = len(ids)
    return {
        "coords": np.concatenate(coords_parts),
        "radii": DROSOPHILA_RADII.copy(),
        "trace_ids": ids,
        "cell_ids": ids.copy(),
        "cell_strata": np.concatenate(strata_parts),
        "group_order": np.arange(n_cells),
        "group_offsets": np.arange(n_cells),
        "trace_table": pd.concat(trace_tables, ignore_index=True),
        "input_paths": [*DROSOPHILA_PATHS, DROSOPHILA_BASELINE],
        "selection": (
            f"Fixed {n_cells}-cell sample without replacement, proportionally allocated "
            "across ORCA replicates by stable largest remainder; independent sorted "
            "samples from one deterministic replicate-stratified random stream"
        ),
        "allocation": {f"rpt{rep}": int(n) for rep, n in enumerate(allocation, start=1)},
    }


def prepare_takei() -> dict:
    coords_parts, trace_tables = [], []
    for path, (replicate, roi) in zip(
        TAKEI_PATHS, [(rep, roi) for rep in (1, 2) for roi in range(1, 21)]
    ):
        payload = load_payload(path)
        coords = np.asarray(payload["coordinates_nm"], dtype=float)
        if coords.shape[1] != 60:
            raise AssertionError(f"Takei payload is not on the 60-locus grid: {path}")
        metadata = payload["metadata"]
        if int(metadata["replicate"]) != replicate or int(metadata["roi"]) != roi:
            raise AssertionError(f"Takei payload metadata mismatch: {path}")
        source_ids = np.asarray(payload["trace_ids"], dtype=str)
        cell_ids = np.asarray(payload["cell_ids"], dtype=str)
        haplotypes = np.asarray(
            [int(value.rsplit(".hap", 1)[1]) for value in source_ids], dtype=np.int64
        )
        if not np.isin(haplotypes, [0, 1]).all():
            raise AssertionError("Unexpected Takei haplotype label")
        unique_ids = np.asarray(
            [f"rep{replicate}:roi{roi:02d}:{value}" for value in source_ids]
        )
        coords_parts.append(coords)
        trace_tables.append(
            pd.DataFrame(
                {
                    "replicate": replicate,
                    "roi": roi,
                    "trace_id": unique_ids,
                    "source_trace_id": source_ids,
                    "cell_id": cell_ids,
                    "whole_cell_id": f"rep{replicate}:" + cell_ids,
                    "haplotype": haplotypes,
                }
            )
        )
    traces = pd.concat(trace_tables, ignore_index=True)
    if len(traces) != 16757 or traces.trace_id.duplicated().any():
        raise AssertionError("Expected 16,757 unique Takei ROI/haplotype traces")
    # Pool only additive per-ROI graph counts. Coordinates from different ROIs
    # are never joined and no inter-ROI distances are ever calculated.
    cell_index, cell_ids = pd.factorize(traces.whole_cell_id, sort=True)
    order = np.argsort(cell_index, kind="stable")
    sorted_index = cell_index[order]
    offsets = np.flatnonzero(np.r_[True, sorted_index[1:] != sorted_index[:-1]])
    cell_frame = traces.iloc[order[offsets]][["replicate", "cell_id", "whole_cell_id"]]
    cell_frame = cell_frame.reset_index(drop=True)
    if len(cell_frame) != 446:
        raise AssertionError("Expected 446 Takei whole cells")
    by_replicate = cell_frame.groupby("replicate").size().to_dict()
    if by_replicate != {1: 201, 2: 245}:
        raise AssertionError(f"Unexpected Takei replicate cell counts: {by_replicate}")
    return {
        "coords": np.concatenate(coords_parts),
        "radii": MOUSE_RADII.copy(),
        "trace_ids": traces.trace_id.to_numpy(str),
        "cell_ids": cell_frame.whole_cell_id.to_numpy(str),
        "cell_strata": cell_frame.replicate.to_numpy(np.int64),
        "cell_table": cell_frame,
        "trace_table": traces,
        "group_order": order,
        "group_offsets": offsets,
        "n_roi_traces": len(traces),
        "input_paths": [*TAKEI_PATHS, TAKEI_BASELINE],
        "selection": (
            "All 446 whole cells and all 16,757 observed ROI/haplotype traces from "
            "replicates 1+2, 20 ROIs and haplotypes 0+1; no cell subsampling"
        ),
        "pooling": (
            "Independent noise per ROI/haplotype trace; graph counts within each "
            "60-locus ROI; additive count pooling by (replicate, Cell_ID)"
        ),
    }


def prepare_dataset(config: dict, cohort_size: int) -> dict:
    if config["kind"] == "drosophila":
        return prepare_drosophila(cohort_size)
    if config["kind"] == "takei":
        return prepare_takei()
    return prepare_bintu(config, cohort_size)


def pool_trace_counts(
    data: dict, counts: np.ndarray, possible: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    order = data["group_order"]
    offsets = data["group_offsets"]
    pooled = np.add.reduceat(counts[order], offsets, axis=0)
    pooled_possible = np.add.reduceat(np.asarray(possible, dtype=np.int64)[order], offsets)
    return pooled, pooled_possible


def counts4(counts: np.ndarray, possible: np.ndarray) -> np.ndarray:
    """Convert accelerated counts to edges/pairs/closed/connected format."""
    summed = np.asarray(counts, dtype=np.int64).sum(axis=0)
    return np.column_stack(
        [
            summed[:, 0],
            np.repeat(int(np.asarray(possible).sum()), summed.shape[0]),
            summed[:, 2],
            summed[:, 1],
        ]
    ).astype(np.int64)


def noisy_coordinates(
    coords: np.ndarray,
    noise_nm: float,
    seed: int,
) -> tuple[np.ndarray, float, float]:
    """Match figS_sensitivity's sequential per-trace random-number consumption exactly."""
    rng = np.random.default_rng(seed)
    noisy = coords.copy()
    displacement_sum = 0.0
    squared_displacement = 0.0
    n_coordinates = 0
    for index, original in enumerate(coords):
        detected = np.isfinite(original).all(axis=1)
        error = rng.normal(scale=noise_nm / 1.6, size=(int(detected.sum()), 3))
        noisy[index, detected] += error
        norms = np.linalg.norm(error, axis=1)
        displacement_sum += norms.sum()
        squared_displacement += (norms**2).sum()
        n_coordinates += len(norms)
    return (
        noisy,
        displacement_sum / n_coordinates,
        np.sqrt(squared_displacement / n_coordinates),
    )


def bootstrap_baseline(
    counts: np.ndarray,
    strata: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Paired whole-cell bootstrap, resampling independently within each stratum."""
    rng = np.random.default_rng(seed)
    n_cells = len(counts)
    strata = np.asarray(strata)
    if len(strata) != n_cells:
        raise ValueError("Bootstrap stratum metadata does not match cell counts")
    stratum_indices = [np.flatnonzero(strata == value) for value in np.unique(strata)]
    closed = counts[:, :, 2].astype(float)
    connected = counts[:, :, 1].astype(float)
    values = np.full((n_bootstrap, counts.shape[1]), np.nan)
    batch_size = max(1, min(256, n_bootstrap))
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        size = stop - start
        weights = np.zeros((size, n_cells), dtype=np.int64)
        for indices in stratum_indices:
            weights[:, indices] = rng.multinomial(
                len(indices), np.full(len(indices), 1 / len(indices)), size=size
            )
        numerator = weights @ closed
        denominator = weights @ connected
        values[start:stop] = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan),
            where=denominator > 0,
        )
    return np.nanquantile(values, [0.025, 0.975], axis=0)


def noise_seed(config: dict, noise: int, replicate: int) -> int:
    if config.get("sensitivity_regression"):
        if noise == 0:
            return sensitivity_analysis.stable_seed("noise|0")
        return sensitivity_analysis.stable_seed(f"noise|{noise}|{replicate}")
    role = config["seed_role"]
    if noise == 0:
        return stable_seed(f"noise|{role}|0")
    return stable_seed(f"noise|{role}|{noise}|{replicate}")


def _long_trace_counts(
    keys: pd.DataFrame,
    radii: np.ndarray,
    counts: np.ndarray,
    possible: np.ndarray,
) -> pd.DataFrame:
    n_traces = len(keys)
    frame = keys.loc[keys.index.repeat(len(radii))].reset_index(drop=True)
    frame["radius_nm"] = np.tile(radii, n_traces)
    frame["edges_new"] = counts[:, :, 0].reshape(-1)
    frame["eligible_pairs_new"] = np.repeat(possible, len(radii))
    frame["closed_triples_new"] = counts[:, :, 2].reshape(-1)
    frame["open_triples_new"] = (counts[:, :, 1] - counts[:, :, 2]).reshape(-1)
    frame["connected_triples_new"] = counts[:, :, 1].reshape(-1)
    return frame


def _assert_exact_count_columns(merged: pd.DataFrame, columns: list[str], label: str) -> None:
    if not merged["_merge"].eq("both").all():
        raise AssertionError(f"{label}: baseline keys differ")
    for column in columns:
        saved = merged[column].to_numpy(dtype=np.int64)
        new = merged[f"{column}_new"].to_numpy(dtype=np.int64)
        if not np.array_equal(new, saved):
            bad = np.flatnonzero(new != saved)[0]
            raise AssertionError(
                f"{label}: {column} mismatch at row {bad}: {new[bad]} != {saved[bad]}"
            )


def validate_drosophila_baseline(data: dict, counts: np.ndarray, possible: np.ndarray) -> dict:
    columns = ["replicate", "cell", "radius_nm", "n_pairs", "n_possible_pairs",
               "n_closed_triples", "n_open_triples", "n_triples"]
    expected = pd.read_csv(DROSOPHILA_BASELINE, usecols=["dataset", "region", *columns])
    expected = expected[
        expected.dataset.eq("Drosophila ORCA native")
        & expected.region.eq("700 kb")
        & expected.replicate.isin(["10kb_rpt1", "10kb_rpt2"])
    ].drop(columns=["dataset", "region"])
    keys = data["trace_table"][["replicate", "cell"]]
    observed = _long_trace_counts(keys, data["radii"], counts, possible)
    selected_pairs = keys.drop_duplicates()
    expected = expected.merge(selected_pairs, on=["replicate", "cell"], how="inner")
    observed = observed.rename(
        columns={
            "edges_new": "n_pairs_new",
            "eligible_pairs_new": "n_possible_pairs_new",
            "closed_triples_new": "n_closed_triples_new",
            "open_triples_new": "n_open_triples_new",
            "connected_triples_new": "n_triples_new",
        }
    )
    merged = expected.merge(
        observed,
        on=["replicate", "cell", "radius_nm"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    count_columns = ["n_pairs", "n_possible_pairs", "n_closed_triples", "n_open_triples", "n_triples"]
    if len(merged) != len(data["trace_ids"]) * len(data["radii"]):
        raise AssertionError("Drosophila baseline has an unexpected number of selected rows")
    _assert_exact_count_columns(merged, count_columns, "Drosophila per-cell baseline")
    print(
        f"Validated Drosophila baseline exactly for {len(data['trace_ids'])} cells "
        f"and {len(merged)} cell/radius rows",
        flush=True,
    )
    return {
        "reference": relative_path(DROSOPHILA_BASELINE),
        "level": "per selected cell and radius",
        "n_rows": len(merged),
        "exact": True,
    }


def validate_takei_baseline(data: dict, counts: np.ndarray, possible: np.ndarray) -> dict:
    columns = ["replicate", "roi", "trace_id", "cell_id", "radius_nm", "edges",
               "eligible_pairs", "closed_triples", "open_triples"]
    expected = pd.read_csv(TAKEI_BASELINE, usecols=columns)
    keys = data["trace_table"][["replicate", "roi", "source_trace_id", "cell_id"]].rename(
        columns={"source_trace_id": "trace_id"}
    )
    observed = _long_trace_counts(keys, data["radii"], counts, possible)
    count_columns = ["edges", "eligible_pairs", "closed_triples", "open_triples", "connected_triples"]
    expected["connected_triples"] = expected.closed_triples + expected.open_triples
    merged = expected.merge(
        observed,
        on=["replicate", "roi", "trace_id", "cell_id", "radius_nm"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if len(merged) != 16757 * 11:
        raise AssertionError("Takei baseline has an unexpected number of trace/radius rows")
    _assert_exact_count_columns(merged, count_columns, "Takei per-trace baseline")

    pooled, pooled_possible = pool_trace_counts(data, counts, possible)
    cell_keys = data["cell_table"][["replicate", "cell_id"]]
    observed_cells = _long_trace_counts(cell_keys, data["radii"], pooled, pooled_possible)
    expected_cells = expected.groupby(
        ["replicate", "cell_id", "radius_nm"], as_index=False, sort=True
    )[["edges", "eligible_pairs", "closed_triples", "open_triples", "connected_triples"]].sum()
    merged_cells = expected_cells.merge(
        observed_cells,
        on=["replicate", "cell_id", "radius_nm"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if len(merged_cells) != 446 * 11:
        raise AssertionError("Takei baseline has an unexpected number of whole-cell rows")
    _assert_exact_count_columns(merged_cells, count_columns, "Takei whole-cell baseline")
    print(
        "Validated Takei baseline exactly for 16,757 traces and 446 whole cells "
        f"({len(merged)} + {len(merged_cells)} radius rows)",
        flush=True,
    )
    return {
        "reference": relative_path(TAKEI_BASELINE),
        "level": "per ROI/haplotype trace and per pooled whole cell, every radius",
        "n_trace_radius_rows": len(merged),
        "n_cell_radius_rows": len(merged_cells),
        "exact": True,
    }


def run_panel(
    config: dict,
    n_replicates: int,
    n_bootstrap: int,
    cohort_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    started = time.time()
    data = prepare_dataset(config, cohort_size)
    radii = data["radii"]
    baseline_trace_counts, trace_possible = spatial_counts(data["coords"], radii)
    if config["kind"] == "drosophila":
        baseline_validation = validate_drosophila_baseline(data, baseline_trace_counts, trace_possible)
    elif config["kind"] == "takei":
        baseline_validation = validate_takei_baseline(data, baseline_trace_counts, trace_possible)
    else:
        baseline_validation = {"status": "not applicable"}
    baseline_per_cell, possible = pool_trace_counts(data, baseline_trace_counts, trace_possible)
    baseline_low, baseline_high = bootstrap_baseline(
        baseline_per_cell,
        data["cell_strata"],
        n_bootstrap,
        stable_seed(f"bootstrap|{config['seed_role']}"),
    )
    n_cells = len(possible)
    n_roi_traces = data.get("n_roi_traces")
    rows = []
    regression_rows = []
    sensitivity_manifest = None
    if config.get("sensitivity_regression"):
        sensitivity_manifest = json.loads(SENSITIVITY_MANIFEST.read_text(encoding="utf-8"))
        hic = np.asarray(sensitivity_manifest["fish_design"]["hic_counts"], dtype=np.int64)
    for noise in NOISE_LEVELS:
        repetitions = 1 if noise == 0 else n_replicates
        for replicate in range(repetitions):
            seed = noise_seed(config, noise, replicate)
            if noise == 0:
                counts = baseline_per_cell
                realized = realized_rms = 0.0
            else:
                noisy, realized, realized_rms = noisy_coordinates(data["coords"], noise, seed)
                noisy_trace_counts, noisy_trace_possible = spatial_counts(noisy, radii)
                if not np.array_equal(trace_possible, noisy_trace_possible):
                    raise AssertionError("Localization noise changed the detected-locus mask")
                counts, noisy_possible = pool_trace_counts(data, noisy_trace_counts, noisy_trace_possible)
                if not np.array_equal(possible, noisy_possible):
                    raise AssertionError("Pooling changed the eligible-pair counts")
            fish = counts4(counts, possible)
            if np.any(fish[:, 2] > fish[:, 3]):
                raise AssertionError("Closed triples exceed connected triples")
            transitivity = np.divide(
                fish[:, 2],
                fish[:, 3],
                out=np.full(len(radii), np.nan),
                where=fish[:, 3] > 0,
            )
            for k, radius in enumerate(radii):
                rows.append(
                    {
                        "panel": config["panel"],
                        "dataset": config["dataset"],
                        "n_cells": n_cells,
                        "n_roi_traces": n_roi_traces,
                        "noise_nm": noise,
                        "replicate": replicate,
                        "seed": seed,
                        "radius_nm": radius,
                        "edges": fish[k, 0],
                        "eligible_pairs": fish[k, 1],
                        "closed_triples": fish[k, 2],
                        "connected_triples": fish[k, 3],
                        "open_triples": fish[k, 3] - fish[k, 2],
                        "C": transitivity[k],
                        "realized_noise_nm": realized,
                        "realized_rms_displacement_nm": realized_rms,
                    }
                )
            if config.get("sensitivity_regression"):
                regression_rows.append(
                    {
                        "x": float(noise),
                        "replicate": replicate,
                        "seed": seed,
                        **sensitivity_analysis.recover(fish, hic),
                        "realized_noise_nm": realized,
                        "realized_rms_displacement_nm": realized_rms if noise else np.nan,
                    }
                )
        print(f"Panel {config['panel']} ({config['kind']}): noise {noise} nm complete", flush=True)
    replicates = pd.DataFrame(rows)
    baseline = replicates[replicates.noise_nm.eq(0)].copy()
    summary_rows = []
    for noise in NOISE_LEVELS:
        current = replicates[replicates.noise_nm.eq(noise)]
        for radius, group in current.groupby("radius_nm", sort=True):
            c = group.C.to_numpy(float)
            row = {
                "panel": config["panel"],
                "dataset": config["dataset"],
                "n_cells": n_cells,
                "n_roi_traces": n_roi_traces,
                "noise_nm": noise,
                "radius_nm": radius,
                "C": c[0] if noise == 0 else np.nanmean(c),
                "C_low": np.nan,
                "C_high": np.nan,
                "n_replicates": len(c),
            }
            if noise == 0:
                k = int(np.flatnonzero(radii == radius)[0])
                row["C_low"], row["C_high"] = baseline_low[k], baseline_high[k]
                row["interval"] = "95% replicate-stratified whole-cell bootstrap"
            else:
                row["C_low"], row["C_high"] = np.nanquantile(c, [0.16, 0.84])
                row["interval"] = "16th–84th percentile across noise realizations"
            summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    if not np.isfinite(baseline.C.to_numpy()).any():
        raise AssertionError(f"Baseline transitivity is undefined in panel {config['panel']}")
    replicate_counts = pd.Series(data["cell_strata"]).value_counts().sort_index().to_dict()
    manifest = {
        **{key: value for key, value in config.items() if key != "path"},
        "input_files": [input_record(path) for path in data["input_paths"]],
        "cohort_size": n_cells,
        "n_cells": n_cells,
        "n_pooling_traces": len(data["coords"]),
        "cohort_trace_ids": data["trace_ids"].tolist(),
        "cohort_cell_ids": data["cell_ids"].tolist(),
        "cohort_replicate_counts": {str(key): int(value) for key, value in replicate_counts.items()},
        "cohort_selection": data["selection"],
        "radii_nm": radii.tolist(),
        "noise_levels_nm": NOISE_LEVELS,
        "n_noise_replicates": n_replicates,
        "n_bootstrap": n_bootstrap,
        "noise_seed_role": config["seed_role"],
        "noise_model": "independent XYZ Gaussian at detected loci only; per-axis sigma = target mean 3D displacement / 1.6",
        "estimand": "pooled C(r) = sum closed triples / sum connected triples",
        "baseline_interval": "95% paired whole-cell bootstrap percentile interval, stratified by biological replicate where applicable",
        "noise_interval": "16th–84th percentile across noise realizations",
        "baseline_validation": baseline_validation,
    }
    if n_roi_traces is not None:
        manifest["n_roi_traces"] = int(n_roi_traces)
        manifest["takei_pooling"] = data["pooling"]
    if "allocation" in data:
        manifest["cohort_allocation"] = data["allocation"]
    manifest["runtime_seconds"] = time.time() - started
    return replicates, summary, manifest, pd.DataFrame(regression_rows)


def validate_bintu_regression(regression: pd.DataFrame, n_replicates: int) -> dict:
    """Require exact agreement with all saved figS_sensitivity Bintu noise results."""
    if n_replicates != 100:
        print("Skipping 100-replicate Bintu regression during quick run", flush=True)
        return {"status": "skipped", "reason": "quick run", "n_replicates": n_replicates}
    saved = pd.read_csv(SENSITIVITY_REPLICATES)
    saved = saved[saved.row_id.eq("fish_noise")].copy()
    merged = regression.merge(
        saved,
        on=["x", "replicate", "seed"],
        how="outer",
        suffixes=("_new", "_saved"),
        indicator=True,
        validate="one_to_one",
    )
    if len(merged) != 501 or not merged._merge.eq("both").all():
        raise AssertionError("Bintu noise regression rows differ from the saved 501 results")
    if not merged.status_new.equals(merged.status_saved):
        raise AssertionError("Bintu recovery statuses differ")
    for column in ["rc_nm", "q", "realized_noise_nm", "realized_rms_displacement_nm"]:
        if not np.allclose(
            merged[f"{column}_new"],
            merged[f"{column}_saved"],
            rtol=1e-11,
            atol=1e-9,
            equal_nan=True,
        ):
            raise AssertionError(f"Bintu noise regression failed for {column}")
    print("Validated all 501 Bintu noise replicates against figS_sensitivity", flush=True)
    return {
        "status": "exact",
        "reference": relative_path(SENSITIVITY_REPLICATES),
        "n_results": len(merged),
        "columns": ["status", "rc_nm", "q", "realized_noise_nm", "realized_rms_displacement_nm"],
    }


def validate_result_tables(
    replicates: pd.DataFrame, summary: pd.DataFrame, n_replicates: int
) -> None:
    expected_replicates = (13 + 11 + 11 + 11) * (1 + 5 * n_replicates)
    if len(summary) != EXPECTED_SUMMARY_ROWS:
        raise AssertionError(f"Expected {EXPECTED_SUMMARY_ROWS} summary rows, got {len(summary)}")
    if len(replicates) != expected_replicates:
        raise AssertionError(f"Expected {expected_replicates} replicate rows, got {len(replicates)}")
    if summary.duplicated(["panel", "noise_nm", "radius_nm"]).any():
        raise AssertionError("Duplicate summary keys")
    expected_reps = np.where(summary.noise_nm.eq(0), 1, n_replicates)
    if not np.array_equal(summary.n_replicates.to_numpy(), expected_reps):
        raise AssertionError("Summary replicate counts are inconsistent")
    for frame, label in [(replicates, "replicates"), (summary, "summary")]:
        c = frame.C.to_numpy(float)
        if not np.all((c[np.isfinite(c)] >= 0) & (c[np.isfinite(c)] <= 1)):
            raise AssertionError(f"Transitivity outside [0,1] in {label}")
    low = summary.C_low.to_numpy(float)
    high = summary.C_high.to_numpy(float)
    finite = np.isfinite(low) & np.isfinite(high)
    if np.any(low[finite] > high[finite]):
        raise AssertionError("Summary interval bounds are reversed")
    if np.any((low[finite] < 0) | (high[finite] > 1)):
        raise AssertionError("Summary interval outside [0,1]")
    if np.any(replicates.closed_triples > replicates.connected_triples):
        raise AssertionError("Closed triples exceed connected triples")
    if not np.array_equal(
        replicates.open_triples.to_numpy(),
        (replicates.connected_triples - replicates.closed_triples).to_numpy(),
    ):
        raise AssertionError("Open/connected/closed triple counts are inconsistent")


def atomic_csv(frame: pd.DataFrame, path: Path, **kwargs) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, **kwargs)
    os.replace(temporary, path)


def run_analysis(n_replicates: int = 100, n_bootstrap: int = 1000, cohort_size: int = 500) -> None:
    started = time.time()
    if n_replicates <= 0 or n_bootstrap <= 0:
        raise ValueError("Replicate and bootstrap counts must be positive")
    PROCESSED_SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    all_replicates, all_summaries, manifests, regressions = [], [], {}, []
    for config in PANELS:
        replicates, summary, manifest, regression = run_panel(
            config, n_replicates, n_bootstrap, cohort_size
        )
        all_replicates.append(replicates)
        all_summaries.append(summary)
        manifests[config["panel"]] = manifest
        if not regression.empty:
            regressions.append(regression)
    regression_validation = {"status": "not applicable"}
    if regressions:
        regression_validation = validate_bintu_regression(
            pd.concat(regressions, ignore_index=True), n_replicates
        )
    replicates = pd.concat(all_replicates, ignore_index=True)
    summary = pd.concat(all_summaries, ignore_index=True)
    validate_result_tables(replicates, summary, n_replicates)
    atomic_csv(replicates, REPLICATES_PATH, compression="gzip")
    atomic_csv(summary, SUMMARY_PATH)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "panels": manifests,
        "panel_order": [config["panel"] for config in PANELS],
        "expected_summary_rows": EXPECTED_SUMMARY_ROWS,
        "n_replicate_rows": len(replicates),
        "sensitivity_regression_validation": regression_validation,
        "runtime_seconds": time.time() - started,
        "reference_design": "Four-cohort localization-noise pooled transitivity analysis",
    }
    temporary = MANIFEST_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, MANIFEST_PATH)
    print(
        f"Analysis complete: {len(summary)} summary rows, {len(replicates)} replicate rows, "
        f"{manifest['runtime_seconds']:.1f} s",
        flush=True,
    )


def validate_cached_results() -> dict:
    """Reject missing, old-schema, or structurally inconsistent cached results."""
    if not MANIFEST_PATH.is_file() or not SUMMARY_PATH.is_file() or not REPLICATES_PATH.is_file():
        raise ValueError("Noise-figure cache is incomplete; rerun with --recompute")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Stale noise-figure manifest schema; rerun with --recompute")
    expected_panels = {config["panel"]: config["dataset"] for config in PANELS}
    panels = manifest.get("panels", {})
    if set(panels) != set(expected_panels):
        raise ValueError("Stale three-panel or incomplete noise-figure cache; rerun with --recompute")
    for panel, dataset in expected_panels.items():
        if panels[panel].get("dataset") != dataset:
            raise ValueError("Noise-figure panel mapping changed; rerun with --recompute")
    summary = pd.read_csv(SUMMARY_PATH)
    if len(summary) != EXPECTED_SUMMARY_ROWS or set(summary.panel.unique()) != set(expected_panels):
        raise ValueError("Noise-figure summary is stale or incomplete; rerun with --recompute")
    n_replicates = int(panels["a"]["n_noise_replicates"])
    # Read the replicate header and row count without relying on an old summary.
    replicates = pd.read_csv(REPLICATES_PATH)
    validate_result_tables(replicates, summary, n_replicates)
    return manifest


def plot_figure() -> None:
    validate_cached_results()
    summary = pd.read_csv(SUMMARY_PATH)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    colors = plt.cm.viridis(np.linspace(0.12, 0.82, len(NOISE_LEVELS) - 1))
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.2), sharex=True, sharey=True)
    for ax, config in zip(axes.flat, PANELS):
        current = summary[summary.panel.eq(config["panel"])]
        for noise, color in zip(NOISE_LEVELS[1:], colors):
            curve = current[current.noise_nm.eq(noise)].sort_values("radius_nm")
            x = curve.radius_nm.to_numpy(float)
            ax.fill_between(x, curve.C_low, curve.C_high, color=color, alpha=0.10, linewidth=0)
            ax.plot(
                x, curve.C, "o-", color=color, ms=3.5, lw=1.25,
                mfc="white", mec=color, mew=0.8,
            )
        baseline = current[current.noise_nm.eq(0)].sort_values("radius_nm")
        x = baseline.radius_nm.to_numpy(float)
        ax.fill_between(x, baseline.C_low, baseline.C_high, color="0.65", alpha=0.35, linewidth=0)
        ax.plot(
            x, baseline.C, "o-", color="black", ms=3.7, lw=1.5,
            mfc="white", mec="black", mew=0.9,
        )
        ax.set_title(config["title"], fontsize=10, pad=9)
        ax.set(xlim=(50, 1000), ylim=(0, 1.03), xticks=[100, 400, 700, 1000],
               yticks=np.arange(0, 1.01, 0.2))
        ax.tick_params(direction="out", which="both")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Pooled transitivity $C(r)$")
    for ax in axes[1, :]:
        ax.set_xlabel("Contact radius $r$, nm")
    handles = [Line2D([0], [0], color="black", lw=1.5, marker="o", ms=3.7,
                      mfc="white", mec="black", mew=0.9, label="no noise")]
    handles += [
        Line2D([0], [0], color=color, marker="o", ms=3.7, lw=1.25,
               mfc="white", mec=color, mew=0.8, label=f"{noise} nm")
        for noise, color in zip(NOISE_LEVELS[1:], colors)
    ]
    fig.legend(
        handles=handles,
        title="Added noise (mean displacement error)",
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=6,
        frameon=False,
        fontsize=9,
        title_fontsize=10,
        columnspacing=1.25,
    )
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.18, top=0.90, hspace=0.30, wspace=0.12)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(FIGURE_DIR / f"{STEM}.{extension}", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    atomic_csv(summary, SOURCE_DIR / f"{STEM}.csv")
    print(f"Saved {FIGURE_DIR / STEM}.png/.pdf/.svg", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="Recompute all noise and bootstrap replicates")
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--cohort-size", type=int, default=500)
    parser.add_argument("--threads", type=int, default=min(4, get_num_threads()))
    args = parser.parse_args()
    set_num_threads(args.threads)
    if args.recompute or not SUMMARY_PATH.is_file() or not MANIFEST_PATH.is_file():
        run_analysis(args.replicates, args.bootstrap, args.cohort_size)
    else:
        try:
            validate_cached_results()
        except ValueError as error:
            raise SystemExit(f"{error}") from error
    plot_figure()


if __name__ == "__main__":
    main()
