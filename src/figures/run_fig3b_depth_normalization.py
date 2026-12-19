"""Depth-matched Figure 3b inference with 10,000 bootstrap repetitions.

The three mESC protocols are compared against the same two-accession Murphy FISH
reference as the published original estimates. Every cell with at least 12 unique
off-diagonal HoxA valid read pairs is retained and downsampled without replacement
to exactly 12 pairs. Filled/solid estimates in Figure 3b come from this analysis;
open/dashed estimates are the original full-cohort values.

Uncertainty uses independent whole-trace resampling within each FISH accession
and whole-cell resampling within each Hi-C cohort. Intervals are conditional on a
unique valid pairs-triples intersection; all acceptance counts are reported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache" / "fig3b_depth"
RESULTS = ROOT / "results" / "source_data"
sys.path.insert(0, str(ROOT / "src" / "analysis" / "theory"))
from recovery import solve_all_intersections  # noqa: E402

SEED = 20261218
TARGET_DEPTH = 12
N_BINS = 52
POSSIBLE_PAIRS = N_BINS * (N_BINS - 1) // 2
DATASETS = ["Nagano_2017_scHi-C_G1", "Li_2023_scNanoHi-C_direct", "Lee_2023_scHi-C"]
EXPECTED_NATIVE = {
    "Nagano_2017_scHi-C_G1": (93.707386, 0.066264),
    "Li_2023_scNanoHi-C_direct": (68.551693, 0.143780),
    "Lee_2023_scHi-C": (71.255945, 0.279568),
}


def stable_seed(label: str) -> int:
    digest = hashlib.sha256(f"{SEED}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def curves_from_counts(edges, possible, closed, connected) -> tuple[np.ndarray, np.ndarray]:
    p2 = np.divide(edges, possible, out=np.full(np.shape(edges), np.nan, dtype=float), where=possible > 0)
    gcc = np.divide(closed, connected, out=np.full(np.shape(closed), np.nan, dtype=float), where=connected > 0)
    return p2, gcc


def load_fish() -> tuple[np.ndarray, list[dict], tuple[np.ndarray, np.ndarray], dict]:
    path = CACHE / "murphy_fish_count_tables.npz"
    populations = []
    with np.load(path) as archive:
        radii = archive["radii_nm"].astype(float)
        expected = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 750, 1000], dtype=float)
        assert np.array_equal(radii, expected)
        accessions = sorted({key.split("_")[1] for key in archive.files if key.startswith("accession_")})
        assert accessions == ["4DNFI7XAFWPA", "4DNFIKV75N54"]
        for accession in accessions:
            prefix = f"accession_{accession}"
            population = {
                "accession": accession,
                "trace_ids": archive[prefix + "_trace_ids"].astype(str),
                "edges": archive[prefix + "_edges"].astype(np.int64),
                "connected": archive[prefix + "_connected"].astype(np.int64),
                "closed": archive[prefix + "_closed"].astype(np.int64),
                "possible": archive[prefix + "_possible"].astype(np.int64),
            }
            n = len(population["trace_ids"])
            assert population["edges"].shape == (n, len(radii))
            assert (population["possible"] > 0).all()
            populations.append(population)
    edges = sum(p["edges"].sum(axis=0) for p in populations)
    possible = sum(int(p["possible"].sum()) for p in populations)
    closed = sum(p["closed"].sum(axis=0) for p in populations)
    connected = sum(p["connected"].sum(axis=0) for p in populations)
    point = curves_from_counts(edges, possible, closed, connected)
    metadata = {"accessions": {p["accession"]: len(p["trace_ids"]) for p in populations},
                "n_traces_total": sum(len(p["trace_ids"]) for p in populations),
                "sha256": sha256(path)}
    return radii, populations, point, metadata


def bootstrap_fish(populations: list[dict], n_boot: int, batch_size: int = 32) -> dict[str, np.ndarray]:
    """Multinomial trace weights are exactly equivalent to resampling n traces."""
    n_radii = populations[0]["edges"].shape[1]
    output = {
        "edges": np.zeros((n_boot, n_radii), dtype=np.int64),
        "possible": np.zeros(n_boot, dtype=np.int64),
        "closed": np.zeros((n_boot, n_radii), dtype=np.int64),
        "connected": np.zeros((n_boot, n_radii), dtype=np.int64),
    }
    for population in populations:
        name = population["accession"]
        n = len(population["trace_ids"])
        rng = np.random.default_rng(stable_seed(f"FISH:{name}:n={n_boot}"))
        probabilities = np.full(n, 1.0 / n)
        local = {key: np.zeros_like(value) for key, value in output.items()}
        for start in range(0, n_boot, batch_size):
            stop = min(n_boot, start + batch_size)
            weights = rng.multinomial(n, probabilities, size=stop - start)
            local["edges"][start:stop] = weights @ population["edges"]
            local["possible"][start:stop] = weights @ population["possible"]
            local["closed"][start:stop] = weights @ population["closed"]
            local["connected"][start:stop] = weights @ population["connected"]
        for key in output:
            output[key] += local[key]
        print(f"Bootstrapped FISH {name}: {n} traces x {n_boot} replicates", flush=True)
    return output


def hic_count_tables(matrices: np.ndarray, n_radii: int) -> dict[str, np.ndarray]:
    adjacency = (matrices >= 1).astype(np.int64)
    degree = adjacency.sum(axis=2)
    edges = degree.sum(axis=1) // 2
    connected = (degree * (degree - 1) // 2).sum(axis=1)
    closed = np.einsum("tij,tjk,tki->t", adjacency, adjacency, adjacency) // 2
    return {
        "edges": np.repeat(edges[:, None], n_radii, axis=1),
        "connected": np.repeat(connected[:, None], n_radii, axis=1),
        "closed": np.repeat(closed[:, None], n_radii, axis=1),
        "possible": np.full(len(matrices), POSSIBLE_PAIRS, dtype=np.int64),
    }


def downsample_cell(matrix: np.ndarray, target: int, seed: int) -> np.ndarray:
    upper_index = np.triu_indices(matrix.shape[0], k=1)
    counts = matrix[upper_index].astype(np.int64)
    assert counts.sum() >= target
    rng = np.random.default_rng(seed)
    sampled = rng.multivariate_hypergeometric(counts, target, method="marginals")
    upper = np.zeros_like(matrix, dtype=np.int64)
    upper[upper_index] = sampled
    result = upper + upper.T
    assert np.triu(result, k=1).sum() == target
    return result


def point_from_tables(tables: dict[str, np.ndarray], fish_point, radii: np.ndarray) -> dict:
    h_p2, h_gcc = curves_from_counts(
        tables["edges"].sum(axis=0), tables["possible"].sum(),
        tables["closed"].sum(axis=0), tables["connected"].sum(axis=0),
    )
    f_p2, f_gcc = fish_point
    q2, q3 = h_p2 / f_p2, h_gcc / f_gcc
    result = solve_all_intersections(radii, q2, q3)
    assert result.unique_valid_point and result.point_estimate is not None
    return {"r_c_nm": float(result.point_estimate.radius), "p_c": float(result.point_estimate.q)}


def bootstrap_dataset(
    name: str, tables: dict[str, np.ndarray], fish_boot: dict[str, np.ndarray],
    radii: np.ndarray, n_boot: int,
) -> tuple[pd.DataFrame, dict]:
    n = len(tables["possible"])
    rng = np.random.default_rng(stable_seed(f"Hi-C:{name}:n={n_boot}"))
    probabilities = np.full(n, 1.0 / n)
    h = {key: np.zeros_like(value, shape=(n_boot, *value.shape[1:])) for key, value in tables.items()}
    batch_size = 256
    for start in range(0, n_boot, batch_size):
        stop = min(n_boot, start + batch_size)
        weights = rng.multinomial(n, probabilities, size=stop - start)
        for key in tables:
            h[key][start:stop] = weights @ tables[key]

    f_p2, f_gcc = curves_from_counts(
        fish_boot["edges"], fish_boot["possible"][:, None],
        fish_boot["closed"], fish_boot["connected"],
    )
    h_p2, h_gcc = curves_from_counts(h["edges"], h["possible"][:, None], h["closed"], h["connected"])
    q2, q3 = h_p2 / f_p2, h_gcc / f_gcc
    records = []
    for b in range(n_boot):
        result = solve_all_intersections(radii, q2[b], q3[b])
        if result.unique_valid_point and result.point_estimate is not None:
            status, rc, pc = "unique_valid", result.point_estimate.radius, result.point_estimate.q
        elif len(result.valid_intersections) == 0:
            status, rc, pc = "no_valid_intersection", np.nan, np.nan
        else:
            status, rc, pc = "nonunique_valid", np.nan, np.nan
        records.append((name, b, status, rc, pc))
    replicates = pd.DataFrame(records, columns=["dataset", "bootstrap", "status", "r_c_nm", "p_c"])
    accepted = replicates[replicates.status == "unique_valid"]
    assert not accepted.empty, f"No valid bootstrap intersections for {name}"
    summary = {
        "n_bootstrap": n_boot,
        "n_unique_valid": int(len(accepted)),
        "n_no_valid_intersection": int((replicates.status == "no_valid_intersection").sum()),
        "n_nonunique_valid": int((replicates.status == "nonunique_valid").sum()),
        "bootstrap_acceptance": float(len(accepted) / n_boot),
        "r_c_bootstrap_mean_nm": float(accepted.r_c_nm.mean()),
        "r_c_bootstrap_sd_nm": float(accepted.r_c_nm.std(ddof=1)),
        "p_c_bootstrap_mean": float(accepted.p_c.mean()),
        "p_c_bootstrap_sd": float(accepted.p_c.std(ddof=1)),
        "r_c_ci95_lo": float(accepted.r_c_nm.quantile(0.025)),
        "r_c_ci95_hi": float(accepted.r_c_nm.quantile(0.975)),
        "p_c_ci95_lo": float(accepted.p_c.quantile(0.025)),
        "p_c_ci95_hi": float(accepted.p_c.quantile(0.975)),
        "hic_bootstrap_seed": stable_seed(f"Hi-C:{name}:n={n_boot}"),
    }
    return replicates, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    args = parser.parse_args()
    if args.n_bootstrap < 2:
        raise ValueError("--n-bootstrap must be at least 2")
    started = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    radii, fish, fish_point, fish_metadata = load_fish()
    fish_boot = bootstrap_fish(fish, args.n_bootstrap)
    rows, all_replicates, native_checks = [], [], {}

    for name in DATASETS:
        path = CACHE / f"{name}_matrices.npz"
        with np.load(path) as archive:
            matrices = archive["matrices"].astype(np.int64)
            cells = archive["cells"].astype(str)
            depths = archive["native_offdiagonal_valid_pairs"].astype(np.int64)
        assert np.array_equal(depths, np.triu(matrices, k=1).sum(axis=(1, 2)))
        assert len(cells) == len(matrices) and len(set(cells)) == len(cells)
        native_tables = hic_count_tables(matrices, len(radii))
        native_point = point_from_tables(native_tables, fish_point, radii)
        expected = EXPECTED_NATIVE[name]
        assert np.isclose(native_point["r_c_nm"], expected[0], atol=1e-5, rtol=0), (name, native_point, expected)
        assert np.isclose(native_point["p_c"], expected[1], atol=1e-6, rtol=0), (name, native_point, expected)
        native_checks[name] = {**native_point, "expected_r_c_nm": expected[0], "expected_p_c": expected[1],
                               "n_cells": len(cells)}
        print(f"{name}: native regression passed {native_point}", flush=True)

        eligible = np.flatnonzero(depths >= TARGET_DEPTH)
        assert len(eligible) >= 2
        thinned = np.stack([
            downsample_cell(matrices[i], TARGET_DEPTH, stable_seed(f"thin:{name}:{cells[i]}:depth={TARGET_DEPTH}"))
            for i in eligible
        ])
        assert (np.triu(thinned, k=1).sum(axis=(1, 2)) == TARGET_DEPTH).all()
        tables = hic_count_tables(thinned, len(radii))
        point = point_from_tables(tables, fish_point, radii)
        replicates, summary = bootstrap_dataset(name, tables, fish_boot, radii, args.n_bootstrap)
        all_replicates.append(replicates)
        row = {
            "dataset": name, "depth": TARGET_DEPTH, "depth_status": "downsampled",
            "n_cells_total": len(cells), "n_cells": len(eligible),
            "native_median_depth": float(np.median(depths)),
            "eligible_native_depth_min": int(depths[eligible].min()),
            "eligible_native_depth_max": int(depths[eligible].max()),
            "success": True, **point, **summary,
            "uncertainty_condition": "conditional on unique valid intersection",
            "downsampling": "exact without replacement; unique off-diagonal valid read pairs",
            "cache_sha256": sha256(path),
        }
        rows.append(row)
        print(f"{name} @ {TARGET_DEPTH} pairs/cell: n={len(eligible)}, "
              f"r_c={point['r_c_nm']:.6f} nm, p_c={point['p_c']:.8f}, "
              f"acceptance={summary['bootstrap_acceptance']:.4f}", flush=True)

    estimates = pd.DataFrame(rows)
    estimates.to_csv(HERE / "fig3b_depth_matched_estimates.csv", index=False, float_format="%.15g")
    estimates.to_csv(RESULTS / "fig3b_depth_matched_estimates.csv", index=False, float_format="%.15g")
    replicates = pd.concat(all_replicates, ignore_index=True)
    replicates.to_csv(RESULTS / "fig3b_depth_bootstrap_replicates.csv.gz", index=False, compression="gzip")
    manifest = {
        "status": "complete", "n_bootstrap": args.n_bootstrap, "seed_base": SEED,
        "target_depth_unique_offdiagonal_valid_pairs_per_cell": TARGET_DEPTH,
        "eligibility": "all cells with native off-diagonal depth >= target; no top-cell selection",
        "downsampling": "multivariate hypergeometric sampling without replacement within each cell",
        "fish_reference": fish_metadata,
        "fish_bootstrap": "independent accession-stratified whole-trace resampling; shared across protocols",
        "hic_bootstrap": "independent whole-cell resampling within each protocol",
        "radii_nm": radii.tolist(), "min_count": 1, "min_separation_bins": 1,
        "native_point_regressions": native_checks,
        "interval_condition": "2.5/97.5 percentiles conditional on a unique valid intersection",
        "acceptance_rate": "unconditional fraction of all bootstrap replicates with a unique valid intersection",
        "runtime_seconds": time.time() - started,
        "outputs": {
            "estimates": "src/figures/fig3b_depth_matched_estimates.csv",
            "replicates": "results/source_data/fig3b_depth_bootstrap_replicates.csv.gz",
        },
    }
    text = json.dumps(manifest, indent=2) + "\n"
    (HERE / "fig3b_depth_analysis_manifest.json").write_text(text, encoding="utf-8")
    (RESULTS / "fig3b_depth_analysis_manifest.json").write_text(text, encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
