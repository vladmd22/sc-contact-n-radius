"""Reproducible FISH/scHi-C graph analysis for the final processed datasets.

The primary estimand pools additive graph counts, not mean per-cell GCC. FISH
eligible pairs contain detected loci only; Hi-C uses the complete matched grid.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import pdist, squareform

DROS_RADII = np.array([100, 150, 200, 250, 300, 350, 400, 500, 600, 700, 800, 900, 1000], dtype=float)
MOUSE_RADII = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 750, 1000], dtype=float)
SEED = 20261208
COUNT_COLUMNS = ["n_pairs", "n_possible_pairs", "n_closed_triples", "n_connected_triples"]


def _validate_min_counts(min_counts) -> tuple[int, ...]:
    """Return an ordered collection of unique integer thresholds, all >= 1."""
    if isinstance(min_counts, (str, bytes)):
        raise ValueError("min_counts must be a nonempty ordered collection of integers")
    try:
        values = tuple(min_counts)
    except TypeError as exc:
        raise ValueError("min_counts must be a nonempty ordered collection of integers") from exc
    if not values:
        raise ValueError("min_counts must not be empty")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1
           for value in values):
        raise ValueError("every min_count must be an integer >= 1")
    values = tuple(int(value) for value in values)
    if len(set(values)) != len(values):
        raise ValueError("min_counts must contain unique values")
    return values


def _validate_min_count(min_count: int) -> int:
    return _validate_min_counts((min_count,))[0]


def load_fish(path: str | Path, min_detected: int = 3) -> dict:
    if isinstance(min_detected, (bool, np.bool_)) or not isinstance(min_detected, (int, np.integer)) or min_detected < 1:
        raise ValueError("min_detected must be an integer >= 1")
    with Path(path).open("rb") as handle:
        data = pickle.load(handle)
    xyz = np.asarray(data["coordinates_nm"], dtype=float)
    detected = np.isfinite(xyz).all(axis=2)
    keep = detected.sum(axis=1) >= min_detected
    if not keep.any():
        raise ValueError(f"No FISH traces with >= {min_detected} detected loci: {path}")
    return data | {"coordinates_nm": xyz[keep], "trace_ids": np.asarray(data["trace_ids"])[keep]}


def graph_counts(adjacency: np.ndarray) -> dict[str, float | int]:
    """Undirected graph counts on the supplied complete or detected grid."""
    a = np.asarray(adjacency, dtype=np.int64)
    n = len(a)
    degree = a.sum(axis=1, dtype=np.int64)
    edges = int(degree.sum() // 2)
    triangles = int(((a @ a) * a).sum(dtype=np.int64) // 6)
    closed = 3 * triangles
    connected = int((degree * (degree - 1) // 2).sum(dtype=np.int64))
    possible = n * (n - 1) // 2
    return {
        "n_bins": n, "n_pairs": edges, "n_possible_pairs": possible,
        "n_triangles": triangles, "n_connected_triples": connected,
        "n_closed_triples": closed, "n_open_triples": connected - closed,
        "pair_frac": edges / possible if possible else np.nan,
        "gcc": closed / connected if connected else np.nan,
    }


def fish_graph_metrics(data: dict, radii: np.ndarray, min_sep: int = 1) -> pd.DataFrame:
    """Per-trace counts; missing FISH loci are removed from that trace's graph."""
    rows = []
    for trace_id, xyz in zip(data["trace_ids"], data["coordinates_nm"]):
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        distances = squareform(pdist(xyz))
        n = len(xyz)
        for radius in radii:
            adjacency = (distances <= radius).astype(np.uint8)
            np.fill_diagonal(adjacency, 0)
            if min_sep > 1:
                adjacency[np.abs(np.subtract.outer(np.arange(n), np.arange(n))) < min_sep] = 0
            rows.append({"trace_id": str(trace_id), "radius_nm": float(radius),
                         "n_detected": n, **graph_counts(adjacency)})
    return pd.DataFrame(rows)


def fish_noise_metrics(data: dict, radii: np.ndarray, levels: list[int], seed: int = SEED) -> pd.DataFrame:
    """Independent Gaussian noise with target mean 3-D displacement per level."""
    rng = np.random.default_rng(seed)
    rows, displacement = [], {}
    for trace_id, original in zip(data["trace_ids"], data["coordinates_nm"]):
        xyz = original[np.isfinite(original).all(axis=1)]
        for noise in [0, *levels]:
            noisy = xyz.copy()
            if noise:
                error = rng.normal(scale=noise / 1.6, size=noisy.shape)
                noisy += error
                displacement.setdefault(noise, []).append(np.linalg.norm(error, axis=1))
            distances = squareform(pdist(noisy))
            for radius in radii:
                adjacency = (distances <= radius).astype(np.uint8)
                np.fill_diagonal(adjacency, 0)
                stat = graph_counts(adjacency)
                rows.append({"trace_id": str(trace_id), "noise_nm": noise,
                             "radius_nm": float(radius), "gcc": stat["gcc"]})
    for noise, values in displacement.items():
        observed = np.concatenate(values).mean()
        print(f"Noise {noise} nm: observed mean displacement {observed:.2f} nm", flush=True)
    return pd.DataFrame(rows)


def target_intervals(loci: pd.DataFrame, included: np.ndarray | None = None) -> pd.DataFrame:
    frame = loci.copy().reset_index(drop=True)
    if included is not None:
        frame = frame.loc[included].reset_index(drop=True)
    frame["target_index"] = np.arange(len(frame), dtype=np.int32)
    frame["original_index"] = np.arange(len(loci), dtype=np.int32) if included is None else np.flatnonzero(included)
    frame["start0"] = frame.Chrom_Start.astype(np.int64) - 1
    frame["end0"] = frame.Chrom_End.astype(np.int64)
    return frame


def midpoint_bin_map(bins: pd.DataFrame, targets: pd.DataFrame, chrom: str,
                     aggregate: bool = False) -> pd.DataFrame:
    """Map Hi-C bins to target loci by midpoint containment.

    ``aggregate=True`` permits many fine bins per target, as required when
    coarsening Lee 1-kb contacts to the 30-kb Hafner grid.
    """
    targets = targets[targets.Chrom.eq(chrom)].sort_values("start0").reset_index(drop=True)
    starts = targets.start0.to_numpy(np.int64)
    ends = targets.end0.to_numpy(np.int64)
    subset = bins[bins.chrom.eq(chrom)].copy()
    midpoint = (subset.start.to_numpy(np.int64) + subset.end.to_numpy(np.int64) - 1) // 2
    index = np.searchsorted(starts, midpoint, side="right") - 1
    valid = (index >= 0) & (index < len(targets))
    valid[valid] &= midpoint[valid] < ends[index[valid]]
    subset = subset.loc[valid].copy()
    index = index[valid]
    mapped = targets.iloc[index][["target_index", "original_index"]].reset_index(drop=True)
    result = subset[["bin_id"]].reset_index(drop=True).join(mapped)
    complete = result.target_index.nunique() == len(targets)
    if not complete or (not aggregate and len(result) != len(targets)):
        raise ValueError(f"Invalid midpoint mapping for {chrom}: {len(result)} bins for {len(targets)} targets")
    return result.sort_values(["target_index", "bin_id"]).reset_index(drop=True)


def nagano_bin_map(bins: pd.DataFrame, mapping: pd.DataFrame, targets: pd.DataFrame, region: str) -> pd.DataFrame:
    """Use validated mm9/mm10 correspondences, with explicit 30-kb bin midpoints.

    Each validated source interval is converted to its already aggregated mm9 bin.
    The associated Hafner start identifies the target FISH locus exactly. This is
    necessarily less precise than the old fend-level liftOver comparison.
    """
    current = mapping[(mapping.region.eq(region)) & mapping.comparison_status.eq("compared")].copy()
    target = targets[targets.Chrom.eq(region)].copy()
    start_to_target = dict(zip(target.Chrom_Start.astype(np.int64), target.target_index))
    original_to_target = dict(zip(target.Chrom_Start.astype(np.int64), target.original_index))
    current["target_index"] = current.hafner_mm10_start_1based.map(start_to_target)
    current["original_index"] = current.hafner_mm10_start_1based.map(original_to_target)
    source = bins[bins.chrom.eq(region)].copy().sort_values("start")
    source_starts = source.start.to_numpy(np.int64)
    source_ends = source.end.to_numpy(np.int64)
    current["source_midpoint"] = current.nagano_mm9_start_0based + 15_000
    source_index = np.searchsorted(source_starts, current.source_midpoint.to_numpy(np.int64), side="right") - 1
    valid = (source_index >= 0) & (source_index < len(source))
    valid[valid] &= current.source_midpoint.to_numpy(np.int64)[valid] < source_ends[source_index[valid]]
    current["bin_id"] = np.where(valid, source.bin_id.to_numpy(np.int64)[source_index.clip(0)], -1)
    result = current[["bin_id", "target_index", "original_index"]]
    if result.isna().any().any() or result.bin_id.lt(0).any() or result.target_index.nunique() != len(target) or len(result) != len(target):
        raise ValueError(f"Validated Nagano mapping failed for {region}")
    return result.astype(np.int64).sort_values("target_index").reset_index(drop=True)


def hic_region_metrics(root: Path, dataset: str, targets: pd.DataFrame, mapping: pd.DataFrame,
                       groups: list[str] | None = None, qc_only: bool = False,
                       min_counts=(1, 2)) -> pd.DataFrame:
    """Extract matched regional raw-count graphs from uniform per-cell NPZ files."""
    min_counts = _validate_min_counts(min_counts)
    directory = root / "data" / "processed" / "schic" / dataset
    cells = pd.read_csv(directory / "cells.csv")
    if qc_only:
        cells = cells[cells.qc_pass.eq(1)]
    if groups is not None:
        cells = cells[cells.group.isin(groups)]
    n_bins = int(pd.read_csv(directory / "bins.csv.gz", usecols=["bin_id"]).bin_id.max()) + 1
    local = np.full(n_bins, -1, dtype=np.int32)
    original = np.full(n_bins, -1, dtype=np.int32)
    local[mapping.bin_id.to_numpy(np.int64)] = mapping.target_index.to_numpy(np.int32)
    original[mapping.bin_id.to_numpy(np.int64)] = mapping.original_index.to_numpy(np.int32)
    n = int(mapping.target_index.max()) + 1
    rows = []
    for number, cell in enumerate(cells.itertuples(index=False), 1):
        with np.load(root / cell.output_path, allow_pickle=False) as contacts:
            a, b, count = contacts["bin1"], contacts["bin2"], contacts["count"]
        oa, ob = original[a], original[b]
        a, b = local[a], local[b]
        keep = (a >= 0) & (b >= 0)
        a, b, count = a[keep], b[keep], count[keep]
        oa, ob = oa[keep], ob[keep]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        sep = np.abs(oa - ob)
        keep = (lo != hi) & (sep >= 1)
        lo, hi, count = lo[keep], hi[keep], count[keep]
        depth = int(count.sum())
        keys = lo.astype(np.int64) * n + hi
        unique, inverse = np.unique(keys, return_inverse=True)
        totals = np.bincount(inverse, weights=count).astype(np.int64)
        for min_count in min_counts:
            selected = unique[totals >= min_count]
            adjacency = np.zeros((n, n), dtype=np.int64)
            adjacency[selected // n, selected % n] = 1
            adjacency |= adjacency.T
            rows.append({"dataset": dataset, "cell": str(cell.cell_id),
                         "group": getattr(cell, "group", "all"), "min_count": min_count,
                         "min_sep": 1, "regional_depth": depth, **graph_counts(adjacency)})
        if number % 250 == 0 or number == len(cells):
            print(f"{dataset} {getattr(cell, 'group', 'all')}: {number}/{len(cells)} cells", flush=True)
    return pd.DataFrame(rows)


def select_hic_pixels(path: Path, chrom_bins: np.ndarray | None = None,
                      target_map: np.ndarray | None = None, n_target: int | None = None,
                      original_map: np.ndarray | None = None) -> dict[str, np.ndarray | int]:
    with np.load(path, allow_pickle=False) as contacts:
        a, b, count = contacts["bin1"].astype(np.int64), contacts["bin2"].astype(np.int64), contacts["count"].astype(np.int64)
    if chrom_bins is not None:
        a, b = chrom_bins[a], chrom_bins[b]
    if target_map is not None:
        original_a = original_map[a] if original_map is not None else a
        original_b = original_map[b] if original_map is not None else b
        a, b = target_map[a], target_map[b]
    else:
        original_a, original_b = a, b
    keep = (a >= 0) & (b >= 0) & (a != b) & (count > 0)
    a, b, count = a[keep], b[keep], count[keep]
    separation = np.abs(original_a[keep] - original_b[keep])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * 10_000_000 + hi
    unique, inverse = np.unique(key, return_inverse=True)
    weights = np.bincount(inverse, weights=count).astype(np.int64)
    unique_lo, unique_hi = unique // 10_000_000, unique % 10_000_000
    # Contacts are already unique in processed NPZ files; maximum preserves the
    # original-grid separation when fine Lee bins collapse onto one target pair.
    unique_sep = np.full(len(unique), -1, dtype=np.int64)
    np.maximum.at(unique_sep, inverse, separation)
    n = n_target if n_target is not None else (int(chrom_bins.max()) + 1 if chrom_bins is not None else 0)
    return {"i": unique_lo.astype(np.int32), "j": unique_hi.astype(np.int32),
            "count": weights, "sep": unique_sep.astype(np.int32), "n": n}


def whole_genome_cis_pixels(path: Path, bins: pd.DataFrame) -> dict[str, np.ndarray | int]:
    """Retain raw cis, off-diagonal contacts on the original global bin grid."""
    chrom = bins.chrom.astype(str).to_numpy()
    with np.load(path, allow_pickle=False) as contacts:
        a, b = contacts["bin1"].astype(np.int64), contacts["bin2"].astype(np.int64)
        count = contacts["count"].astype(np.int64)
    keep = (chrom[a] == chrom[b]) & (a != b) & (count > 0)
    a, b, count = a[keep], b[keep], count[keep]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * 10_000_000 + hi
    unique, inverse = np.unique(key, return_inverse=True)
    weights = np.bincount(inverse, weights=count).astype(np.int64)
    return {"i": (unique // 10_000_000).astype(np.int32),
            "j": (unique % 10_000_000).astype(np.int32), "count": weights,
            "sep": (hi - lo).astype(np.int32), "n": len(bins)}


def sparse_counts(i: np.ndarray, j: np.ndarray, n: int) -> dict[str, float | int]:
    upper = sparse.csr_matrix((np.ones(len(i), dtype=np.int64), (i, j)), shape=(n, n))
    adjacency = (upper + upper.T).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel().astype(np.int64)
    closed = int((adjacency @ adjacency).multiply(adjacency).sum())
    connected = int((degree * (degree - 1) // 2).sum())
    return {"n_bins": n, "n_pairs": len(i), "n_possible_pairs": n * (n - 1) // 2,
            "n_triangles": closed // 6, "n_connected_triples": connected,
            "n_closed_triples": closed // 2, "n_open_triples": connected - closed // 2,
            "pair_frac": len(i) / (n * (n - 1) // 2), "gcc": (closed / 2) / connected if connected else np.nan}


def hic_minsep(pixels: dict, min_separations: list[int], min_count: int = 1) -> list[dict]:
    min_count = _validate_min_count(min_count)
    rows = []
    for separation in min_separations:
        keep = (pixels["sep"] >= separation) & (pixels["count"] >= min_count)
        rows.append({"min_sep": separation, **sparse_counts(pixels["i"][keep], pixels["j"][keep], pixels["n"])})
    return rows


def hic_downsample(pixels: dict, fractions: list[float], repeats: int, rng: np.random.Generator,
                   min_sep: int = 1, min_count: int = 1) -> list[dict]:
    min_count = _validate_min_count(min_count)
    keep = (pixels["sep"] >= min_sep) & (pixels["count"] > 0)
    i, j, count = pixels["i"][keep], pixels["j"][keep], pixels["count"][keep]
    total = int(count.sum())
    rows = []
    for fraction in fractions:
        requested = int(round(total * fraction))
        for repeat in range(1 if fraction >= 1 else repeats):
            kept = count if fraction >= 1 else (np.zeros_like(count) if requested == 0 else rng.multivariate_hypergeometric(count, requested))
            edges = kept >= min_count
            rows.append({"frac": fraction, "repeat": repeat, "contacts_orig": total,
                         "contacts_kept": requested, **sparse_counts(i[edges], j[edges], pixels["n"])})
    return rows


def safe_divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(np.broadcast_shapes(np.shape(numerator), np.shape(denominator)), np.nan, dtype=float),
                     where=np.asarray(denominator) != 0)


def recovery_curves(fish: pd.DataFrame, hic: pd.DataFrame, identity: dict, min_count: int) -> pd.DataFrame:
    f = fish.groupby("radius_nm")[COUNT_COLUMNS].sum().reindex(columns=COUNT_COLUMNS)
    h = hic[hic.min_count.eq(min_count)][COUNT_COLUMNS].sum()
    result = f.reset_index()
    for name in COUNT_COLUMNS:
        result[f"hic_{name}"] = int(h[name])
    # Convert indexed Series to arrays before assigning to the RangeIndex table;
    # otherwise pandas aligns radii as row labels and silently creates NaNs.
    result["q2"] = ((h.n_pairs / h.n_possible_pairs) / (f.n_pairs / f.n_possible_pairs)).to_numpy()
    result["q3"] = ((h.n_closed_triples / h.n_connected_triples) / (f.n_closed_triples / f.n_connected_triples)).to_numpy()
    result["n_fish"] = fish.trace_id.nunique()
    result["n_hic"] = hic[hic.min_count.eq(min_count)].cell.nunique()
    result["min_count"] = min_count
    for key, value in identity.items():
        result[key] = value
    return result


def solve_intersections(radii, q2, q3):
    """Return all crossings of piecewise-linear curves and identifiability status."""
    radii, q2, q3 = map(lambda x: np.asarray(x, dtype=float), (radii, q2, q3))
    difference = q2 - q3
    roots = []
    for i in range(len(radii) - 1):
        if not np.all(np.isfinite([q2[i:i + 2], q3[i:i + 2]])):
            continue
        d0, d1 = difference[i:i + 2]
        if d0 == 0 and d1 == 0:
            roots.append({"kind": "coincident_interval", "radius_nm": (radii[i] + radii[i + 1]) / 2,
                          "q": (q2[i] + q2[i + 1] + q3[i] + q3[i + 1]) / 4,
                          "radius_lo": radii[i], "radius_hi": radii[i + 1]})
        elif d0 == 0 or d0 * d1 < 0:
            fraction = 0 if d0 == 0 else -d0 / (d1 - d0)
            radius = radii[i] + fraction * (radii[i + 1] - radii[i])
            q = q2[i] + fraction * (q2[i + 1] - q2[i])
            roots.append({"kind": "point", "radius_nm": radius, "q": q,
                          "radius_lo": radius, "radius_hi": radius})
    if difference[-1] == 0 and difference[-2] != 0:
        roots.append({"kind": "point", "radius_nm": radii[-1], "q": q2[-1],
                      "radius_lo": radii[-1], "radius_hi": radii[-1]})
    for root in roots:
        root["valid"] = bool(np.isfinite(root["q"]) and 0 < root["q"] <= 1)
    valid = [root for root in roots if root["valid"]]
    unique = len(valid) == 1 and valid[0]["kind"] == "point"
    status = "unique_valid" if unique else ("no_valid_intersection" if not valid else "nonunique_valid")
    return roots, status


def comparison_tensors(fish: pd.DataFrame, hic: pd.DataFrame, radii: np.ndarray):
    f = fish.pivot(index="trace_id", columns="radius_nm", values=COUNT_COLUMNS[0])
    ids = f.index.to_numpy()
    tensor = np.empty((len(ids), len(radii), 4), dtype=np.int64)
    for k, column in enumerate(COUNT_COLUMNS):
        tensor[:, :, k] = fish.pivot(index="trace_id", columns="radius_nm", values=column).loc[ids, radii].to_numpy()
    selected = hic[hic.min_count.isin([1, 2])]
    cells = np.sort(selected.cell.unique())
    h = np.empty((len(cells), 2, 4), dtype=np.int64)
    for mc in (1, 2):
        for k, column in enumerate(COUNT_COLUMNS):
            h[:, mc - 1, k] = selected[selected.min_count.eq(mc)].set_index("cell").loc[cells, column]
    return tensor, h, cells


def bootstrap_comparison(fish: pd.DataFrame, hic: pd.DataFrame, radii: np.ndarray,
                         n_bootstrap: int = 100, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Whole-trace/whole-cell resampling; all radii and MC settings share draws."""
    f, h, _ = comparison_tensors(fish, hic, radii)
    rng = np.random.default_rng(seed)
    fi = rng.integers(0, len(f), size=(n_bootstrap, len(f)))
    hi = rng.integers(0, len(h), size=(n_bootstrap, len(h)))
    # Integer multinomial cohort weights are efficient for larger resampling runs.
    fw = np.apply_along_axis(np.bincount, 1, fi, minlength=len(f))
    hw = np.apply_along_axis(np.bincount, 1, hi, minlength=len(h))
    fs = np.einsum("bn,nrc->brc", fw, f, optimize=True)
    hs = np.einsum("bn,nmc->bmc", hw, h, optimize=True)
    q2 = safe_divide(hs[:, None, :, 0] * fs[:, :, None, 1],
                     hs[:, None, :, 1] * fs[:, :, None, 0])
    q3 = safe_divide(hs[:, None, :, 2] * fs[:, :, None, 3], hs[:, None, :, 3] * fs[:, :, None, 2])
    roots, curves = [], []
    for mc in (1, 2):
        for b in range(n_bootstrap):
            intersections, status = solve_intersections(radii, q2[b, :, mc - 1], q3[b, :, mc - 1])
            valid = [x for x in intersections if x["valid"]]
            root = valid[0] if status == "unique_valid" else {"radius_nm": np.nan, "q": np.nan}
            roots.append({"bootstrap": b, "min_count": mc, "status": status,
                          "rc_nm": root["radius_nm"], "q": root["q"], "n_intersections": len(intersections)})
            for k, radius in enumerate(radii):
                curves.append({"bootstrap": b, "min_count": mc, "radius_nm": radius,
                               "q2": q2[b, k, mc - 1], "q3": q3[b, k, mc - 1]})
    return pd.DataFrame(roots), pd.DataFrame(curves)


def estimate_row(curves: pd.DataFrame, identity: dict, min_count: int, bootstrap: pd.DataFrame | None = None) -> dict:
    group = curves[curves.min_count.eq(min_count)].sort_values("radius_nm")
    intersections, status = solve_intersections(group.radius_nm, group.q2, group.q3)
    valid = [x for x in intersections if x["valid"]]
    point = valid[0] if status == "unique_valid" else {"radius_nm": np.nan, "q": np.nan}
    row = dict(identity) | {"min_count": min_count, "min_sep": 1,
        "n_fish": int(group.n_fish.iloc[0]), "n_hic": int(group.n_hic.iloc[0]),
        "status": status, "rc_nm": point["radius_nm"], "q": point["q"],
        "n_intersections": len(intersections), "n_valid_intersections": len(valid),
        "radii_nm": ";".join(str(int(x)) for x in group.radius_nm),
        "q_interpretation": "Operational contact recovery; not a direct biochemical ligation probability"}
    if bootstrap is not None:
        b = bootstrap[bootstrap.min_count.eq(min_count)]
        good = b[b.status.eq("unique_valid")]
        row.update({"n_bootstrap": len(b), "n_bootstrap_unique_valid": len(good),
                    "n_bootstrap_no_valid": int(b.status.eq("no_valid_intersection").sum()),
                    "n_bootstrap_nonunique": int(b.status.eq("nonunique_valid").sum()),
                    "bootstrap_unique_valid_fraction": len(good) / len(b)})
        for name, values in [("rc_nm", good.rc_nm), ("q", good.q)]:
            row[f"bootstrap_{name}_sd"] = values.std(ddof=1) if len(good) > 1 else np.nan
            row[f"bootstrap_{name}_p2_5"] = values.quantile(.025) if len(good) else np.nan
            row[f"bootstrap_{name}_p97_5"] = values.quantile(.975) if len(good) else np.nan
        row["uncertainty_condition"] = "Conditional on a unique valid bootstrap intersection"
    return row


def stable_seed(label: str) -> int:
    return (SEED + int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "little")) % (2**32)


def write_json(path: Path, value: dict):
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + "\n", encoding="utf-8")
