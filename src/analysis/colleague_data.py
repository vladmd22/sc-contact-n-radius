"""Load raw FISH coordinates and compute per-cell graph-count curves.

The loaders implement the same missing-locus and duplicate policies as the
colleague notebooks. Coordinates are always represented as trace x locus x XYZ
arrays in nm, with unobserved localizations kept as NaN.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd
from numba import njit, prange

try:  # Support both package imports and direct execution from src/analysis.
    from .fish_core import load_fof_ct
except ImportError:  # pragma: no cover - used by the preparation CLI
    from fish_core import load_fof_ct


DROSOPHILA_RADII = np.array(
    [100, 150, 200, 250, 300, 350, 400, 500, 600, 700, 800, 900, 1000],
    dtype=float,
)
BINTU_RADII = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 750, 1000], dtype=float)
MOUSE_RADII = BINTU_RADII.copy()
UNIT_NOTE = (
    "Declared micron conflicts with the established nanometre-scale ChrTracer "
    "representation; source XYZ is explicitly treated as nm with factor 1."
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    filename: str
    n_loci: int
    step_kb: float
    radii_nm: np.ndarray
    kind: str


def _bintu_specs() -> list[DatasetSpec]:
    rows = [
        ("IMR90_chr21-18-20Mb", 65),
        ("IMR90_chr21-28-30Mb", 65),
        ("A549_chr21-28-30Mb", 65),
        ("K562_chr21-28-30Mb", 65),
        ("HCT116_chr21-28-30Mb_untreated", 65),
        ("HCT116_chr21-28-30Mb_6h_auxin", 65),
        ("HCT116_chr21-34-37Mb_untreated", 83),
        ("HCT116_chr21-34-37Mb_6h_auxin", 83),
    ]
    return [
        DatasetSpec(name, f"{name}.csv", n_loci, 30.0, BINTU_RADII, "bintu")
        for name, n_loci in rows
    ]


COLLEAGUE_DATASETS = [
    *_bintu_specs(),
    DatasetSpec("ORCA_WT_2kb_rpt1", "ORCA_WT_2kb_rpt1.txt", 52, 2.0, DROSOPHILA_RADII, "orca"),
    DatasetSpec("ORCA_WT_10kb_rpt1", "ORCA_WT_10kb_rpt1.txt", 70, 10.0, DROSOPHILA_RADII, "orca"),
    DatasetSpec("ORCA_WT_10kb_rpt2", "ORCA_WT_10kb_rpt2.txt", 70, 10.0, DROSOPHILA_RADII, "orca"),
]


def _finish_coordinates(
    coordinates: np.ndarray,
    trace_ids: np.ndarray,
    loci: pd.DataFrame,
    metadata: dict,
) -> dict:
    coords = np.asarray(coordinates, dtype=np.float64)
    detected = np.isfinite(coords).all(axis=2)
    keep = detected.sum(axis=1) >= 3
    if not keep.any():
        raise ValueError("No traces with at least three detected loci")
    coords = coords[keep]
    ids = np.asarray(trace_ids, dtype=str)[keep]
    detected = detected[keep]
    meta = dict(metadata)
    meta.update(
        coordinate_unit="nm",
        coordinate_order=["x", "y", "z"],
        missing_policy="NaN; no imputation; traces with fewer than three detected loci excluded",
        n_traces=len(ids),
        n_loci=coords.shape[1],
        n_detected_loci=int(detected.sum()),
        array_shape=list(coords.shape),
    )
    trace_metadata = pd.DataFrame(
        {
            "trace_id": ids,
            "cell_id": ids,
            "n_detected_loci": detected.sum(axis=1).astype(np.int32),
            "n_missing_loci": (coords.shape[1] - detected.sum(axis=1)).astype(np.int32),
        }
    )
    return {
        "coordinates_nm": coords,
        "trace_ids": ids,
        "cell_ids": ids.copy(),
        "loci": loci.reset_index(drop=True),
        "trace_metadata": trace_metadata,
        "metadata": meta,
    }


def load_bintu_coordinates(path: str | Path, n_loci: int) -> dict:
    """Load a Bintu segment-center CSV without imputing missing segments."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        description = handle.readline().strip()
    match = re.search(r"region\s+(chr\w+):([0-9.]+)Mb-([0-9.]+)Mb", description)
    if not match:
        raise ValueError(f"Cannot parse Bintu region: {description}")
    chrom, start_mb, end_mb = match.group(1), float(match.group(2)), float(match.group(3))
    frame = pd.read_csv(path, skiprows=1)
    frame.columns = [column.strip() for column in frame.columns]
    required = {"Chromosome index", "Segment index", "Z", "X", "Y"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Unexpected Bintu columns in {path}: {sorted(frame.columns)}")
    frame = frame.dropna(subset=["Chromosome index", "Segment index"]).copy()
    frame["trace_id"] = frame["Chromosome index"].astype(str)
    frame["locus_index"] = frame["Segment index"].astype(int) - 1
    if frame.locus_index.min() < 0 or frame.locus_index.max() >= n_loci:
        raise ValueError(f"Unexpected segment indices in {path}")
    for column in ["X", "Y", "Z"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.sort_index().drop_duplicates(["trace_id", "locus_index"], keep="first")
    trace_ids = pd.unique(frame.trace_id).astype(str)
    trace_lookup = {value: index for index, value in enumerate(trace_ids)}
    coords = np.full((len(trace_ids), n_loci, 3), np.nan, dtype=np.float64)
    ti = frame.trace_id.map(trace_lookup).to_numpy(dtype=np.int64)
    coords[ti, frame.locus_index.to_numpy(dtype=np.int64)] = frame[["X", "Y", "Z"]].to_numpy(float)
    starts = np.rint(start_mb * 1e6 + np.arange(n_loci) * 30_000).astype(np.int64)
    loci = pd.DataFrame(
        {
            "locus_index": np.arange(n_loci, dtype=np.int32),
            "Chrom": chrom,
            "Chrom_Start": starts,
            "Chrom_End": starts + 30_000,
            "source_locus_id": np.arange(1, n_loci + 1, dtype=np.int32),
        }
    )
    return _finish_coordinates(
        coords,
        trace_ids,
        loci,
        {
            "dataset": path.stem,
            "study": "Bintu et al. 2018 ChromatinImaging",
            "source_path": str(path),
            "source_description": description,
            "region": f"{chrom}:{start_mb:g}-{end_mb:g} Mb",
            "step_kb": 30.0,
        },
    )


def load_orca_coordinates(path: str | Path, n_loci: int) -> dict:
    """Load ORCA traces using the colleague notebook's highest-h deduplication."""
    path = Path(path)
    frame = pd.read_csv(path, usecols=["x", "y", "z", "h", "read", "dataType", "fov", "s"])
    frame = frame[frame.dataType.eq("H")].dropna(subset=["x", "y", "z", "read", "fov", "s"])
    frame = frame.sort_values("h", ascending=False).drop_duplicates(["fov", "s", "read"])
    frame["trace_id"] = "fov" + frame.fov.astype(str) + "_s" + frame.s.astype(str)
    frame["locus_index"] = frame.read.astype(int) - 1
    if frame.locus_index.min() != 0 or frame.locus_index.max() != n_loci - 1:
        raise ValueError(f"Unexpected ORCA read IDs in {path}")
    trace_ids = pd.unique(frame.trace_id).astype(str)
    trace_lookup = {value: index for index, value in enumerate(trace_ids)}
    coords = np.full((len(trace_ids), n_loci, 3), np.nan, dtype=np.float64)
    ti = frame.trace_id.map(trace_lookup).to_numpy(dtype=np.int64)
    coords[ti, frame.locus_index.to_numpy(dtype=np.int64)] = frame[["x", "y", "z"]].to_numpy(float)
    if n_loci == 70:
        region, start, end, step = "A_700kb_10kb", 12_200_000, 12_900_000, 10.0
    elif n_loci == 52:
        region, start, end, step = "B_130kb_2kb", 12_634_000, 12_765_000, 2.0
    else:
        raise ValueError(f"Unsupported ORCA locus count: {n_loci}")
    edges = np.linspace(start, end, n_loci + 1)
    loci = pd.DataFrame(
        {
            "locus_index": np.arange(n_loci, dtype=np.int32),
            "Chrom": "chr3R",
            "Chrom_Start": np.rint(edges[:-1]).astype(np.int64),
            "Chrom_End": np.rint(edges[1:]).astype(np.int64),
            "source_locus_id": np.arange(1, n_loci + 1, dtype=np.int32),
        }
    )
    return _finish_coordinates(
        coords,
        trace_ids,
        loci,
        {
            "dataset": path.stem,
            "study": "Mateo et al. 2019 BX-C ORCA",
            "source_path": str(path),
            "region": region,
            "step_kb": step,
            "source_processing": "dataType=H; highest-h duplicate resolution per fov/s/read",
        },
    )


def load_mouse_coordinates(path: str | Path, duplicate_policy: str = "first") -> dict:
    """Load the Murphy mESC FOF-CT source with explicit duplicate handling.

    ``first`` matches the repository's processed tables. ``drop`` matches the
    colleague notebook and removes every ambiguous trace/locus localization.
    """
    if duplicate_policy not in {"first", "drop"}:
        raise ValueError("duplicate_policy must be 'first' or 'drop'")
    path = Path(path)
    table = load_fof_ct(path, source_unit="nm", unit_note=UNIT_NOTE)
    frame = table.frame.copy()
    if duplicate_policy == "drop":
        frame = frame.dropna(subset=["X", "Y", "Z", "Trace_ID", "Chrom_Start"])
        ambiguous = frame.duplicated(["Trace_ID", "Chrom_Start"], keep=False)
        frame = frame.loc[~ambiguous].copy()
    else:
        frame = frame.sort_index().drop_duplicates(
            ["Trace_ID", "Chrom", "Chrom_Start", "Chrom_End"], keep="first"
        )
    loci = (
        frame[["Chrom", "Chrom_Start", "Chrom_End"]]
        .drop_duplicates()
        .sort_values(["Chrom", "Chrom_Start", "Chrom_End"])
        .reset_index(drop=True)
    )
    if len(loci) != 52 or not np.all(np.diff(loci.Chrom_Start) == 5000):
        raise ValueError("Expected 52 regularly spaced 5-kb mESC loci")
    if not np.all(loci.Chrom_End - loci.Chrom_Start == 5000):
        raise ValueError("Expected 5-kb mESC segments")
    loci["locus_index"] = np.arange(len(loci), dtype=np.int32)
    loci["source_locus_id"] = np.arange(1, len(loci) + 1, dtype=np.int32)
    lookup = {int(start): index for index, start in enumerate(loci.Chrom_Start)}
    frame["locus_index"] = frame.Chrom_Start.map(lookup)
    trace_ids = pd.unique(frame.Trace_ID).astype(str)
    trace_lookup = {value: index for index, value in enumerate(trace_ids)}
    coords = np.full((len(trace_ids), len(loci), 3), np.nan, dtype=np.float64)
    ti = frame.Trace_ID.map(trace_lookup).to_numpy(dtype=np.int64)
    coords[ti, frame.locus_index.to_numpy(dtype=np.int64)] = frame[["X", "Y", "Z"]].to_numpy(float)
    return _finish_coordinates(
        coords,
        trace_ids,
        loci,
        {
            "dataset": "Murphy_2024_HoxA_4DNFIKV75N54",
            "study": "Murphy et al. 2024 HoxA",
            "accession": "4DNFIKV75N54",
            "source_path": str(path),
            "region": "mESC HoxA chr6, biological replicate 1",
            "step_kb": 5.0,
            "duplicate_policy": duplicate_policy,
            **table.metadata,
        },
    )


_POPCOUNT8 = np.array([int(value).bit_count() for value in range(256)], dtype=np.uint8)


@njit(inline="always")
def _popcount64(x):
    # Byte lookup avoids signed-overflow differences in the multiply-based
    # bit-hack across Numba/LLVM versions (notably for bits 60--63).
    total = np.uint8(0)
    for shift in range(0, 64, 8):
        total += _POPCOUNT8[(x >> np.uint64(shift)) & np.uint64(0xFF)]
    return int(total)


@njit(parallel=True)
def radius_counts(coords, observed, radii2, ii, jj, r_min, inv_step):
    """Return per-cell edges, connected triples, and closed triples by radius."""
    n_cells, n, _ = coords.shape
    n_r = len(radii2)
    n_words = (n + 63) // 64
    counts = np.zeros((n_cells, n_r, 3), dtype=np.int64)
    possible = np.zeros(n_cells, dtype=np.int64)
    for a in prange(n_cells):
        n_obs = np.sum(observed[a])
        if n_obs < 3:
            continue
        possible[a] = n_obs * (n_obs - 1) // 2
        head = np.full(n_r, -1, dtype=np.int64)
        nxt = np.empty(len(ii), dtype=np.int64)
        for p in range(len(ii)):
            i, j = ii[p], jj[p]
            if not (observed[a, i] and observed[a, j]):
                continue
            dx = coords[a, i, 0] - coords[a, j, 0]
            dy = coords[a, i, 1] - coords[a, j, 1]
            dz = coords[a, i, 2] - coords[a, j, 2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 > radii2[-1]:
                continue
            if inv_step > 0:
                k = max(0, min(n_r - 1, int(np.ceil((np.sqrt(d2) - r_min) * inv_step))))
                while k > 0 and d2 <= radii2[k - 1]:
                    k -= 1
                while k < n_r and d2 > radii2[k]:
                    k += 1
            else:
                k = np.searchsorted(radii2, d2)
            if k < n_r:
                nxt[p] = head[k]
                head[k] = p
        degree = np.zeros(n, dtype=np.int64)
        adj = np.zeros((n, n_words), dtype=np.uint64)
        e = total = closed = 0
        for k in range(n_r):
            p = head[k]
            while p >= 0:
                i, j = ii[p], jj[p]
                total += degree[i] + degree[j]
                common = 0
                for w in range(n_words):
                    common += _popcount64(adj[i, w] & adj[j, w])
                closed += 3 * common
                adj[i, j // 64] |= np.uint64(1) << np.uint64(j % 64)
                adj[j, i // 64] |= np.uint64(1) << np.uint64(i % 64)
                degree[i] += 1
                degree[j] += 1
                e += 1
                p = nxt[p]
            counts[a, k, 0] = e
            counts[a, k, 1] = total
            counts[a, k, 2] = closed
    return counts, possible


def spatial_counts(coords: np.ndarray, radii_nm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute all radius counts, preserving NaN loci through an observed mask."""
    xyz = np.asarray(coords, dtype=np.float64)
    radii = np.asarray(radii_nm, dtype=float)
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError("Expected trace x locus x XYZ coordinates")
    if len(radii) == 0 or np.any(np.diff(radii) <= 0):
        raise ValueError("Radii must be strictly increasing")
    observed = np.isfinite(xyz).all(axis=2)
    ii, jj = np.triu_indices(xyz.shape[1], 1)
    steps = np.diff(radii)
    inv_step = 1 / steps[0] if len(steps) and np.allclose(steps, steps[0], rtol=1e-9, atol=1e-12) else 0.0
    return radius_counts(xyz, observed, radii**2, ii, jj, radii[0], inv_step)


def per_cell_frame(payload: dict, radii_nm: np.ndarray) -> pd.DataFrame:
    """Create the schema consumed by 01_chromatin_transitivity.ipynb."""
    coords = payload["coordinates_nm"]
    counts, _ = spatial_counts(coords, radii_nm)
    edges, connected, closed = [counts[:, :, i] for i in range(3)]
    if np.any(closed % 3) or np.any(closed > connected):
        raise AssertionError("Invalid triple counts")
    n_detected = np.isfinite(coords).all(axis=2).sum(axis=1)
    n_cells, n_radii = len(coords), len(radii_nm)
    with np.errstate(divide="ignore", invalid="ignore"):
        transitivity = closed / connected
    return pd.DataFrame(
        {
            "cell": np.repeat(payload["trace_ids"], n_radii),
            "eps": np.tile(np.asarray(radii_nm, dtype=float), n_cells),
            "n_detected": np.repeat(n_detected, n_radii).astype(np.int64),
            "edges": edges.reshape(-1),
            "closed": closed.reshape(-1),
            "open": (connected - closed).reshape(-1),
            "gcc": transitivity.reshape(-1),
            "triangles": (closed // 3).reshape(-1),
            "eligible_pairs": np.repeat(n_detected * (n_detected - 1) // 2, n_radii),
            "connected": connected.reshape(-1),
        }
    )
