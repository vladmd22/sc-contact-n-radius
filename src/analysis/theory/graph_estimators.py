"""Graph counts, pooled estimands, conditional summaries, and edge thinning.

Pooled p2 is sum(E)/sum(eligible pairs).  Pooled GCC is sum(3T)/sum(connected
triples).  Every graph remains in the population, including graphs with no
connected triples; such graphs add zero to both GCC count sums and are omitted
only from the explicitly labelled conditional per-cell GCC mean.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class GraphCounts:
    n_nodes: int
    edges: int
    eligible_pairs: int
    triangles: int
    closed_triples: int
    connected_triples: int
    open_triples: int
    p2: float
    gcc: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PopulationSummary:
    n_cells: int
    n_pair_defined: int
    n_gcc_defined: int
    n_no_connected_triples: int
    sum_edges: int
    sum_eligible_pairs: int
    sum_closed_triples: int
    sum_connected_triples: int
    pooled_p2: float
    pooled_gcc: float
    mean_cell_p2: float
    mean_defined_cell_gcc: float
    cell_gcc_standard_deviation: float
    cell_p2_standard_deviation: float

    def to_dict(self) -> dict:
        return asdict(self)


def graph_counts(adjacency: np.ndarray, eligible: np.ndarray | None = None) -> GraphCounts:
    """Count simple undirected graph observables without dropping empty cells.

    ``eligible`` is a symmetric Boolean matrix of allowed off-diagonal pairs.
    Every edge must be eligible.  If omitted, all choose(n,2) pairs are used.
    """
    a = np.asarray(adjacency)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if not np.issubdtype(a.dtype, np.bool_):
        if not np.all((a == 0) | (a == 1)):
            raise ValueError("adjacency must be binary")
    a = np.asarray(a, dtype=np.int64)
    if not np.array_equal(a, a.T) or np.any(np.diag(a) != 0):
        raise ValueError("adjacency must be symmetric with zero diagonal")
    n = len(a)
    if eligible is None:
        eligible_pairs = n * (n - 1) // 2
    else:
        e = np.asarray(eligible, dtype=bool)
        if e.shape != a.shape or not np.array_equal(e, e.T) or np.any(np.diag(e)):
            raise ValueError("eligible must be symmetric with zero diagonal and match adjacency")
        if np.any((a != 0) & ~e):
            raise ValueError("an edge lies outside the eligible-pair mask")
        eligible_pairs = int(np.triu(e, k=1).sum())
    degrees = a.sum(axis=1, dtype=np.int64)
    edges = int(degrees.sum() // 2)
    triangles = int((((a @ a) * a).sum(dtype=np.int64)) // 6)
    connected = int((degrees * (degrees - 1) // 2).sum(dtype=np.int64))
    closed = 3 * triangles
    return GraphCounts(
        n_nodes=int(n),
        edges=edges,
        eligible_pairs=int(eligible_pairs),
        triangles=triangles,
        closed_triples=closed,
        connected_triples=connected,
        open_triples=connected - closed,
        p2=edges / eligible_pairs if eligible_pairs else np.nan,
        gcc=closed / connected if connected else np.nan,
    )


def summarize_population(adjacencies: Sequence[np.ndarray]) -> PopulationSummary:
    """Return pooled population and conditional per-cell summaries side by side."""
    if len(adjacencies) == 0:
        raise ValueError("at least one graph is required")
    counts = [graph_counts(a) for a in adjacencies]
    sum_edges = sum(c.edges for c in counts)
    sum_eligible = sum(c.eligible_pairs for c in counts)
    sum_closed = sum(c.closed_triples for c in counts)
    sum_connected = sum(c.connected_triples for c in counts)
    p2 = np.array([c.p2 for c in counts], dtype=float)
    gcc = np.array([c.gcc for c in counts], dtype=float)
    p2_defined = np.isfinite(p2)
    gcc_defined = np.isfinite(gcc)
    return PopulationSummary(
        n_cells=len(counts),
        n_pair_defined=int(p2_defined.sum()),
        n_gcc_defined=int(gcc_defined.sum()),
        n_no_connected_triples=int((~gcc_defined).sum()),
        sum_edges=int(sum_edges),
        sum_eligible_pairs=int(sum_eligible),
        sum_closed_triples=int(sum_closed),
        sum_connected_triples=int(sum_connected),
        pooled_p2=sum_edges / sum_eligible if sum_eligible else np.nan,
        pooled_gcc=sum_closed / sum_connected if sum_connected else np.nan,
        mean_cell_p2=float(np.mean(p2[p2_defined])) if np.any(p2_defined) else np.nan,
        mean_defined_cell_gcc=float(np.mean(gcc[gcc_defined])) if np.any(gcc_defined) else np.nan,
        cell_gcc_standard_deviation=float(np.std(gcc[gcc_defined], ddof=1))
        if gcc_defined.sum() > 1 else np.nan,
        cell_p2_standard_deviation=float(np.std(p2[p2_defined], ddof=1))
        if p2_defined.sum() > 1 else np.nan,
    )


def thin_independent_edges(
    adjacency: np.ndarray, q: float, rng: np.random.Generator
) -> np.ndarray:
    """Retain each existing undirected edge independently with probability q."""
    if not np.isfinite(q) or not 0 <= q <= 1:
        raise ValueError("q must lie in [0,1]")
    a = np.asarray(adjacency)
    # graph_counts also validates input and eligibility conventions.
    graph_counts(a)
    a = np.asarray(a, dtype=bool)
    if q == 1:
        return a.copy()
    if q == 0:
        return np.zeros_like(a)
    upper = np.triu(a, k=1)
    retain = rng.random(a.shape) < q
    upper_retained = np.triu(upper & retain, k=1)
    return upper_retained | upper_retained.T


def coordinates_to_graph(coordinates: np.ndarray, radius: float) -> np.ndarray:
    """Construct a hard-cutoff graph from finite Euclidean coordinates."""
    xyz = np.asarray(coordinates, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or np.any(~np.isfinite(xyz)):
        raise ValueError("coordinates must be a finite n by 3 array")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    delta = xyz[:, None, :] - xyz[None, :, :]
    a = np.sum(delta * delta, axis=2) <= radius * radius
    np.fill_diagonal(a, False)
    return a


def ratio(numerator: float, denominator: float) -> float:
    """Ratio returning NaN for a zero denominator instead of dividing by zero."""
    return numerator / denominator if np.isfinite(denominator) and denominator != 0 else np.nan
