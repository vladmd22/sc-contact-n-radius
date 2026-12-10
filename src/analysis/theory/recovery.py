"""Recovery curves, all-intersections solver, and whole-cell bootstrap.

The solver fixes the interpolation rule in advance: each tabulated q2(r) and
q3(r) curve is linearly interpolated between adjacent finite radii.  It reports
all point crossings and all coincident intervals; it does not silently select
the crossing closest to a preferred radius.  A point estimate is valid only
when its common q satisfies 0 < q <= 1.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from graph_estimators import summarize_population


@dataclass(frozen=True)
class Intersection:
    kind: str
    radius_lo: float
    radius_hi: float
    q_lo: float
    q_hi: float
    radius: float
    q: float
    valid: bool
    reason: str
    segment_index: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class IntersectionResult:
    intersections: tuple[Intersection, ...]
    valid_intersections: tuple[Intersection, ...]
    unique_valid_point: bool
    point_estimate: Intersection | None
    n_nonfinite_segments: int

    def to_dict(self) -> dict:
        return {
            "intersections": [x.to_dict() for x in self.intersections],
            "valid_intersections": [x.to_dict() for x in self.valid_intersections],
            "unique_valid_point": self.unique_valid_point,
            "point_estimate": self.point_estimate.to_dict() if self.point_estimate else None,
            "n_nonfinite_segments": self.n_nonfinite_segments,
        }


def _make_point(radius: float, q: float, segment_index: int) -> Intersection:
    valid = bool(np.isfinite(q) and 0 < q <= 1)
    reason = "valid" if valid else "common q is outside 0 < q <= 1 or nonfinite"
    return Intersection(
        kind="point",
        radius_lo=float(radius),
        radius_hi=float(radius),
        q_lo=float(q),
        q_hi=float(q),
        radius=float(radius),
        q=float(q),
        valid=valid,
        reason=reason,
        segment_index=int(segment_index),
    )


def solve_all_intersections(
    radii: Sequence[float], q2: Sequence[float], q3: Sequence[float]
) -> IntersectionResult:
    """Find every intersection of two piecewise-linear recovery curves.

    Coincident intervals are retained as intervals and are never called a
    unique point estimate.  Nonfinite segments are counted and skipped.
    """
    r = np.asarray(radii, dtype=float)
    a = np.asarray(q2, dtype=float)
    b = np.asarray(q3, dtype=float)
    if r.ndim != 1 or r.shape != a.shape or r.shape != b.shape or len(r) < 2:
        raise ValueError("radii, q2, and q3 must be equal-length 1-D arrays with length >= 2")
    if np.any(~np.isfinite(r)) or np.any(np.diff(r) <= 0):
        raise ValueError("radii must be finite and strictly increasing")
    d = a - b
    roots: list[Intersection] = []
    skipped = 0
    for i in range(len(r) - 1):
        if not np.all(np.isfinite([a[i], a[i + 1], b[i], b[i + 1], d[i], d[i + 1]])):
            skipped += 1
            continue
        if d[i] == 0 and d[i + 1] == 0:
            qlo = (a[i] + b[i]) / 2.0
            qhi = (a[i + 1] + b[i + 1]) / 2.0
            valid = bool(0 < min(qlo, qhi) and max(qlo, qhi) <= 1)
            roots.append(
                Intersection(
                    kind="coincident_interval",
                    radius_lo=float(r[i]),
                    radius_hi=float(r[i + 1]),
                    q_lo=float(qlo),
                    q_hi=float(qhi),
                    radius=float((r[i] + r[i + 1]) / 2.0),
                    q=float((qlo + qhi) / 2.0),
                    valid=valid,
                    reason="valid nonunique interval" if valid else "invalid coincident interval",
                    segment_index=i,
                )
            )
        elif d[i] == 0:
            roots.append(_make_point(r[i], (a[i] + b[i]) / 2.0, i))
        elif d[i] * d[i + 1] < 0:
            fraction = -d[i] / (d[i + 1] - d[i])
            radius = r[i] + fraction * (r[i + 1] - r[i])
            qa = a[i] + fraction * (a[i + 1] - a[i])
            qb = b[i] + fraction * (b[i + 1] - b[i])
            roots.append(_make_point(radius, (qa + qb) / 2.0, i))
        if i == len(r) - 2 and d[i + 1] == 0 and d[i] != 0:
            roots.append(_make_point(r[i + 1], (a[i + 1] + b[i + 1]) / 2.0, i))

    # Consecutive zero-difference segments can create adjacent interval roots;
    # do not collapse them, but remove any duplicate point roots defensively.
    deduplicated: list[Intersection] = []
    point_radii: set[float] = set()
    for root in roots:
        if root.kind == "point":
            key = float(root.radius)
            if key in point_radii:
                continue
            point_radii.add(key)
        deduplicated.append(root)
    valid = tuple(x for x in deduplicated if x.valid)
    point_valid = [x for x in valid if x.kind == "point"]
    unique = len(valid) == 1 and len(point_valid) == 1
    return IntersectionResult(
        intersections=tuple(deduplicated),
        valid_intersections=valid,
        unique_valid_point=unique,
        point_estimate=point_valid[0] if unique else None,
        n_nonfinite_segments=skipped,
    )


def population_q_curves(
    fish_by_radius: Sequence[Sequence[np.ndarray]],
    hic: Sequence[np.ndarray],
    statistic: str = "pooled",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute q2(r), q3(r) using pooled or conditional-mean estimands."""
    if len(fish_by_radius) == 0:
        raise ValueError("fish_by_radius must contain at least one radius")
    h = summarize_population(hic)
    q2, q3 = [], []
    for graphs in fish_by_radius:
        f = summarize_population(graphs)
        if statistic == "pooled":
            f2, f3, h2, h3 = f.pooled_p2, f.pooled_gcc, h.pooled_p2, h.pooled_gcc
        elif statistic == "conditional":
            f2, f3 = f.mean_cell_p2, f.mean_defined_cell_gcc
            h2, h3 = h.mean_cell_p2, h.mean_defined_cell_gcc
        else:
            raise ValueError("statistic must be 'pooled' or 'conditional'")
        q2.append(h2 / f2 if np.isfinite(f2) and f2 > 0 else np.nan)
        q3.append(h3 / f3 if np.isfinite(f3) and f3 > 0 else np.nan)
    return np.asarray(q2), np.asarray(q3)


def joint_whole_cell_bootstrap(
    fish_by_radius: Sequence[Sequence[Sequence[np.ndarray]] | Sequence[np.ndarray]],
    hic: Sequence[np.ndarray],
    radii: Sequence[float],
    n_bootstrap: int = 1000,
    paired_cells: bool = False,
    statistic: str = "pooled",
    seed: int = 20261206,
) -> dict:
    """Jointly bootstrap complete radius curves and all intersection outcomes.

    Each FISH replicate resamples whole traces with replacement and recomputes
    every radius from the same sampled traces, retaining within-trace curve
    correlation.  For unpaired experiments, Hi-C cells are resampled separately.
    For thinning simulations or genuinely paired modalities, paired_cells=True
    uses the same indices for both modalities.

    The returned root interval is conditional on bootstrap replicates having a
    unique valid point.  No-solution and multiple-solution replicates are counted
    separately rather than discarded invisibly.
    """
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")
    n_fish = len(fish_by_radius[0])
    if n_fish == 0 or len(hic) == 0:
        raise ValueError("both populations must contain cells")
    if any(len(graphs) != n_fish for graphs in fish_by_radius):
        raise ValueError("the FISH cell set must be identical at every radius")
    if paired_cells and len(hic) != n_fish:
        raise ValueError("paired bootstrap requires equal FISH and Hi-C cell counts")
    rng = np.random.default_rng(seed)
    q2_reps = np.full((n_bootstrap, len(radii)), np.nan)
    q3_reps = np.full((n_bootstrap, len(radii)), np.nan)
    roots: list[IntersectionResult] = []
    for b in range(n_bootstrap):
        fish_index = rng.integers(0, n_fish, size=n_fish)
        hic_index = fish_index if paired_cells else rng.integers(0, len(hic), size=len(hic))
        sampled_fish = [[graphs[int(i)] for i in fish_index] for graphs in fish_by_radius]
        sampled_hic = [hic[int(i)] for i in hic_index]
        q2_reps[b], q3_reps[b] = population_q_curves(sampled_fish, sampled_hic, statistic)
        roots.append(solve_all_intersections(radii, q2_reps[b], q3_reps[b]))

    unique = [x.point_estimate for x in roots if x.unique_valid_point]
    no_valid = sum(len(x.valid_intersections) == 0 for x in roots)
    multiple_or_interval = sum(
        len(x.valid_intersections) > 0 and not x.unique_valid_point for x in roots
    )
    result = {
        "radii": np.asarray(radii, dtype=float),
        "q2_replicates": q2_reps,
        "q3_replicates": q3_reps,
        "q2_percentile_2.5_97.5": np.nanpercentile(q2_reps, [2.5, 97.5], axis=0),
        "q3_percentile_2.5_97.5": np.nanpercentile(q3_reps, [2.5, 97.5], axis=0),
        "intersection_results": roots,
        "n_bootstrap": int(n_bootstrap),
        "n_unique_valid_point": len(unique),
        "n_no_valid_intersection": int(no_valid),
        "n_multiple_or_interval": int(multiple_or_interval),
        "paired_cells": bool(paired_cells),
        "statistic": statistic,
        "seed": int(seed),
        "root_interval_is_conditional_on_unique_valid": True,
    }
    if unique:
        result["unique_root_r_percentile_2.5_97.5"] = np.percentile(
            [x.radius for x in unique], [2.5, 97.5]
        )
        result["unique_root_q_percentile_2.5_97.5"] = np.percentile(
            [x.q for x in unique], [2.5, 97.5]
        )
    else:
        result["unique_root_r_percentile_2.5_97.5"] = np.array([np.nan, np.nan])
        result["unique_root_q_percentile_2.5_97.5"] = np.array([np.nan, np.nan])
    return result
