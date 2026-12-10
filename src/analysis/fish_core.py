"""Robust FOF-CT/Bintu trace loading and detected-locus contact-network statistics.

All internal distances are nanometres. No genomic locus is imputed. Pair and
triple denominators are calculated independently for each trace from detected
loci only. The public loaders retain an explicit coordinate-unit audit.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

NM_PER_UNIT = {'nm': 1.0, 'nanometer': 1.0, 'nanometre': 1.0,
               'micron': 1000.0, 'micrometre': 1000.0, 'um': 1000.0, 'µm': 1000.0}


@dataclass
class TraceTable:
    frame: pd.DataFrame
    metadata: dict[str, Any]


def _normalise_columns(columns: Iterable[str]) -> list[str]:
    canonical = {}
    for col in columns:
        key = col.strip()
        low = key.lower()
        aliases = {'x': 'X', 'y': 'Y', 'z': 'Z', 'trace_id': 'Trace_ID',
                   'spot_id': 'Spot_ID', 'chrom': 'Chrom', 'chrom_start': 'Chrom_Start',
                   'chrom_end': 'Chrom_End', 'cell_id': 'Cell_ID', 'readout': 'Readout'}
        canonical[key] = aliases.get(low, key)
    return [canonical[c.strip()] for c in columns]


def convert_coordinates_to_nm(frame: pd.DataFrame, source_unit: str) -> pd.DataFrame:
    """Return a copy with XYZ converted explicitly to nm."""
    key = source_unit.strip().lower()
    if key not in NM_PER_UNIT:
        raise ValueError(f'Unsupported coordinate unit: {source_unit!r}')
    out = frame.copy()
    factor = NM_PER_UNIT[key]
    for col in ['X', 'Y', 'Z']:
        out[col] = pd.to_numeric(out[col], errors='coerce') * factor
    out.attrs['coordinate_conversion_factor_to_nm'] = factor
    return out


def load_fof_ct(path: str | Path, source_unit: str | None = None,
                unit_note: str = '') -> TraceTable:
    """Load a FOF-CT core table using its actual column declaration.

    `source_unit` is an intentional, recorded override of the declared unit.
    It is never inferred silently from coordinate magnitude.
    """
    path = Path(path)
    metadata: dict[str, Any] = {'path': str(path), 'format': 'FOF-CT'}
    columns = None
    data_start = None
    with path.open('r', encoding='utf-8-sig', errors='replace') as handle:
        for i, line in enumerate(handle):
            stripped = line.strip().lstrip('\ufeff')
            if stripped.startswith('##') and '=' in stripped:
                key, value = stripped[2:].split('=', 1)
                metadata[key.strip()] = value.split(',')[0].strip()
            if stripped.startswith('##columns='):
                declaration = stripped.split('=', 1)[1].strip()
                columns = _normalise_columns(declaration.strip('()').split(','))
                data_start = i + 1
                break
    if columns is None or data_start is None:
        raise ValueError(f'No FOF-CT column declaration in {path}')
    required = {'Trace_ID', 'X', 'Y', 'Z', 'Chrom', 'Chrom_Start', 'Chrom_End'}
    # Chrom is allowed to be absent from a malformed declaration if an actual
    # data field supplies it; every other required field must be declared.
    if not (required - {'Chrom'}).issubset(columns):
        raise ValueError(f'Missing required columns in {path}: {(required - {"Chrom"}) - set(columns)}')
    raw = pd.read_csv(path, skiprows=data_start, header=None, dtype=str,
                      encoding='utf-8-sig', low_memory=False).dropna(how='all')
    declared_columns = list(columns)
    difference = raw.shape[1] - len(columns)
    candidates: list[tuple[list[str], list[str], list[str]]] = []
    from itertools import combinations
    if difference == 0:
        candidates = [(list(columns), [], [])]
    elif difference < 0:
        # Extra declared fields (observed: R) are removed only when the complete
        # required schema can still be aligned to the actual data width.
        for dropped_indices in combinations(range(len(columns)), -difference):
            candidate = [c for i, c in enumerate(columns) if i not in dropped_indices]
            if required.issubset(candidate):
                candidates.append((candidate, [columns[i] for i in dropped_indices], []))
    else:
        # Missing declared fields (observed: Chrom) are inserted only when all
        # missing required names exactly account for the extra data fields.
        missing = required - set(columns)
        if len(missing) == difference == 1:
            name = next(iter(missing))
            for position in range(len(columns) + 1):
                candidates.append((columns[:position] + [name] + columns[position:], [], [name]))
    best_score, best_columns, best_dropped, best_added = -np.inf, None, None, None
    for candidate, dropped, added in candidates:
        preview = raw.iloc[:1000].copy()
        preview.columns = candidate
        start = pd.to_numeric(preview['Chrom_Start'], errors='coerce')
        end = pd.to_numeric(preview['Chrom_End'], errors='coerce')
        target_rows = (start > 1000) & end.notna()
        chrom_valid = preview.loc[target_rows, 'Chrom'].fillna('').str.match(r'^chr[0-9A-Za-z_]+$').mean()
        genomic_valid = (end[target_rows] > start[target_rows]).mean()
        chrom_valid = 0.0 if pd.isna(chrom_valid) else chrom_valid
        genomic_valid = 0.0 if pd.isna(genomic_valid) else genomic_valid
        trace_numeric = pd.to_numeric(preview['Trace_ID'], errors='coerce')
        trace_valid = trace_numeric.notna().mean()
        trace_repetition = 1.0 - preview['Trace_ID'].nunique() / len(preview)
        spot_uniqueness = preview['Spot_ID'].nunique() / len(preview) if 'Spot_ID' in preview else 0.0
        score = (5.0 * chrom_valid + 3.0 * genomic_valid + trace_valid +
                 2.0 * trace_repetition + spot_uniqueness)
        if score > best_score:
            best_score, best_columns, best_dropped, best_added = score, candidate, dropped, added
    if best_columns is None or best_score < 8.5:
        raise ValueError(f'Cannot reconcile declared columns with data fields in {path}')
    columns, dropped_columns, added_columns = best_columns, best_dropped, best_added
    frame = raw.copy()
    frame.columns = columns
    frame = frame[frame['Trace_ID'].notna()].copy()
    frame = frame[~frame['Trace_ID'].str.startswith('#')].copy()
    for col in ['Chrom_Start', 'Chrom_End']:
        frame[col] = pd.to_numeric(frame[col], errors='coerce')
    frame = frame.dropna(subset=['Chrom', 'Chrom_Start', 'Chrom_End']).copy()
    non_target_rows = int(((frame['Chrom_Start'] <= 0) | (frame['Chrom_End'] <= frame['Chrom_Start'])).sum())
    frame = frame[(frame['Chrom_Start'] > 0) & (frame['Chrom_End'] > frame['Chrom_Start'])].copy()
    frame['Chrom_Start'] = frame['Chrom_Start'].astype(np.int64)
    frame['Chrom_End'] = frame['Chrom_End'].astype(np.int64)
    frame['Trace_ID'] = frame['Trace_ID'].astype(str)
    frame['Chrom'] = frame['Chrom'].astype(str)
    chrom_validity = frame['Chrom'].str.match(r'^chr[0-9A-Za-z_]+$').mean()
    if chrom_validity < 0.99:
        raise ValueError(f'Actual Chrom column is invalid in {path}; validity={chrom_validity:.3f}')
    declared = metadata.get('XYZ_unit', 'unspecified')
    used = source_unit or declared
    frame = convert_coordinates_to_nm(frame, used)
    metadata.update(declared_xyz_unit=declared, source_unit_used=used,
                    coordinate_unit_internal='nm',
                    coordinate_conversion_factor_to_nm=NM_PER_UNIT[used.strip().lower()],
                    unit_override=source_unit is not None, unit_note=unit_note,
                    declared_columns=declared_columns, columns=columns,
                    undeclared_width_columns_dropped=';'.join(dropped_columns),
                    undeclared_width_columns_added=';'.join(added_columns),
                    chrom_label_validity=float(chrom_validity))
    frame['Spot_ID'] = frame.get('Spot_ID', pd.Series(np.arange(len(frame)), index=frame.index)).astype(str)
    if 'Cell_ID' not in frame:
        frame['Cell_ID'] = ''
    frame['Cell_ID'] = frame['Cell_ID'].fillna('').astype(str)
    return TraceTable(frame, metadata)


def load_bintu_hct116(path: str | Path) -> TraceTable:
    """Load Bintu-style HCT116 segment traces; source coordinates are nm."""
    path = Path(path)
    with path.open('r', encoding='utf-8-sig', errors='replace') as handle:
        description = handle.readline().strip()
    match = re.search(r'region\s+(chr\w+):([0-9.]+)Mb-([0-9.]+)Mb', description)
    if not match:
        raise ValueError(f'Cannot parse genomic region from {path}: {description}')
    chrom, start_mb, end_mb = match.group(1), float(match.group(2)), float(match.group(3))
    frame = pd.read_csv(path, skiprows=1)
    frame.columns = [c.strip() for c in frame.columns]
    required = {'Chromosome index', 'Segment index', 'Z', 'X', 'Y'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Unexpected Bintu columns in {path}: {list(frame.columns)}')
    out = pd.DataFrame({
        'Trace_ID': frame['Chromosome index'].astype(str),
        'Cell_ID': frame['Chromosome index'].astype(str),
        'Spot_ID': frame['Segment index'].astype(str),
        'X': pd.to_numeric(frame['X'], errors='coerce'),
        'Y': pd.to_numeric(frame['Y'], errors='coerce'),
        'Z': pd.to_numeric(frame['Z'], errors='coerce'),
        'Chrom': chrom,
        'Chrom_Start': ((start_mb * 1e6) + (frame['Segment index'] - 1) * 30_000).astype(np.int64),
        'Chrom_End': ((start_mb * 1e6) + (frame['Segment index'] - 1) * 30_000 + 30_000).astype(np.int64),
    })
    metadata = {'path': str(path), 'format': 'Bintu segment trace',
                'declared_xyz_unit': 'nm', 'source_unit_used': 'nm',
                'coordinate_unit_internal': 'nm', 'coordinate_conversion_factor_to_nm': 1.0,
                'unit_override': False, 'unit_note': 'First line explicitly states nm.',
                'description': description, 'nominal_region_start_bp': int(start_mb * 1e6),
                'nominal_region_end_bp': int(end_mb * 1e6)}
    return TraceTable(out, metadata)


def prepare_trace_arrays(table: TraceTable, min_detected: int = 3,
                         target_design: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate loci, order genomically, and construct detected-locus arrays.

    `target_design` restores documented loci that are absent from every trace in
    a CSV. It never adds coordinates or changes per-trace eligible denominators.
    """
    frame = table.frame.copy()
    frame['detected'] = np.isfinite(frame[['X', 'Y', 'Z']].to_numpy(dtype=float)).all(axis=1)
    before = len(frame)
    frame = frame.sort_index().drop_duplicates(['Chrom', 'Trace_ID', 'Chrom_Start', 'Chrom_End'], keep='first')
    duplicate_rows = before - len(frame)
    observed_loci = (frame[['Chrom', 'Chrom_Start', 'Chrom_End']].drop_duplicates()
                     .sort_values(['Chrom', 'Chrom_Start', 'Chrom_End']).reset_index(drop=True))
    if observed_loci['Chrom'].nunique() != 1:
        raise ValueError('prepare_trace_arrays requires one actual chromosome; split first')
    chrom = str(observed_loci['Chrom'].iloc[0])
    if target_design is not None:
        n_target = int(target_design['n_loci'])
        start = int(target_design['start_bp'])
        segment_length = int(target_design.get('segment_length_bp', 30_000))
        step = (int(target_design['end_bp']) - start - segment_length) / (n_target - 1)
        starts_design = np.rint(start + np.arange(n_target) * step).astype(np.int64)
        loci = pd.DataFrame({'Chrom': chrom, 'Chrom_Start': starts_design,
                             'Chrom_End': starts_design + segment_length})
        expected = set(zip(loci['Chrom'], loci['Chrom_Start'], loci['Chrom_End']))
        observed = set(zip(observed_loci['Chrom'], observed_loci['Chrom_Start'], observed_loci['Chrom_End']))
        if not observed.issubset(expected):
            raise ValueError(f'Observed loci are inconsistent with documented target grid: {observed - expected}')
    else:
        loci = observed_loci
    locus_to_index = {(r.Chrom, r.Chrom_Start, r.Chrom_End): i
                      for i, r in enumerate(loci.itertuples(index=False))}
    frame['locus_index'] = [locus_to_index[(c, s, e)] for c, s, e in
                            zip(frame['Chrom'], frame['Chrom_Start'], frame['Chrom_End'])]
    traces: list[dict[str, Any]] = []
    excluded = 0
    for trace_id, group in frame.groupby('Trace_ID', sort=False):
        group = group.sort_values('locus_index')
        detected = group['detected'].to_numpy(dtype=bool)
        if detected.sum() < min_detected:
            excluded += 1
            continue
        coords = group.loc[detected, ['X', 'Y', 'Z']].to_numpy(dtype=float)
        pos = group.loc[detected, 'locus_index'].to_numpy(dtype=int)
        allele = str(trace_id).rsplit('_', 1)[-1] if '_' in str(trace_id) else ''
        midpoint_kb = ((group.loc[detected, 'Chrom_Start'].to_numpy(dtype=float) +
                        group.loc[detected, 'Chrom_End'].to_numpy(dtype=float)) / 2000.0)
        traces.append({'trace_id': str(trace_id), 'cell_id': str(group['Cell_ID'].iloc[0]),
                       'allele_id': allele, 'positions': pos, 'coordinates': coords,
                       'genomic_midpoint_kb': midpoint_kb, 'n_detected': int(detected.sum())})
    starts = loci['Chrom_Start'].to_numpy(dtype=np.int64)
    ends = loci['Chrom_End'].to_numpy(dtype=np.int64)
    spacings = np.diff(starts)
    positive = spacings[spacings > 0]
    n_traces_total = int(frame['Trace_ID'].nunique())
    detected_rows = int(frame['detected'].sum())
    total_slots = n_traces_total * len(loci)
    metadata = dict(table.metadata)
    metadata.update(chrom=chrom, n_target_loci=len(loci), n_observed_target_loci=len(observed_loci),
                    target_grid_source='documented_design' if target_design is not None else 'observed_loci',
                    target_start_bp=int(starts.min()), target_end_bp=int(ends.max()),
                    target_span_bp=int(ends.max() - starts.min()),
                    native_probe_spacing_bp=float(np.median(positive)) if len(positive) else np.nan,
                    native_segment_length_bp=float(np.median(ends - starts)),
                    spacing_irregularity_bp=float(np.std(positive)) if len(positive) else np.nan,
                    n_traces_total=n_traces_total, n_traces_eligible=len(traces),
                    n_traces_excluded=excluded, duplicate_locus_rows_removed=int(duplicate_rows),
                    missing_locus_rows=total_slots - detected_rows,
                    detected_locus_rows=detected_rows,
                    detection_fraction=detected_rows / total_slots if total_slots else np.nan,
                    min_detected_loci=min_detected)
    return traces, metadata


def graph_metrics(adjacency: np.ndarray) -> dict[str, float | int]:
    """Exact edge/triple/GCC metrics for an undirected binary adjacency matrix."""
    adjacency = np.asarray(adjacency, dtype=bool)
    np.fill_diagonal(adjacency, False)
    n = adjacency.shape[0]
    degrees = adjacency.sum(axis=0, dtype=np.int64)
    edges = int(degrees.sum() // 2)
    ai = adjacency.astype(np.int32)
    triangles = int(np.sum((ai @ ai) * ai, dtype=np.int64) // 6)
    wedges = int(np.sum(degrees * (degrees - 1) // 2))
    open_triples = wedges - 3 * triangles
    _, labels = connected_components(adjacency, directed=False, return_labels=True)
    gcc = int(np.bincount(labels).max()) if n else 0
    possible_pairs = n * (n - 1) // 2
    possible_locus_triplets = n * (n - 1) * (n - 2) // 6
    # Connected triples are centered wedges: each triangle contributes three
    # closed triples, one for each possible center. Thus the common maximum
    # for open/closed connected-triple counts is 3 * C(n, 3).
    closed_triples = 3 * triangles
    connected = open_triples + closed_triples
    possible_connected_triples = 3 * possible_locus_triplets
    return {'n_detected': n, 'edges': edges, 'eligible_pairs': possible_pairs,
            'p2': edges / possible_pairs if possible_pairs else np.nan,
            'triangles': triangles, 'open_triples': open_triples, 'closed_triples': closed_triples,
            'eligible_triples': possible_connected_triples,
            'eligible_locus_triplets': possible_locus_triplets,
            'p_open': open_triples / possible_connected_triples if possible_connected_triples else np.nan,
            'p_closed': closed_triples / possible_connected_triples if possible_connected_triples else np.nan,
            'transitivity': closed_triples / connected if connected else np.nan,
            'gcc_nodes': gcc, 'gcc_fraction_observed': gcc / n if n else np.nan}


def pairwise_distances(coordinates_nm: np.ndarray) -> np.ndarray:
    delta = coordinates_nm[:, None, :] - coordinates_nm[None, :, :]
    return np.sqrt(np.einsum('ijk,ijk->ij', delta, delta))


def genomic_separation_kb(positions: np.ndarray, loci: pd.DataFrame | None = None,
                          probe_spacing_bp: float | None = None) -> np.ndarray:
    """Pairwise genomic separation in kb from actual midpoints or regular positions."""
    if loci is not None:
        mid = ((loci['Chrom_Start'].to_numpy() + loci['Chrom_End'].to_numpy()) / 2.0)
        values = np.abs(mid[positions, None] - mid[None, positions]) / 1000.0
    elif probe_spacing_bp is not None:
        values = np.abs(positions[:, None] - positions[None, :]) * probe_spacing_bp / 1000.0
    else:
        raise ValueError('Provide actual loci or native probe spacing')
    return values


def summarise_replicates(file_radius: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    """Hierarchical replicate means and uncertainty.

    When biological-replicate labels exist, technical files are averaged within
    each biological replicate first. Uncertainty is then computed across the
    biological means, never across pooled traces or technical duplicates. For
    datasets without replicate labels, each accession is one descriptive unit.
    """
    from scipy.stats import t
    rows = []
    for keys, group in file_radius.groupby(group_columns + ['radius_nm'], dropna=False):
        record = dict(zip(group_columns + ['radius_nm'], keys))
        record['n_files'] = group['accession'].nunique()
        has_biological = 'bio_rep' in group and group['bio_rep'].fillna('').astype(str).ne('').any()
        unit_column = 'bio_rep' if has_biological else 'accession'
        record['replicate_unit'] = 'biological_replicate_after_technical_average' if has_biological else 'accession'
        record['n_replicate_units'] = group[unit_column].nunique()
        record['n_biological_replicates'] = group['bio_rep'].nunique() if has_biological else np.nan
        record['n_traces_total'] = int(group['n_traces'].sum())
        for metric in ['p2', 'transitivity', 'gcc_fraction_observed', 'p_open', 'p_closed']:
            unit_means = group.groupby(unit_column, dropna=False)[f'{metric}_mean'].mean().dropna().to_numpy(dtype=float)
            record[metric] = np.mean(unit_means) if len(unit_means) else np.nan
            sd = np.std(unit_means, ddof=1) if len(unit_means) > 1 else np.nan
            record[f'{metric}_between_replicate_sd'] = sd
            if len(unit_means) > 1:
                half = t.ppf(0.975, len(unit_means) - 1) * sd / np.sqrt(len(unit_means))
                record[f'{metric}_ci95_low'] = np.mean(unit_means) - half
                record[f'{metric}_ci95_high'] = np.mean(unit_means) + half
            else:
                record[f'{metric}_ci95_low'] = np.nan
                record[f'{metric}_ci95_high'] = np.nan
        rows.append(record)
    return pd.DataFrame(rows)
