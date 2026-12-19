"""Prepare verified compact inputs for the Figure 3b depth normalization.

This raw-data step is optional: the compact outputs are packaged with the release.
It follows the canonical project policies and adds the two corrections needed in
Biomni's demonstration loader: individual Nagano mm9->mm10 fend mapping and
scNanoHi-C deduplication by read name plus sorted alignment-index pair.

Depth is the number of unique off-diagonal valid read pairs in the 52-bin HoxA
region. Symmetric matrix entries are never counted as independent read pairs.
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src" / "figures" / "cache" / "fig3b_depth"
N_BINS = 52
GRID_START = np.arange(N_BINS, dtype=np.int64) * 5_000 + 52_090_000
GRID_END = GRID_START + 5_001
TARGET_DEPTH = 12
DATASETS = ["Nagano_2017_scHi-C_G1", "Li_2023_scNanoHi-C_direct", "Lee_2023_scHi-C"]


def assign_grid(chrom: pd.Series | np.ndarray, positions: np.ndarray) -> np.ndarray:
    chrom = np.asarray(chrom).astype(str)
    positions = np.asarray(positions, dtype=np.int64)
    result = np.full(len(positions), -1, dtype=np.int16)
    same = chrom == "chr6"
    if not same.any():
        return result
    pos = positions[same]
    idx = np.searchsorted(GRID_START, pos, side="right") - 1
    valid = (idx >= 0) & (idx < N_BINS)
    valid[valid] &= pos[valid] < GRID_END[idx[valid]]
    result[np.flatnonzero(same)[valid]] = idx[valid]
    return result


def matrix_from_pairs(b1: np.ndarray, b2: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Aggregate unique off-diagonal pairs into a symmetric count matrix."""
    b1, b2 = np.asarray(b1, dtype=np.int64), np.asarray(b2, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.int64)
    valid = (b1 >= 0) & (b2 >= 0) & (b1 != b2) & (weights > 0)
    lo, hi = np.minimum(b1[valid], b2[valid]), np.maximum(b1[valid], b2[valid])
    weights = weights[valid]
    code = lo * N_BINS + hi
    sums = np.bincount(code, weights=weights, minlength=N_BINS * N_BINS).astype(np.int64)
    upper = sums.reshape(N_BINS, N_BINS)
    return upper + upper.T


def graph_counts(matrices: np.ndarray) -> dict[str, np.ndarray]:
    adjacency = (matrices >= 1).astype(np.int64)
    degree = adjacency.sum(axis=2)
    return {
        "edges": degree.sum(axis=1) // 2,
        "connected_triples": (degree * (degree - 1) // 2).sum(axis=1),
        "closed_triples": np.einsum("tij,tjk,tki->t", adjacency, adjacency, adjacency) // 2,
    }


def validate_against_canonical(
    name: str, matrices: np.ndarray, cells: np.ndarray, canonical: pd.DataFrame
) -> pd.DataFrame:
    observed = graph_counts(matrices)
    current = pd.DataFrame({"cell": cells.astype(str), **observed})
    expected = canonical[["cell", "edges", "connected_triples", "closed_triples"]].copy()
    expected["cell"] = expected.cell.astype(str)
    assert expected.cell.is_unique and current.cell.is_unique
    merged = expected.merge(current, on="cell", how="outer", suffixes=("_expected", "_observed"), indicator=True)
    assert merged._merge.eq("both").all(), (name, merged._merge.value_counts().to_dict())
    for column in ["edges", "connected_triples", "closed_triples"]:
        assert np.array_equal(merged[f"{column}_expected"], merged[f"{column}_observed"]), (name, column)
    print(f"{name}: native graph-count regression passed for {len(cells)} cells", flush=True)
    return merged.drop(columns="_merge")


def raw_root(workspace: Path) -> Path:
    """Resolve the consolidated release layout, with a legacy workspace fallback."""
    packaged = workspace / "data" / "raw"
    return packaged if packaged.is_dir() else workspace / "DATA"


def load_nagano(workspace: Path, canonical_dir: Path) -> None:
    name = "Nagano_2017_scHi-C_G1"
    qc_path = workspace / "downloads" / "nagano" / "GSE94489_2i_diploids_features_table.txt.gz"
    qc = pd.read_csv(qc_path, sep="\t", usecols=["cell_nm", "group", "passed_qc"])
    selected = qc[(qc.group == "G1") & (qc.passed_qc == 1)].copy()
    g1 = set(selected.cell_nm.astype(str).str.replace(".", "_", regex=False))
    assert len(g1) == 404

    map_candidates = [
        workspace / "analysis" / "supplementary_figures" / "cache" / "takei_nagano_fend_maps.npz",
        ROOT / "data" / "processed" / "supplementary_figures" / "cache" / "takei_nagano_fend_maps.npz",
    ]
    map_path = next((p for p in map_candidates if p.is_file()), None)
    if map_path is None:
        raise FileNotFoundError("Verified whole-genome Nagano fend map is missing")
    with np.load(map_path) as archive:
        mm10 = archive["mm10"].astype(np.int64)
    assert mm10.shape == (12_830_332,)

    fends_path = workspace / "downloads" / "nagano" / "GATC.fends"
    fends = pd.read_csv(fends_path, sep="\t", usecols=["fend", "chr"], dtype={"chr": str})
    chrom_code = {str(i): i for i in range(1, 20)} | {"X": 20}
    fend_chrom = np.full(len(mm10), -1, dtype=np.int8)
    fend_chrom[fends.fend.to_numpy(np.int64)] = fends.chr.map(chrom_code).fillna(-1).to_numpy(np.int8)
    valid = (mm10 >= 0) & (fend_chrom == 6)
    fend_bin = np.full(len(mm10), -1, dtype=np.int16)
    positions = mm10[valid]
    idx = np.searchsorted(GRID_START, positions, side="right") - 1
    in_grid = (idx >= 0) & (idx < N_BINS)
    in_grid[in_grid] &= positions[in_grid] < GRID_END[idx[in_grid]]
    mapped_ids = np.flatnonzero(valid)
    fend_bin[mapped_ids[in_grid]] = idx[in_grid]
    assert (fend_chrom[fend_bin >= 0] == 6).all()

    matrices: list[np.ndarray] = []
    cells: list[str] = []
    archives: list[str] = []
    for path in sorted((raw_root(workspace) / "nagano_schic_archives").glob("*.tar.gz")):
        archive = path.name.replace("schic_hyb_", "").replace("_adj_files.tar.gz", "")
        count = 0
        with tarfile.open(path, "r|gz") as tar:
            for member in tar:
                if not member.isreg():
                    continue
                cell = member.name.split("/")[0]
                if cell.replace(".", "_") not in g1:
                    continue
                frame = pd.read_csv(io.BytesIO(tar.extractfile(member).read()), sep="\t")
                f1, f2 = frame.fend1.to_numpy(np.int64), frame.fend2.to_numpy(np.int64)
                weights = frame["count"].to_numpy(np.int64)
                valid_ids = ((f1 >= 0) & (f2 >= 0) & (f1 < len(fend_bin)) &
                             (f2 < len(fend_bin)) & (weights > 0))
                f1, f2, weights = f1[valid_ids], f2[valid_ids], weights[valid_ids]
                matrices.append(matrix_from_pairs(fend_bin[f1], fend_bin[f2], weights))
                cells.append(cell)
                archives.append(archive)
                count += 1
        print(f"Nagano {archive}: {count} G1 cells", flush=True)
    order = np.argsort(np.asarray(cells), kind="stable")
    matrices_array = np.stack(matrices)[order]
    cells_array = np.asarray(cells)[order]
    archives_array = np.asarray(archives)[order]
    canonical = pd.read_csv(canonical_dir / "murphy_jensen_nagano_hic_per_cell.csv.gz")
    canonical = canonical[(canonical.region_key == "Murphy") & (canonical.min_count == 1) &
                          (canonical.contact_class == "all")].copy()
    canonical = canonical[canonical.cell.astype(str).str.replace(".", "_", regex=False).isin(g1)]
    validation = validate_against_canonical(name, matrices_array, cells_array, canonical)
    save_cache(name, matrices_array, cells_array, archives_array, canonical, validation, map_path)


def load_li(workspace: Path, canonical_dir: Path) -> None:
    import pyarrow.parquet as pq

    name = "Li_2023_scNanoHi-C_direct"
    columns = ["read_name", "contact_is_direct", "align1_chrom", "align1_start", "align1_end",
               "align2_chrom", "align2_start", "align2_end", "align1_align_idx", "align2_align_idx"]
    matrices: list[np.ndarray] = []
    cells: list[str] = []
    archives: list[str] = []
    for path in sorted((raw_root(workspace) / "scnano_schic_archives").glob("*.tar.gz")):
        archive = path.name.split("_mESC")[0]
        count = 0
        with tarfile.open(path, "r|gz") as tar:
            for member in tar:
                if not member.isreg() or not member.name.endswith(".parquet"):
                    continue
                cell = Path(member.name).name.split("_mm10")[0]
                frame = pq.read_table(io.BytesIO(tar.extractfile(member).read()), columns=columns).to_pandas()
                a = np.minimum(frame.align1_align_idx.to_numpy(), frame.align2_align_idx.to_numpy())
                b = np.maximum(frame.align1_align_idx.to_numpy(), frame.align2_align_idx.to_numpy())
                frame = frame.assign(_a=a, _b=b).drop_duplicates(["read_name", "_a", "_b"])
                frame = frame[frame.contact_is_direct.to_numpy(bool)]
                p1 = (frame.align1_start.to_numpy(np.int64) + frame.align1_end.to_numpy(np.int64)) // 2
                p2 = (frame.align2_start.to_numpy(np.int64) + frame.align2_end.to_numpy(np.int64)) // 2
                b1 = assign_grid(frame.align1_chrom, p1)
                b2 = assign_grid(frame.align2_chrom, p2)
                matrices.append(matrix_from_pairs(b1, b2, np.ones(len(frame), dtype=np.int64)))
                cells.append(cell)
                archives.append(archive)
                count += 1
        print(f"Li {archive}: {count} cells", flush=True)
    order = np.argsort(np.asarray(cells), kind="stable")
    matrices_array = np.stack(matrices)[order]
    cells_array = np.asarray(cells)[order]
    archives_array = np.asarray(archives)[order]
    canonical = pd.read_csv(canonical_dir / "murphy_jensen_scnano_hic_per_cell.csv.gz")
    canonical = canonical[(canonical.region_key == "Murphy") & (canonical.min_count == 1) &
                          (canonical.contact_class == "direct_only")].copy()
    validation = validate_against_canonical(name, matrices_array, cells_array, canonical)
    save_cache(name, matrices_array, cells_array, archives_array, canonical, validation, None)


def load_lee(workspace: Path, canonical_dir: Path) -> None:
    name = "Lee_2023_scHi-C"
    candidates = [
        workspace / "final_analysis" / "schic" / "mouse_lee2023_1kb_mm10",
        ROOT / "data" / "processed" / "schic" / "mouse_lee2023_1kb_mm10",
        ROOT / "data" / "processed" / "mouse_lee2023_1kb_mm10",
    ]
    directory = next((path for path in candidates if path.is_dir()), None)
    if directory is None:
        raise FileNotFoundError("Canonical Lee 1-kb processed contacts are missing")
    bins = pd.read_csv(directory / "bins.csv.gz", usecols=["bin_id", "chrom", "start", "end"])
    subset = bins[bins.chrom.eq("chr6")].copy()
    midpoint = (subset.start.to_numpy(np.int64) + subset.end.to_numpy(np.int64) - 1) // 2
    index = np.searchsorted(GRID_START, midpoint, side="right") - 1
    valid = (index >= 0) & (index < N_BINS)
    valid[valid] &= midpoint[valid] < GRID_END[index[valid]]
    subset = subset.loc[valid]
    index = index[valid]
    n_global = int(bins.bin_id.max()) + 1
    local = np.full(n_global, -1, dtype=np.int32)
    local[subset.bin_id.to_numpy(np.int64)] = index
    assert len(set(index)) == N_BINS

    cell_table = pd.read_csv(directory / "cells.csv")
    cell_table = cell_table[cell_table.group.eq("ESC")]
    matrices: list[np.ndarray] = []
    cells: list[str] = []
    for cell in cell_table.itertuples(index=False):
        output_path = Path(str(cell.output_path).replace("\\", "/"))
        candidates = [workspace / output_path, ROOT / output_path, directory / "cells" / output_path.name]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Missing processed Lee contacts for {cell.cell_id}: {output_path}")
        with np.load(path, allow_pickle=False) as contacts:
            a, b, count = contacts["bin1"], contacts["bin2"], contacts["count"]
        b1, b2 = local[a], local[b]
        matrices.append(matrix_from_pairs(b1, b2, count))
        cells.append(str(cell.cell_id))
    order = np.argsort(np.asarray(cells), kind="stable")
    matrices_array = np.stack(matrices)[order]
    cells_array = np.asarray(cells)[order]
    archives_array = np.repeat("GSE210585_ESC_1kb_midpoint", len(cells_array))
    canonical = pd.read_csv(canonical_dir / "lee2023_esc_hic_per_cell.csv.gz")
    canonical = canonical[(canonical.region_key == "Murphy") & (canonical.min_count == 1) &
                          (canonical.contact_class == "all")].copy()
    validation = validate_against_canonical(name, matrices_array, cells_array, canonical)
    save_cache(name, matrices_array, cells_array, archives_array, canonical, validation, None)


def save_cache(
    name: str, matrices: np.ndarray, cells: np.ndarray, archives: np.ndarray,
    canonical: pd.DataFrame, validation: pd.DataFrame, mapping_path: Path | None,
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    depths = np.triu(matrices, k=1).sum(axis=(1, 2)).astype(np.int64)
    canonical_depth = canonical.set_index("cell").regional_depth.reindex(cells.astype(str)).to_numpy(np.int64)
    np.savez_compressed(
        OUT / f"{name}_matrices.npz", matrices=matrices.astype(np.int32), cells=cells,
        archives=archives, native_offdiagonal_valid_pairs=depths,
        canonical_regional_depth_including_diagonal=canonical_depth,
    )
    metadata = {
        "dataset": name,
        "n_cells": int(len(cells)),
        "n_bins": N_BINS,
        "region": "chr6:52,090,000-52,350,001 (mm10; 52 measured 5-kb loci)",
        "depth_definition": "unique off-diagonal valid read pairs after within-region mapping",
        "native_offdiagonal_depth_min_median_max": [int(depths.min()), float(np.median(depths)), int(depths.max())],
        "n_cells_at_target_depth": int((depths >= TARGET_DEPTH).sum()),
        "target_depth": TARGET_DEPTH,
        "native_graph_count_regression": "exact for every cell: edges, connected triples, closed triples",
        "mapping_source": (
            "native mm10" if mapping_path is None
            else mapping_path.resolve().relative_to(ROOT).as_posix()
            if mapping_path.resolve().is_relative_to(ROOT)
            else f"external workflow input: {mapping_path.name}"
        ),
        "canonical_regional_depth_note": "Canonical regional_depth also includes same-bin pairs; it is metadata, not the downsampling denominator.",
    }
    (OUT / f"{name}_cache_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    validation.to_csv(OUT / f"{name}_native_regression.csv", index=False)
    print(json.dumps(metadata, indent=2), flush=True)


def prepare_fish(workspace: Path, canonical_dir: Path) -> None:
    candidates = [canonical_dir / "murphy_fish_per_trace.csv.gz", ROOT / "data" / "processed" / "murphy_fish_per_trace.csv.gz"]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError("murphy_fish_per_trace.csv.gz is missing")
    frame = pd.read_csv(path)
    radii = np.array(sorted(frame.radius_nm.unique()), dtype=float)
    arrays: dict[str, np.ndarray] = {"radii_nm": radii}
    for accession, group in frame.groupby("accession", sort=True):
        trace_ids = np.sort(group.trace_id.unique())
        trace_index = {trace_id: i for i, trace_id in enumerate(trace_ids)}
        radius_index = {radius: i for i, radius in enumerate(radii)}
        shape = (len(trace_ids), len(radii))
        edges = np.zeros(shape, dtype=np.int32)
        connected = np.zeros(shape, dtype=np.int32)
        closed = np.zeros(shape, dtype=np.int32)
        possible = np.zeros(len(trace_ids), dtype=np.int32)
        for row in group.itertuples(index=False):
            i, k = trace_index[row.trace_id], radius_index[row.radius_nm]
            edges[i, k] = row.edges
            connected[i, k] = row.closed_triples + row.open_triples
            closed[i, k] = row.closed_triples
            possible[i] = row.eligible_pairs
        prefix = f"accession_{accession}"
        arrays[prefix + "_trace_ids"] = trace_ids.astype(str)
        arrays[prefix + "_edges"] = edges
        arrays[prefix + "_connected"] = connected
        arrays[prefix + "_closed"] = closed
        arrays[prefix + "_possible"] = possible
        print(f"FISH {accession}: {len(trace_ids)} traces", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "murphy_fish_count_tables.npz", **arrays)
    print("Saved", OUT / "murphy_fish_count_tables.npz", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_workspace = ROOT if (ROOT / "data" / "raw").is_dir() else ROOT.parents[1]
    parser.add_argument("--workspace-root", type=Path, default=default_workspace)
    parser.add_argument("--canonical-dir", type=Path)
    parser.add_argument("--steps", nargs="+", choices=["fish", *DATASETS], default=["fish", *DATASETS])
    args = parser.parse_args()
    workspace = args.workspace_root.resolve()
    if args.canonical_dir:
        canonical_dir = args.canonical_dir
    elif (ROOT / "data" / "processed" / "murphy_fish_per_trace.csv.gz").is_file():
        canonical_dir = ROOT / "data" / "processed"
    else:
        canonical_dir = workspace / "analysis_output" / "data" / "processed"
    if "fish" in args.steps:
        prepare_fish(workspace, canonical_dir.resolve())
    for name in DATASETS:
        if name not in args.steps:
            continue
        if name.startswith("Nagano"):
            load_nagano(workspace, canonical_dir.resolve())
        elif name.startswith("Li_"):
            load_li(workspace, canonical_dir.resolve())
        else:
            load_lee(workspace, canonical_dir.resolve())


if __name__ == "__main__":
    main()
