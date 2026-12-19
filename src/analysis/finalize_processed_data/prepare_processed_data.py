"""Prepare uniform, non-binarized project data without modifying source files.

FISH outputs are pickle dictionaries containing dense trace x locus x XYZ arrays
in nm. Every trace is restored to the full documented/observed locus grid and
missing localizations remain NaN. scHi-C outputs are per-cell compressed NPZ
files containing nonzero upper-triangle integer bin pairs and raw counts.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import pickle
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "data" / "processed"
FISH_OUT = OUT / "fish"
SCHIC_OUT = OUT / "schic"
sys.path.insert(0, str(ROOT / "src" / "analysis"))
from fish_core import load_fof_ct  # noqa: E402

SCHEMA_VERSION = "transitivity-processed-v1"
UNIT_NOTE = (
    "Declared micron conflicts with the established nanometre-scale ChrTracer "
    "representation; source XYZ is explicitly treated as nm with factor 1."
)


def log(*args: Any) -> None:
    print(*args, flush=True)


def safe(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")
    return text or "unknown"


def relative(path: str | Path) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=json_default) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def save_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def save_npz(path: Path, bin1: np.ndarray, bin2: np.ndarray, count: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    # np.savez_compressed appends .npz if the suffix is not exactly .npz.
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            bin1=np.asarray(bin1, dtype=np.int32),
            bin2=np.asarray(bin2, dtype=np.int32),
            count=np.asarray(count, dtype=np.int64),
        )
    os.replace(temporary, path)


def aggregate_pairs(
    bin1: np.ndarray,
    bin2: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate to sorted, unique, nonzero upper-triangle integer contacts."""
    a = np.asarray(bin1, dtype=np.int64)
    b = np.asarray(bin2, dtype=np.int64)
    if a.shape != b.shape:
        raise ValueError("bin1/bin2 shape mismatch")
    if weights is None:
        weights = np.ones(len(a), dtype=np.int64)
    w = np.asarray(weights, dtype=np.int64)
    valid = (a >= 0) & (b >= 0) & (w > 0)
    a, b, w = a[valid], b[valid], w[valid]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    if not len(lo):
        empty_i = np.array([], dtype=np.int32)
        return empty_i, empty_i.copy(), np.array([], dtype=np.int64)
    # All project genomes have fewer than four million 1-kb bins; int64 keys
    # remain exact and avoid dependence on a dataset-specific bin count.
    key = lo * 10_000_000 + hi
    order = np.argsort(key, kind="stable")
    key, w = key[order], w[order]
    unique, starts = np.unique(key, return_index=True)
    sums = np.add.reduceat(w, starts)
    keep = sums > 0
    unique, sums = unique[keep], sums[keep]
    return (
        (unique // 10_000_000).astype(np.int32),
        (unique % 10_000_000).astype(np.int32),
        sums.astype(np.int64),
    )


def fixed_bins(chromsizes: Iterable[tuple[str, int]], bin_size: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    bin_id = 0
    for chrom, length in chromsizes:
        length = int(length)
        for start in range(0, length, bin_size):
            rows.append(
                {
                    "bin_id": bin_id,
                    "chrom": str(chrom),
                    "start": start,
                    "end": min(start + bin_size, length),
                }
            )
            bin_id += 1
    return pd.DataFrame(rows)


def save_schic_metadata(
    directory: Path,
    metadata: dict[str, Any],
    bins: pd.DataFrame,
    cells: pd.DataFrame,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    bins.to_csv(directory / "bins.csv.gz", index=False, compression="gzip")
    cells.to_csv(directory / "cells.csv", index=False)
    enriched = dict(metadata)
    enriched.update(
        schema_version=SCHEMA_VERSION,
        array_schema={
            "bin1": "int32 global bin ID, upper-triangle bin1 <= bin2",
            "bin2": "int32 global bin ID",
            "count": "int64 nonzero aggregated raw contact count; never binarized",
        },
        n_bins=len(bins),
        n_cells=len(cells),
        total_nonzero_bin_pairs=int(cells.nonzero_bin_pairs.sum()) if len(cells) else 0,
        total_contact_count=int(cells.output_count_sum.sum()) if len(cells) else 0,
    )
    write_json(directory / "metadata.json", enriched)


def make_fish_payload(
    coordinates: np.ndarray,
    trace_ids: Iterable[Any],
    cell_ids: Iterable[Any],
    loci: pd.DataFrame,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    coords = np.asarray(coordinates, dtype=np.float64)
    if coords.ndim != 3 or coords.shape[2] != 3:
        raise ValueError(f"Invalid FISH coordinate shape: {coords.shape}")
    trace_ids = np.asarray([str(x) for x in trace_ids], dtype=str)
    cell_ids = np.asarray([str(x) for x in cell_ids], dtype=str)
    if len(trace_ids) != len(coords) or len(cell_ids) != len(coords):
        raise ValueError("Trace metadata and coordinate dimensions differ")
    if len(loci) != coords.shape[1]:
        raise ValueError("Locus table and coordinate dimensions differ")
    detected = np.isfinite(coords).all(axis=2)
    trace_metadata = pd.DataFrame(
        {
            "trace_id": trace_ids,
            "cell_id": cell_ids,
            "n_detected_loci": detected.sum(axis=1).astype(np.int32),
            "n_missing_loci": (coords.shape[1] - detected.sum(axis=1)).astype(np.int32),
        }
    )
    payload_metadata = dict(metadata)
    payload_metadata.update(
        schema_version=SCHEMA_VERSION,
        modality="FISH",
        coordinate_unit="nm",
        coordinate_order=["x", "y", "z"],
        array_shape=list(coords.shape),
        missing_policy=(
            "Full locus grid is retained for every trace; absent or nonfinite "
            "localizations remain NaN; no imputation or trace-level filtering"
        ),
        n_traces=len(trace_ids),
        n_loci=len(loci),
        n_detected_loci=int(detected.sum()),
        n_missing_loci=int(detected.size - detected.sum()),
    )
    return {
        "coordinates_nm": coords,
        "trace_ids": trace_ids,
        "cell_ids": cell_ids,
        "loci": loci.reset_index(drop=True),
        "trace_metadata": trace_metadata,
        "metadata": payload_metadata,
    }


def fish_manifest_row(dataset_id: str, path: Path, payload: dict[str, Any], source: Path) -> dict[str, Any]:
    meta = payload["metadata"]
    return {
        "dataset_id": dataset_id,
        "organism": meta["organism"],
        "study": meta["study"],
        "condition": meta.get("condition", ""),
        "assembly": meta["assembly"],
        "chrom": meta.get("chrom", ""),
        "source_path": relative(source),
        "output_path": relative(path),
        "n_traces": meta["n_traces"],
        "n_loci": meta["n_loci"],
        "n_detected_loci": meta["n_detected_loci"],
        "n_missing_loci": meta["n_missing_loci"],
        "coordinate_unit": "nm",
        "source_sha256": sha256(source),
    }


def pack_long_fish(
    frame: pd.DataFrame,
    loci: pd.DataFrame,
    trace_column: str = "Trace_ID",
    cell_column: str = "Cell_ID",
    locus_columns: tuple[str, str, str] = ("Chrom", "Chrom_Start", "Chrom_End"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a long table on a complete locus grid without dropping traces."""
    work = frame.copy()
    work[trace_column] = work[trace_column].astype(str)
    if cell_column not in work:
        work[cell_column] = work[trace_column]
    work[cell_column] = work[cell_column].fillna("").astype(str)
    key_columns = list(locus_columns)
    locus_keys = loci[key_columns].copy()
    locus_keys["locus_index"] = np.arange(len(loci), dtype=np.int32)
    work = work.merge(locus_keys, on=key_columns, how="left", validate="many_to_one")
    if work.locus_index.isna().any():
        bad = work.loc[work.locus_index.isna(), key_columns].drop_duplicates()
        raise ValueError(f"Observed loci absent from target grid:\n{bad.head()}")
    work = work.sort_index().drop_duplicates([trace_column, "locus_index"], keep="first")
    trace_ids = pd.unique(work[trace_column])
    trace_lookup = {value: index for index, value in enumerate(trace_ids)}
    coords = np.full((len(trace_ids), len(loci), 3), np.nan, dtype=np.float64)
    ti = work[trace_column].map(trace_lookup).to_numpy(dtype=np.int64)
    li = work.locus_index.to_numpy(dtype=np.int64)
    coords[ti, li, :] = work[["X", "Y", "Z"]].to_numpy(dtype=np.float64)
    cells = work.groupby(trace_column, sort=False)[cell_column].first().reindex(trace_ids).to_numpy(dtype=str)
    return coords, trace_ids.astype(str), cells


def orca_configuration(path: Path) -> tuple[str, int, int, int, int]:
    if "_10kb_" in path.name:
        return "A_700kb_10kb", 70, 12_200_000, 12_900_000, 10_000
    if "_2kb_" in path.name:
        return "B_130kb_2kb", 52, 12_634_000, 12_765_000, 2_000
    raise ValueError(path)


def process_orca(path: Path) -> tuple[Path, dict[str, Any]]:
    region, n_loci, region_start, region_end, resolution = orca_configuration(path)
    columns = ["x", "y", "z", "h", "read", "dataType", "fov", "s"]
    frame = pd.read_csv(path, usecols=columns)
    frame = frame[frame.dataType.eq("H")].copy()
    frame = frame.sort_values("h", ascending=False).drop_duplicates(["fov", "s", "read"])
    frame["Trace_ID"] = "fov" + frame.fov.astype(str) + "_s" + frame.s.astype(str)
    frame["Cell_ID"] = frame.Trace_ID
    frame = frame.rename(columns={"x": "X", "y": "Y", "z": "Z", "read": "source_locus_id"})
    edges = np.linspace(region_start, region_end, n_loci + 1)
    loci = pd.DataFrame(
        {
            "locus_index": np.arange(n_loci, dtype=np.int32),
            "Chrom": "chr3R",
            "Chrom_Start": np.rint(edges[:-1]).astype(np.int64),
            "Chrom_End": np.rint(edges[1:]).astype(np.int64),
            "source_locus_id": np.arange(1, n_loci + 1, dtype=np.int32),
        }
    )
    coords, traces, cells = pack_long_fish(
        frame,
        loci,
        locus_columns=("source_locus_id",),
    )
    replicate = path.stem.rsplit("rpt", 1)[-1]
    metadata = {
        "organism": "Drosophila melanogaster",
        "study": "Mateo et al. 2019 BX-C ORCA",
        "condition": f"WT replicate {replicate}",
        "assembly": "dm3",
        "chrom": "chr3R",
        "region": region,
        "region_start_bp": region_start,
        "region_end_bp": region_end,
        "nominal_resolution_bp": resolution,
        "source_format": "ORCA text table",
        "source_processing": "dataType=H; highest-h duplicate resolution per fov/s/read",
        "locus_grid_note": (
            "70 exact 10-kb segments" if n_loci == 70 else
            "52 equally spaced segments over the documented 131-kb interval; "
            "the source table supplies read IDs but no genomic coordinate column"
        ),
    }
    dataset_id = f"drosophila_orca_{path.stem.replace('ORCA_', '').lower()}"
    payload = make_fish_payload(coords, traces, cells, loci, metadata)
    output = FISH_OUT / "drosophila" / f"{dataset_id}.pkl"
    save_pickle(output, payload)
    return output, fish_manifest_row(dataset_id, output, payload, path)


def target_design_loci(chrom: str, n_loci: int, start: int, end: int) -> pd.DataFrame:
    segment_length = 30_000
    step = (end - start - segment_length) / (n_loci - 1)
    starts = np.rint(start + np.arange(n_loci) * step).astype(np.int64)
    return pd.DataFrame(
        {
            "locus_index": np.arange(n_loci, dtype=np.int32),
            "Chrom": chrom,
            "Chrom_Start": starts,
            "Chrom_End": starts + segment_length,
            "source_locus_id": np.arange(1, n_loci + 1, dtype=np.int32),
        }
    )


def fof_configurations() -> list[dict[str, Any]]:
    data = ROOT / "data" / "raw" / "fish"
    configs: list[dict[str, Any]] = []
    meta = pd.read_csv(data / "hafner_metadata.tsv", sep="\t", dtype=str)
    core = meta[meta["File Type"].eq("FOF-CT - DNA-spot/trace core")]
    for _, row in core.iterrows():
        values = row.to_dict()
        accession = values["File Accession"]
        biosource = values["Biosource"]
        genotype = "WT" if biosource == "ES-E14TG2a" else ("RAD21-AID" if "Rad21" in biosource else "CTCF-AID")
        treatment = "untreated" if genotype == "WT" else ("Aux+" if "+ auxin" in values["Condition"] else "Aux-")
        configs.append(
            dict(
                path=data / "Hafner_2023" / "30kb" / f"{accession}.csv",
                dataset="Hafner_2023_30kb",
                accession=accession,
                condition=f"{genotype}_{treatment}",
                bio_rep=values["Bio Rep No"],
                tech_rep=values["Tech Rep No"],
                source_unit="nm",
                unit_note=UNIT_NOTE,
            )
        )
    for scale, accession in [(1_000_000, "4DNFI9ZO5APA"), (5_000_000, "4DNFIXXYIVOB")]:
        configs.append(
            dict(
                path=data / "Hafner_2023" / f"{scale // 1_000_000}Mb" / f"{accession}.csv",
                dataset=f"Hafner_2023_WT_{scale // 1_000_000}Mb",
                accession=accession,
                condition="WT_untreated",
                source_unit="nm",
                unit_note=UNIT_NOTE,
            )
        )
    for accession in ["4DNFI2RCYFJU", "4DNFI9KE6AII"]:
        configs.append(
            dict(
                path=data / "Huang_2021" / f"{accession}.csv",
                dataset="Huang_2021_engineered_Sox2",
                accession=accession,
                condition="engineered_Sox2",
                source_unit="nm",
                unit_note="Declared nm; no conversion required",
            )
        )
    configs.append(
        dict(
            path=data / "Jensen_2025" / "4DNFI91MVR51.csv",
            dataset="Jensen_2025_CARGO_VPR",
            accession="4DNFI91MVR51",
            condition="CARGO-VPR_activated",
            source_unit="nm",
            unit_note=UNIT_NOTE,
        )
    )
    for accession in ["4DNFIKV75N54", "4DNFI7XAFWPA"]:
        configs.append(
            dict(
                path=data / f"{accession}.csv",
                dataset="Murphy_2024_HoxA",
                accession=accession,
                condition="biological_replicate_" + ("1" if accession == "4DNFIKV75N54" else "2"),
                source_unit="nm",
                unit_note=UNIT_NOTE,
            )
        )
    return configs


def process_fof(config: dict[str, Any]) -> list[tuple[Path, dict[str, Any]]]:
    path = config["path"]
    table = load_fof_ct(path, source_unit=config["source_unit"], unit_note=config["unit_note"])
    outputs: list[tuple[Path, dict[str, Any]]] = []
    for chrom in sorted(table.frame.Chrom.unique()):
        frame = table.frame[table.frame.Chrom.eq(chrom)].copy()
        if config["dataset"] == "Hafner_2023_30kb":
            if chrom == "chr3":
                loci = target_design_loci(chrom, 96, 33_300_001, 36_180_096)
            elif chrom == "chr6":
                loci = target_design_loci(chrom, 76, 50_500_001, 52_780_076)
            else:
                raise ValueError(f"Unexpected Hafner chromosome: {chrom}")
            grid_note = "Documented full Hafner target grid restored before export"
        else:
            observed = (
                frame[["Chrom", "Chrom_Start", "Chrom_End"]]
                .drop_duplicates()
                .sort_values(["Chrom", "Chrom_Start", "Chrom_End"])
                .reset_index(drop=True)
            )
            observed["locus_index"] = np.arange(len(observed), dtype=np.int32)
            observed["source_locus_id"] = np.arange(1, len(observed) + 1, dtype=np.int32)
            loci = observed[["locus_index", "Chrom", "Chrom_Start", "Chrom_End", "source_locus_id"]]
            grid_note = "Union of observed target loci in this source file; per-trace absences restored as NaN"
        coords, traces, cells = pack_long_fish(frame, loci)
        dataset_id = f"mouse_{config['dataset']}_{config['accession']}_{chrom}".lower()
        metadata = {
            "organism": "Mus musculus",
            "study": config["dataset"],
            "condition": config["condition"],
            "accession": config["accession"],
            "bio_rep": config.get("bio_rep", ""),
            "tech_rep": config.get("tech_rep", ""),
            "assembly": "mm10",
            "chrom": chrom,
            "source_format": "FOF-CT DNA-spot/trace core",
            "source_processing": "Declared columns reconciled; first duplicate trace/locus retained",
            "source_unit_used": config["source_unit"],
            "unit_note": config["unit_note"],
            "locus_grid_note": grid_note,
        }
        payload = make_fish_payload(coords, traces, cells, loci, metadata)
        output = FISH_OUT / "mouse" / config["dataset"] / f"{dataset_id}.pkl"
        save_pickle(output, payload)
        outputs.append((output, fish_manifest_row(dataset_id, output, payload, path)))
    return outputs


def process_takei() -> list[tuple[Path, dict[str, Any]]]:
    data = ROOT / "data" / "raw" / "fish" / "takei_2021"
    annotation = pd.read_excel(data / "41586_2020_3126_MOESM2_ESM.xlsx", sheet_name="25kb_loci")
    annotation["chromID"] = annotation["Chrom ID"].astype(int)
    annotation["pos"] = (annotation["Region ID"].astype(int) - 1) % 60 + 1
    annotation = annotation[["chromID", "pos", "Name", "Chrom", "Start", "End"]]
    if len(annotation) != 1200 or not annotation.groupby("chromID").size().eq(60).all():
        raise ValueError("Unexpected Takei target annotation")
    outputs: list[tuple[Path, dict[str, Any]]] = []
    for rep in (1, 2):
        source = data / f"DNAseqFISH+25kbloci-E14-replicate{rep}.csv"
        frame = pd.read_csv(source)
        frame = frame[frame.labelID.isin([0, 1])].copy()
        frame = frame.rename(columns={"regionID (hyb1-60)": "pos"})
        frame["chromID"] = frame.chromID.astype(int)
        frame["pos"] = frame.pos.astype(int)
        frame["X"] = frame.x * 103.0
        frame["Y"] = frame.y * 103.0
        frame["Z"] = frame.z * 250.0
        frame["Trace_ID"] = (
            "rep" + frame.rep.astype(str) if "rep" in frame else "rep" + str(rep)
        )
        # Construct explicitly to avoid relying on a source replicate column.
        frame["Trace_ID"] = (
            f"rep{rep}.fov" + frame.fov.astype(str) + ".cell" + frame.cellID.astype(str)
            + ".hap" + frame.labelID.astype(str)
        )
        frame["Cell_ID"] = frame.fov.astype(str) + "_" + frame.cellID.astype(str)
        frame = frame.sort_values("dot_intensity", ascending=False).drop_duplicates(
            ["Trace_ID", "chromID", "pos"], keep="first"
        )
        for roi, group in frame.groupby("chromID", sort=True):
            target = annotation[annotation.chromID.eq(roi)].sort_values("pos").copy()
            loci = pd.DataFrame(
                {
                    "locus_index": np.arange(60, dtype=np.int32),
                    "Chrom": target.Chrom.to_numpy(),
                    "Chrom_Start": target.Start.to_numpy(np.int64),
                    "Chrom_End": target.End.to_numpy(np.int64),
                    "source_locus_id": target.pos.to_numpy(np.int32),
                    "target_name": target.Name.to_numpy(),
                }
            )
            group = group.rename(columns={"pos": "source_locus_id"})
            coords, traces, cells = pack_long_fish(
                group,
                loci,
                locus_columns=("source_locus_id",),
            )
            chrom = str(loci.Chrom.iloc[0])
            dataset_id = f"mouse_takei_2021_25kb_rep{rep}_roi{int(roi):02d}"
            metadata = {
                "organism": "Mus musculus",
                "study": "Takei et al. 2021 DNA seqFISH+",
                "condition": f"un-imputed replicate {rep}; ROI {int(roi)}",
                "assembly": "mm10",
                "chrom": chrom,
                "roi": int(roi),
                "replicate": rep,
                "source_format": "DNA seqFISH+ processed observed localizations",
                "source_processing": (
                    "labelID 0/1 haplotypes; strongest dot_intensity per trace/locus; "
                    "x,y * 103 nm and z * 250 nm; full 60-locus annotation restored"
                ),
                "locus_grid_note": "60 annotated loci per ROI; no SnapFISH-IMPUTE coordinates",
            }
            payload = make_fish_payload(coords, traces, cells, loci, metadata)
            output = FISH_OUT / "mouse" / "Takei_2021_25kb" / f"{dataset_id}.pkl"
            save_pickle(output, payload)
            outputs.append((output, fish_manifest_row(dataset_id, output, payload, source)))
            log("Takei", rep, roi, len(traces))
    return outputs


def process_bintu(path: Path) -> tuple[Path, dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        description = handle.readline().strip()
    match = re.search(r"region\s+(chr\w+):([0-9.]+)Mb-([0-9.]+)Mb", description)
    if not match:
        raise ValueError(f"Cannot parse Bintu region: {description}")
    chrom, start_mb = match.group(1), float(match.group(2))
    frame = pd.read_csv(path, skiprows=1)
    frame.columns = [column.strip() for column in frame.columns]
    required = {"Chromosome index", "Segment index", "Z", "X", "Y"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Unexpected Bintu columns in {path}")
    frame["Trace_ID"] = frame["Chromosome index"].astype(str)
    frame["Cell_ID"] = frame.Trace_ID
    frame = frame.rename(columns={"Segment index": "source_locus_id"})
    n_loci = int(frame.source_locus_id.max())
    expected = 65 if "28-30Mb" in path.name else 83
    if n_loci != expected:
        raise ValueError(f"Unexpected Bintu locus count for {path}: {n_loci} != {expected}")
    start = int(round(start_mb * 1_000_000))
    starts = start + (np.arange(n_loci, dtype=np.int64) * 30_000)
    loci = pd.DataFrame(
        {
            "locus_index": np.arange(n_loci, dtype=np.int32),
            "Chrom": chrom,
            "Chrom_Start": starts,
            "Chrom_End": starts + 30_000,
            "source_locus_id": np.arange(1, n_loci + 1, dtype=np.int32),
        }
    )
    for column in ["X", "Y", "Z"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    coords, traces, cells = pack_long_fish(
        frame,
        loci,
        locus_columns=("source_locus_id",),
    )
    treatment = "6h_auxin" if ("6h auxin" in path.name or "6h_auxin" in path.name) else "untreated"
    region = "chr21_28_30Mb" if "28-30Mb" in path.name else "chr21_34_37Mb"
    dataset_id = f"human_bintu_2018_hct116_{region}_{treatment}".lower()
    metadata = {
        "organism": "Homo sapiens",
        "study": "Bintu et al. 2018 ChromatinImaging",
        "condition": treatment,
        "cell_line": "HCT116 RAD21-AID",
        "assembly": "hg38 nominal analysis grid",
        "chrom": chrom,
        "region": region,
        "source_format": "Bintu segment-center CSV",
        "source_processing": "All chromosome traces and all 30-kb segments retained; NaN dim spots preserved",
        "source_description": description,
        "locus_grid_note": (
            "Nominal 30-kb grid from the source header, matching the existing project analysis. "
            "Repository README reports exact probe-span coordinates separately; no liftOver is applied."
        ),
        "pickle_note": (
            "The public Bintu Data directory distributes these processed traces as CSV, not trace pickles. "
            "This standardized deliverable is intentionally saved as a pickle file."
        ),
    }
    payload = make_fish_payload(coords, traces, cells, loci, metadata)
    output = FISH_OUT / "human_bintu" / f"{dataset_id}.pkl"
    save_pickle(output, payload)
    return output, fish_manifest_row(dataset_id, output, payload, path)


def run_fish() -> None:
    started = time.time()
    FISH_OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for path in sorted((ROOT / "data" / "raw" / "fish").glob("ORCA_WT_*.txt")):
        output, row = process_orca(path)
        rows.append(row)
        log("FISH ORCA", output.name, row["n_traces"], row["n_loci"])
    configs = fof_configurations()
    for index, config in enumerate(configs, 1):
        for output, row in process_fof(config):
            rows.append(row)
            log("FISH FOF", index, len(configs), output.name, row["n_traces"], row["n_loci"])
    rows.extend(row for _, row in process_takei())
    for path in sorted((ROOT / "data" / "raw" / "fish").glob("HCT116_*.csv")):
        output, row = process_bintu(path)
        rows.append(row)
        log("FISH Bintu", output.name, row["n_traces"], row["n_loci"])
    manifest = pd.DataFrame(rows).sort_values("dataset_id").reset_index(drop=True)
    manifest.to_csv(FISH_OUT / "manifest.csv", index=False)
    write_json(
        FISH_OUT / "metadata.json",
        {
            "schema_version": SCHEMA_VERSION,
            "format": "One pickle dictionary per source file and chromosome/ROI",
            "arrays": {
                "coordinates_nm": "float64 [n_traces, n_loci, 3], XYZ in nm; NaN preserved",
                "trace_ids": "Unicode [n_traces]",
                "cell_ids": "Unicode [n_traces]",
            },
            "tables": ["loci", "trace_metadata", "metadata"],
            "n_output_files": len(manifest),
            "n_fish_datasets": int(manifest.dataset_id.nunique()),
            "n_traces": int(manifest.n_traces.sum()),
            "n_missing_loci": int(manifest.n_missing_loci.sum()),
            "runtime_seconds": time.time() - started,
        },
    )
    log("FISH complete", len(manifest), "files", int(manifest.n_traces.sum()), "traces")


def read_mm10_chromsizes() -> list[tuple[str, int]]:
    path = ROOT / "data" / "raw" / "E14_mine" / "WT.mm10.mapq_30.1000.mcool"
    with h5py.File(path, "r") as handle:
        group = handle["resolutions/1000"]
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in group["chroms/name"][:]]
        lengths = group["chroms/length"][:].astype(np.int64)
    return list(zip(names, lengths))


def read_mm9_chromsizes() -> list[tuple[str, int]]:
    metadata = json.loads(
        (ROOT / "data" / "processed" / "hic_validation" / "mm9_GATC_fends_reconstruction.json").read_text()
    )
    # The authoritative GATC table and contact archives contain chromosomes 1..19,X,Y.
    return [
        (f"chr{row['chrom']}", int(row["length_bp"]))
        for row in metadata["chromosome_summaries"]
        if row["chrom"] != "M"
    ]


def process_ulyanov() -> None:
    directory = SCHIC_OUT / "drosophila_ulyanov_10kb_dm3"
    paths = sorted((ROOT / "data" / "raw" / "Ulyanov").glob("*.cool"))
    if len(paths) != 20:
        raise ValueError(f"Expected 20 Ulyanov coolers, found {len(paths)}")
    reference_bins: pd.DataFrame | None = None
    rows: list[dict[str, Any]] = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            names = [x.decode() if isinstance(x, bytes) else str(x) for x in handle["chroms/name"][:]]
            chrom = handle["bins/chrom"][:].astype(np.int64)
            start = handle["bins/start"][:].astype(np.int64)
            end = handle["bins/end"][:].astype(np.int64)
            bins = pd.DataFrame(
                {
                    "bin_id": np.arange(len(start), dtype=np.int32),
                    "chrom": np.asarray(names, dtype=str)[chrom],
                    "start": start,
                    "end": end,
                }
            )
            if reference_bins is None:
                reference_bins = bins
            elif not bins.equals(reference_bins):
                raise ValueError(f"Ulyanov bin grid differs in {path}")
            b1 = handle["pixels/bin1_id"][:].astype(np.int64)
            b2 = handle["pixels/bin2_id"][:].astype(np.int64)
            raw_count = handle["pixels/count"][:]
            if not np.isfinite(raw_count).all() or not np.equal(raw_count, np.floor(raw_count)).all():
                raise ValueError(f"Non-integer cooler counts in {path}")
            count = raw_count.astype(np.int64)
        a, b, w = aggregate_pairs(b1, b2, count)
        cell = path.name.split(".")[0]
        output = directory / "cells" / f"{safe(cell)}.npz"
        save_npz(output, a, b, w)
        rows.append(
            {
                "cell_id": cell,
                "source_path": relative(path),
                "output_path": relative(output),
                "source_records": len(raw_count),
                "source_count_sum": int(count.sum()),
                "output_count_sum": int(w.sum()),
                "nonzero_bin_pairs": len(w),
                "qc_pass": 1,
            }
        )
        log("Ulyanov", cell, len(w), int(w.sum()))
    save_schic_metadata(
        directory,
        {
            "dataset_id": directory.name,
            "organism": "Drosophila melanogaster",
            "study": "Ulianov et al. single-cell Hi-C",
            "accession": "GSE131811",
            "assembly": "dm3",
            "bin_size_bp": 10_000,
            "contact_scope": "All source cooler pixels, including cis/trans and diagonal; raw unbalanced counts",
            "source_processing": "No filtering, balancing, thresholding or binarization",
        },
        reference_bins,
        pd.DataFrame(rows),
    )


def load_nagano_fends(chromosomes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Load the validated authoritative fend table into dense ID lookup arrays."""
    chrom_index = {name.removeprefix("chr"): index for index, name in enumerate(chromosomes)}
    max_id = 12_830_331
    fend_chrom = np.full(max_id + 1, 255, dtype=np.uint8)
    fend_coord = np.full(max_id + 1, -1, dtype=np.int32)
    path = ROOT / "downloads" / "nagano" / "GATC.fends"
    with path.open("r", encoding="ascii") as handle:
        header = handle.readline()
        if header.strip() != "fend\tchr\tcoord":
            raise ValueError("Unexpected GATC.fends header")
        for line in handle:
            fend, chrom, coord = line.rstrip("\r\n").split("\t")
            index = int(fend)
            fend_chrom[index] = chrom_index[chrom]
            fend_coord[index] = int(coord)
    expected = np.array([0, 1, 2, 12_830_330, 12_830_331])
    if not (fend_chrom[expected] != 255).all() or not (fend_coord[expected] >= 0).all():
        raise ValueError("Authoritative fend table failed sanity checks")
    return fend_chrom, fend_coord


def export_nagano_annotation(qc: pd.DataFrame) -> None:
    """Package the small processed annotation needed by supplementary analyses."""
    selected = qc[qc.group.notna() & qc.passed_qc.eq(1)].copy()
    annotation = pd.DataFrame({
        "cell": selected.cell_nm.astype(str).str.replace(".", "_", regex=False),
        "cell_cycle": selected.group,
    })
    expected = {"G1": 404, "early-S": 882, "late-S/G2": 649, "post-M": 29, "pre-M": 28}
    assert annotation.cell.is_unique and annotation.cell_cycle.notna().all()
    assert annotation.cell_cycle.value_counts().to_dict() == expected
    OUT.mkdir(parents=True, exist_ok=True)
    annotation.to_csv(OUT / "nagano_cell_cycle_annotation.csv", index=False)
    source = ROOT / "downloads" / "nagano" / "GSE94489_2i_diploids_features_table.txt.gz"
    write_json(OUT / "nagano_cell_cycle_annotation_manifest.json", {
        "schema_version": "nagano-cell-cycle-annotation-v1",
        "source": "downloads/nagano/GSE94489_2i_diploids_features_table.txt.gz",
        "source_sha256": sha256(source),
        "filters": {"group": "not null", "passed_qc": 1},
        "cell_id_normalization": "periods replaced by underscores",
        "rows": len(annotation), "phase_counts": expected,
    })


def process_nagano() -> None:
    directory = SCHIC_OUT / "mouse_nagano_30kb_mm9"
    chromsizes = read_mm9_chromsizes()
    bins = fixed_bins(chromsizes, 30_000)
    chrom_names = [name for name, _ in chromsizes]
    offsets = bins.groupby("chrom", sort=False).bin_id.min().to_dict()
    chrom_to_offset = {name.removeprefix("chr"): int(offsets[name]) for name in chrom_names}
    fend_chrom, fend_coord = load_nagano_fends(chrom_names)
    qc = pd.read_csv(
        ROOT / "downloads" / "nagano" / "GSE94489_2i_diploids_features_table.txt.gz", sep="\t"
    )
    export_nagano_annotation(qc)
    qc_map = dict(zip(qc.cell_nm, qc.passed_qc.astype(int)))
    rows: list[dict[str, Any]] = []
    paths = sorted((ROOT / "data" / "raw" / "nagano_schic_archives").glob("*.tar.gz"))
    if len(paths) != 6:
        raise ValueError(f"Expected six Nagano archives, found {len(paths)}")
    for path in paths:
        archive = path.name.replace("schic_hyb_", "").replace("_adj_files.tar.gz", "")
        count_in_archive = 0
        with tarfile.open(path, "r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                cell = member.name.split("/")[0]
                frame = pd.read_csv(
                    io.BytesIO(tar.extractfile(member).read()),
                    sep="\t",
                    dtype={"fend1": np.int64, "fend2": np.int64, "count": np.int64},
                )
                if list(frame.columns) != ["fend1", "fend2", "count"]:
                    raise ValueError(f"Unexpected Nagano schema in {cell}")
                f1, f2 = frame.fend1.to_numpy(), frame.fend2.to_numpy()
                weights = frame["count"].to_numpy(np.int64)
                valid = (
                    (f1 >= 0) & (f2 >= 0) & (f1 < len(fend_chrom)) & (f2 < len(fend_chrom))
                    & (fend_chrom[f1] != 255) & (fend_chrom[f2] != 255) & (weights > 0)
                )
                f1, f2, weights = f1[valid], f2[valid], weights[valid]
                c1, c2 = fend_chrom[f1], fend_chrom[f2]
                p1, p2 = fend_coord[f1], fend_coord[f2]
                b1 = np.empty(len(f1), dtype=np.int64)
                b2 = np.empty(len(f2), dtype=np.int64)
                for index, name in enumerate(chrom_names):
                    offset = chrom_to_offset[name.removeprefix("chr")]
                    m1 = c1 == index
                    m2 = c2 == index
                    b1[m1] = offset + p1[m1] // 30_000
                    b2[m2] = offset + p2[m2] // 30_000
                a, b, w = aggregate_pairs(b1, b2, weights)
                output = directory / "cells" / f"{safe(cell)}.npz"
                save_npz(output, a, b, w)
                qc_key = cell.replace(".", "_")
                if qc_key not in qc_map:
                    raise KeyError(f"Nagano cell absent from source QC: {qc_key}")
                rows.append(
                    {
                        "cell_id": cell,
                        "archive": archive,
                        "source_path": relative(path) + "::" + member.name,
                        "output_path": relative(output),
                        "source_records": len(frame),
                        "valid_source_records": len(weights),
                        "source_count_sum": int(frame["count"].sum()),
                        "valid_source_count_sum": int(weights.sum()),
                        "output_count_sum": int(w.sum()),
                        "nonzero_bin_pairs": len(w),
                        "qc_pass": int(qc_map[qc_key]),
                    }
                )
                count_in_archive += 1
                if count_in_archive % 100 == 0:
                    log("Nagano", archive, count_in_archive, "cells; total", len(rows))
        # Checkpoint metadata after every complete source archive.
        save_schic_metadata(
            directory,
            nagano_metadata(),
            bins,
            pd.DataFrame(rows),
        )
        log("Nagano archive complete", archive, count_in_archive)


def nagano_metadata() -> dict[str, Any]:
    return {
        "dataset_id": "mouse_nagano_30kb_mm9",
        "organism": "Mus musculus",
        "study": "Nagano et al. 2017 scHi-C",
        "accession": "GSE94489",
        "assembly": "mm9",
        "bin_size_bp": 30_000,
        "contact_scope": "All valid weighted fend pairs, including cis/trans and diagonal",
        "source_processing": (
            "Authoritative GATC.fends coordinates; source count weights aggregated to 30-kb bins; "
            "all 2,924 cells retained; source QC is a flag only; no liftOver, threshold or binarization"
        ),
    }


def process_scnano() -> None:
    directory = SCHIC_OUT / "mouse_scnano_30kb_mm10"
    chromsizes = read_mm10_chromsizes()
    bins = fixed_bins(chromsizes, 30_000)
    offsets = bins.groupby("chrom", sort=False).bin_id.min().to_dict()
    columns = [
        "read_name", "contact_is_direct", "contact_is_cis",
        "align1_chrom", "align1_start", "align1_end", "align1_align_idx",
        "align2_chrom", "align2_start", "align2_end", "align2_align_idx",
    ]
    rows: list[dict[str, Any]] = []
    paths = sorted((ROOT / "data" / "raw" / "scnano_schic_archives").glob("*.tar.gz"))
    if len(paths) != 3:
        raise ValueError(f"Expected three scNano archives, found {len(paths)}")
    for path in paths:
        archive = path.name.split("_mESC")[0]
        count_in_archive = 0
        with tarfile.open(path, "r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                cell = Path(member.name).name.split("_mm10")[0]
                frame = pq.read_table(io.BytesIO(tar.extractfile(member).read()), columns=columns).to_pandas()
                a_idx = np.minimum(frame.align1_align_idx.to_numpy(), frame.align2_align_idx.to_numpy())
                b_idx = np.maximum(frame.align1_align_idx.to_numpy(), frame.align2_align_idx.to_numpy())
                frame = frame.assign(_a=a_idx, _b=b_idx).drop_duplicates(["read_name", "_a", "_b"])
                p1 = (frame.align1_start.to_numpy(np.int64) + frame.align1_end.to_numpy(np.int64)) // 2
                p2 = (frame.align2_start.to_numpy(np.int64) + frame.align2_end.to_numpy(np.int64)) // 2
                b1 = np.full(len(frame), -1, dtype=np.int64)
                b2 = np.full(len(frame), -1, dtype=np.int64)
                for chrom, offset in offsets.items():
                    m1 = frame.align1_chrom.to_numpy(str) == chrom
                    m2 = frame.align2_chrom.to_numpy(str) == chrom
                    b1[m1] = int(offset) + p1[m1] // 30_000
                    b2[m2] = int(offset) + p2[m2] // 30_000
                if (b1 < 0).any() or (b2 < 0).any():
                    raise ValueError(f"Unmapped scNano chromosome/position in {cell}")
                a, b, w = aggregate_pairs(b1, b2)
                output = directory / "cells" / f"{safe(cell)}.npz"
                save_npz(output, a, b, w)
                rows.append(
                    {
                        "cell_id": cell,
                        "archive": archive,
                        "source_path": relative(path) + "::" + member.name,
                        "output_path": relative(output),
                        "source_records": len(frame),
                        "source_count_sum": len(frame),
                        "output_count_sum": int(w.sum()),
                        "nonzero_bin_pairs": len(w),
                        "qc_pass": 1,
                        "direct_contact_records": int(frame.contact_is_direct.sum()),
                        "cis_contact_records": int(frame.contact_is_cis.sum()),
                    }
                )
                count_in_archive += 1
                if count_in_archive % 24 == 0:
                    log("scNano", archive, count_in_archive, "cells; total", len(rows))
        save_schic_metadata(directory, scnano_metadata(), bins, pd.DataFrame(rows))
        log("scNano archive complete", archive, count_in_archive)


def scnano_metadata() -> dict[str, Any]:
    return {
        "dataset_id": "mouse_scnano_30kb_mm10",
        "organism": "Mus musculus",
        "study": "Li et al. 2023 scNanoHi-C",
        "accession": "GSE217189",
        "assembly": "mm10",
        "bin_size_bp": 30_000,
        "contact_scope": "All distinct unordered alignment pairs per read, including cis/trans and diagonal",
        "source_processing": (
            "Established project concatemer decomposition; duplicate read/alignment-pair rows removed; "
            "alignment midpoint=(start+end)//2; each distinct pair contributes one count before 30-kb aggregation; "
            "no direct/cis filter, threshold or binarization"
        ),
        "multiway_caveat": "Pairwise decomposition is not evidence of simultaneous multiway colocalization",
    }


def process_lee() -> None:
    directory = SCHIC_OUT / "mouse_lee2023_1kb_mm10"
    chromsizes = read_mm10_chromsizes()
    bins = fixed_bins(chromsizes, 1_000)
    offsets = bins.groupby("chrom", sort=False).bin_id.min().to_dict()
    manifest = pd.read_csv(ROOT / "data" / "raw" / "GSE210585" / "download_manifest.csv")
    if len(manifest) != 282 or manifest.gsm.nunique() != 282:
        raise ValueError("Unexpected Lee 2023 manifest")
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(manifest.itertuples(index=False), 1):
        # Historical manifests were written on Windows; normalize their separators
        # so the same full data package also works on Linux and macOS.
        local_path = Path(str(item.local_path).replace("\\", "/"))
        path = ROOT / local_path
        if path.stat().st_size != int(item.expected_bytes):
            raise ValueError(f"Lee source size mismatch: {path}")
        accumulated: dict[int, int] = {}
        source_records = 0
        with gzip.open(path, "rt", encoding="utf-8", errors="strict", newline="") as handle:
            reader = pd.read_csv(
                handle,
                sep="\t",
                header=None,
                usecols=[2, 3, 6, 7],
                names=["chrom1", "pos1", "chrom2", "pos2"],
                dtype={"chrom1": str, "chrom2": str, "pos1": np.int64, "pos2": np.int64},
                chunksize=1_000_000,
            )
            for chunk in reader:
                source_records += len(chunk)
                b1 = np.full(len(chunk), -1, dtype=np.int64)
                b2 = np.full(len(chunk), -1, dtype=np.int64)
                c1 = chunk.chrom1.to_numpy(str)
                c2 = chunk.chrom2.to_numpy(str)
                p1 = chunk.pos1.to_numpy(np.int64)
                p2 = chunk.pos2.to_numpy(np.int64)
                for chrom, offset in offsets.items():
                    m1 = c1 == chrom
                    m2 = c2 == chrom
                    b1[m1] = int(offset) + (p1[m1] - 1) // 1_000
                    b2[m2] = int(offset) + (p2[m2] - 1) // 1_000
                valid = (b1 >= 0) & (b2 >= 0) & (p1 > 0) & (p2 > 0)
                a, b, w = aggregate_pairs(b1[valid], b2[valid])
                keys = a.astype(np.int64) * 10_000_000 + b.astype(np.int64)
                for key, value in zip(keys.tolist(), w.tolist()):
                    accumulated[key] = accumulated.get(key, 0) + int(value)
        keys = np.array(sorted(accumulated), dtype=np.int64)
        a = (keys // 10_000_000).astype(np.int32)
        b = (keys % 10_000_000).astype(np.int32)
        w = np.array([accumulated[int(key)] for key in keys], dtype=np.int64)
        cell = path.name.split(".valid_pairs")[0]
        output = directory / "cells" / f"{safe(cell)}.npz"
        save_npz(output, a, b, w)
        rows.append(
            {
                "cell_id": cell,
                "gsm": item.gsm,
                "group": item.group,
                "source_path": relative(path),
                "output_path": relative(output),
                "source_records": source_records,
                "source_count_sum": source_records,
                "output_count_sum": int(w.sum()),
                "nonzero_bin_pairs": len(w),
                "qc_pass": 1,
                "source_sha256": item.sha256,
            }
        )
        if index % 10 == 0 or index == len(manifest):
            save_schic_metadata(directory, lee_metadata(), bins, pd.DataFrame(rows))
            log("Lee 2023", index, len(manifest), cell, "contacts", int(w.sum()))
    save_schic_metadata(directory, lee_metadata(), bins, pd.DataFrame(rows))


def lee_metadata() -> dict[str, Any]:
    return {
        "dataset_id": "mouse_lee2023_1kb_mm10",
        "organism": "Mus musculus",
        "study": "Lee et al. 2023 SnapHiC-D",
        "accession": "GSE210585",
        "assembly": "mm10",
        "bin_size_bp": 1_000,
        "contact_scope": "All valid-pairs records, including cis/trans and diagonal",
        "source_processing": (
            "Native project 1-kb convention (position-1)//1000; every source row contributes one count; "
            "residual duplicate bin pairs are summed, not binarized; no additional MAPQ, dedup or hotspot filter"
        ),
        "cell_groups": "94 ESC and 188 NPC individual cells",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fish", "takei", "ulyanov", "nagano", "scnano", "lee"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    log("Stage", args.stage, "started", time.strftime("%Y-%m-%d %H:%M:%S"))
    if args.stage == "fish":
        run_fish()
    elif args.stage == "takei":
        outputs = process_takei()
        log("Prepared", len(outputs), "Takei ROI payloads")
    elif args.stage == "ulyanov":
        process_ulyanov()
    elif args.stage == "nagano":
        process_nagano()
    elif args.stage == "scnano":
        process_scnano()
    elif args.stage == "lee":
        process_lee()
    log("Stage", args.stage, "finished in", round(time.time() - started, 2), "seconds")


if __name__ == "__main__":
    main()
