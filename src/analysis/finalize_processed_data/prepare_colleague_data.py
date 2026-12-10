"""Build packaged inputs for the integrated colleague analyses.

Raw files are read only from data/raw/fish. The script creates the compact
per-cell archive used by notebook 01 and coordinate payloads used by the
supplementary localization-noise figure. No source file is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import sys
import zipfile

import numpy as np
import pandas as pd
from numba import get_num_threads, set_num_threads

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

from colleague_data import (  # noqa: E402
    BINTU_RADII,
    COLLEAGUE_DATASETS,
    MOUSE_RADII,
    DatasetSpec,
    load_bintu_coordinates,
    load_mouse_coordinates,
    load_orca_coordinates,
    per_cell_frame,
)

RAW = ROOT / "data" / "raw" / "fish"
PROCESSED = ROOT / "data" / "processed"
PROCESSED_FISH = ROOT / "data" / "processed" / "fish"
ARCHIVE = PROCESSED / "transitivity_fish_counts.zip"
MANIFEST = PROCESSED / "colleague_data_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def save_pickle(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def load_spec(spec: DatasetSpec) -> dict:
    path = RAW / spec.filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing raw input: {path}")
    if spec.kind == "bintu":
        return load_bintu_coordinates(path, spec.n_loci)
    if spec.kind == "orca":
        return load_orca_coordinates(path, spec.n_loci)
    raise ValueError(spec.kind)


def build_archive() -> list[dict]:
    """Create all 11 publication per-cell tables and archive metadata."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    temporary = ARCHIVE.with_suffix(".zip.tmp")
    manifest_rows = []
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for spec in COLLEAGUE_DATASETS:
            payload = load_spec(spec)
            frame = per_cell_frame(payload, spec.radii_nm)
            expected_rows = len(payload["trace_ids"]) * len(spec.radii_nm)
            if len(frame) != expected_rows or frame.duplicated(["cell", "eps"]).any():
                raise AssertionError(f"Invalid per-cell table dimensions for {spec.name}")
            buffer = io.BytesIO()
            frame.to_csv(buffer, index=False, compression="gzip")
            archive.writestr(f"results/per_cell/{spec.name}.csv.gz", buffer.getvalue())
            source = RAW / spec.filename
            row = {
                "dataset": spec.name,
                "M": spec.n_loci,
                "step_kb": spec.step_kb,
                "uniform_step": True,
                "max_gap_kb": spec.step_kb,
                "n_traces": len(payload["trace_ids"]),
                "n_radii": len(spec.radii_nm),
                "source_path": source.relative_to(ROOT).as_posix(),
                "source_sha256": sha256(source),
            }
            manifest_rows.append(row)
            print(
                f"{spec.name}: {row['n_traces']:,} traces, {spec.n_loci} loci, "
                f"{len(spec.radii_nm)} radii",
                flush=True,
            )
        metadata = pd.DataFrame(manifest_rows)
        archive.writestr("results/metadata.csv", metadata.to_csv(index=False))
        config = {
            "impute": "none",
            "min_sep": 1,
            "coordinate_unit": "nm",
            "minimum_detected_loci_per_trace": 3,
            "closed_triples_convention": "3 per triangle",
            "gcc_column_convention": "per-trace transitivity (legacy colleague schema)",
            "radii_nm": {
                spec.name: spec.radii_nm.tolist() for spec in COLLEAGUE_DATASETS
            },
        }
        archive.writestr("results/per_cell/config.json", json.dumps(config, indent=2))
    os.replace(temporary, ARCHIVE)
    return manifest_rows


def build_coordinate_payloads() -> list[dict]:
    """Create standardized coordinates for the two Bintu regions and mESC."""
    rows = []
    for region, n_loci in [("28-30Mb", 65), ("34-37Mb", 83)]:
        name = f"HCT116_chr21-{region}_untreated"
        payload = load_bintu_coordinates(RAW / f"{name}.csv", n_loci)
        region_id = region.lower().replace("-", "_")
        output = (
            PROCESSED_FISH
            / "human_bintu"
            / f"human_bintu_2018_hct116_chr21_{region_id}_untreated.pkl"
        )
        save_pickle(output, payload)
        rows.append(
            {
                "dataset": name,
                "path": output.relative_to(ROOT).as_posix(),
                "sha256": sha256(output),
                "n_traces": len(payload["trace_ids"]),
                "n_loci": n_loci,
            }
        )
        print(f"Saved {output.relative_to(ROOT)}: {len(payload['trace_ids']):,} traces", flush=True)
    mouse = load_mouse_coordinates(RAW / "4DNFIKV75N54.csv", duplicate_policy="first")
    output = (
        PROCESSED_FISH
        / "mouse"
        / "Murphy_2024_HoxA"
        / "mouse_murphy_2024_hoxa_4dnfikv75n54_chr6.pkl"
    )
    save_pickle(output, mouse)
    rows.append(
        {
            "dataset": "Murphy_2024_HoxA_4DNFIKV75N54",
            "path": output.relative_to(ROOT).as_posix(),
            "sha256": sha256(output),
            "n_traces": len(mouse["trace_ids"]),
            "n_loci": 52,
        }
    )
    print(f"Saved {output.relative_to(ROOT)}: {len(mouse['trace_ids']):,} traces", flush=True)
    return rows


def validate_orca_archive() -> None:
    """Regression-check regenerated ORCA counts against packaged native tables."""
    existing = pd.read_csv(PROCESSED / "drosophila_graph_metrics.csv.gz")
    existing = existing[
        existing.dataset.eq("Drosophila ORCA native")
        & existing.coarsening.eq("native")
        & existing.replicate.isin(["10kb_rpt1", "10kb_rpt2"])
    ].copy()
    existing["dataset_name"] = "ORCA_WT_" + existing.replicate
    existing["cell"] = existing.cell.astype(str)
    columns = ["dataset_name", "cell", "radius_nm", "detected_nodes", "n_pairs", "n_closed_triples", "n_open_triples"]
    with zipfile.ZipFile(ARCHIVE) as archive:
        for name in ["ORCA_WT_10kb_rpt1", "ORCA_WT_10kb_rpt2"]:
            with archive.open(f"results/per_cell/{name}.csv.gz") as stream:
                fresh = pd.read_csv(stream, compression="gzip")
            old = existing[existing.dataset_name.eq(name)][columns].rename(
                columns={"radius_nm": "eps", "detected_nodes": "n_detected_old"}
            )
            merged = fresh.merge(old, on=["cell", "eps"], how="outer", indicator=True, validate="one_to_one")
            if not merged._merge.eq("both").all():
                raise AssertionError(f"Trace/radius mismatch for {name}: {merged._merge.value_counts().to_dict()}")
            comparisons = [
                (merged.n_detected, merged.n_detected_old),
                (merged.edges, merged.n_pairs),
                (merged.closed, merged.n_closed_triples),
                (merged.open, merged.n_open_triples),
            ]
            if any(not np.array_equal(a.to_numpy(), b.to_numpy()) for a, b in comparisons):
                raise AssertionError(f"Graph-count regression failed for {name}")
            print(f"Validated {name}: {len(fresh):,} rows match processed counts", flush=True)


def validate_mouse_payload() -> None:
    """Regression-check mESC baseline counts against murphy_fish_per_trace."""
    path = PROCESSED_FISH / "mouse" / "Murphy_2024_HoxA" / "mouse_murphy_2024_hoxa_4dnfikv75n54_chr6.pkl"
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    fresh = per_cell_frame(payload, MOUSE_RADII)
    fresh["trace_id"] = fresh.cell.astype(str)
    fresh["radius_nm"] = fresh.eps
    old = pd.read_csv(PROCESSED / "murphy_fish_per_trace.csv.gz")
    old = old[old.accession.eq("4DNFIKV75N54")].copy()
    old["trace_id"] = old.trace_id.astype(str)
    columns = ["trace_id", "radius_nm", "n_detected", "edges", "closed_triples", "open_triples"]
    merged = fresh.merge(
        old[columns],
        on=["trace_id", "radius_nm"],
        how="outer",
        suffixes=("_new", "_old"),
        indicator=True,
        validate="one_to_one",
    )
    if not merged._merge.eq("both").all():
        raise AssertionError(f"mESC trace/radius mismatch: {merged._merge.value_counts().to_dict()}")
    comparisons = [
        (merged.n_detected_new, merged.n_detected_old),
        (merged.edges_new, merged.edges_old),
        (merged.closed, merged.closed_triples),
        (merged.open, merged.open_triples),
    ]
    if any(not np.array_equal(a.to_numpy(), b.to_numpy()) for a, b in comparisons):
        raise AssertionError("mESC graph-count regression failed")
    print(f"Validated mESC payload: {len(fresh):,} rows match processed counts", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "archive", "coordinates", "validate"], nargs="?", default="all")
    parser.add_argument("--threads", type=int, default=min(4, get_num_threads()))
    args = parser.parse_args()
    set_num_threads(args.threads)
    manifest = {"schema_version": "colleague-data-v1", "raw_root": "data/raw/fish"}
    if args.stage in {"all", "archive"}:
        manifest["archive_contents"] = build_archive()
        manifest["archive"] = {
            "path": ARCHIVE.relative_to(ROOT).as_posix(),
            "sha256": sha256(ARCHIVE),
        }
    if args.stage in {"all", "coordinates"}:
        manifest["coordinate_payloads"] = build_coordinate_payloads()
    if args.stage in {"all", "validate"}:
        validate_orca_archive()
        validate_mouse_payload()
    if args.stage != "validate":
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {MANIFEST.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
