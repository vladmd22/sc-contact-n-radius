"""Validate final FISH and per-cell raw-count scHi-C deliverables."""
from __future__ import annotations

import gzip
import io
import json
import pickle
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "data" / "processed"
sys.path.insert(0, str(HERE))
from prepare_processed_data import (  # noqa: E402
    aggregate_pairs,
    fixed_bins,
    fof_configurations,
    load_nagano_fends,
    read_mm10_chromsizes,
    read_mm9_chromsizes,
    write_json,
)

EXPECTED_CELLS = {
    "drosophila_ulyanov_10kb_dm3": 20,
    "mouse_nagano_30kb_mm9": 2924,
    "mouse_scnano_30kb_mm10": 288,
    "mouse_lee2023_1kb_mm10": 282,
}

checks: list[dict[str, Any]] = []


def record(name: str, passed: bool, detail: Any = "") -> None:
    checks.append({"check": name, "passed": bool(passed), "detail": detail})
    if not passed:
        raise AssertionError(f"{name}: {detail}")


def validate_fish() -> pd.DataFrame:
    manifest = pd.read_csv(OUT / "fish" / "manifest.csv")
    expected = 3 + len(fof_configurations()) + 40 + 4
    record("fish_output_file_count", len(manifest) == expected, {"actual": len(manifest), "expected": expected})
    record("fish_unique_dataset_ids", manifest.dataset_id.is_unique, len(manifest))
    total_missing = 0
    for row in manifest.itertuples(index=False):
        path = ROOT / row.output_path
        record(f"fish_exists:{row.dataset_id}", path.is_file() and path.stat().st_size > 0, row.output_path)
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        coords = payload["coordinates_nm"]
        traces = payload["trace_ids"]
        cells = payload["cell_ids"]
        loci = payload["loci"]
        trace_meta = payload["trace_metadata"]
        meta = payload["metadata"]
        record(f"fish_shape:{row.dataset_id}", coords.shape == (len(traces), len(loci), 3), coords.shape)
        record(f"fish_cells:{row.dataset_id}", len(cells) == len(traces), len(cells))
        record(f"fish_units:{row.dataset_id}", meta["coordinate_unit"] == "nm", meta["coordinate_unit"])
        record(f"fish_no_inf:{row.dataset_id}", not np.isinf(coords).any(), "")
        detected = np.isfinite(coords).all(axis=2)
        record(
            f"fish_missing:{row.dataset_id}",
            int((~detected).sum()) == int(row.n_missing_loci) == int(trace_meta.n_missing_loci.sum()),
            int((~detected).sum()),
        )
        record(
            f"fish_detected:{row.dataset_id}",
            int(detected.sum()) == int(row.n_detected_loci) == int(trace_meta.n_detected_loci.sum()),
            int(detected.sum()),
        )
        record(
            f"fish_locus_index:{row.dataset_id}",
            np.array_equal(loci.locus_index.to_numpy(), np.arange(len(loci))),
            "",
        )
        record(
            f"fish_locus_intervals:{row.dataset_id}",
            bool((loci.Chrom_End.to_numpy(np.int64) > loci.Chrom_Start.to_numpy(np.int64)).all()),
            "",
        )
        total_missing += int((~detected).sum())
        if "Hafner_2023_30kb" in row.dataset_id:
            expected_loci = 96 if row.chrom == "chr3" else 76
            record(f"fish_hafner_full_grid:{row.dataset_id}", len(loci) == expected_loci, len(loci))
        if "takei" in row.dataset_id:
            record(f"fish_takei_full_grid:{row.dataset_id}", len(loci) == 60, len(loci))
        if "bintu" in row.dataset_id:
            expected_loci = 65 if "28_30" in row.dataset_id else 83
            record(f"fish_bintu_full_grid:{row.dataset_id}", len(loci) == expected_loci, len(loci))
            record(f"fish_bintu_has_nan:{row.dataset_id}", bool((~detected).any()), int((~detected).sum()))
    record("fish_missing_positions_present", total_missing > 0, total_missing)
    validate_bintu_source_spotcheck(manifest)
    validate_orca_source_spotcheck(manifest)
    return manifest


def validate_bintu_source_spotcheck(manifest: pd.DataFrame) -> None:
    rows = manifest[manifest.dataset_id.str.contains("bintu")]
    record("bintu_four_files", len(rows) == 4, len(rows))
    for row in rows.itertuples(index=False):
        source = ROOT / row.source_path
        frame = pd.read_csv(source, skiprows=1)
        frame.columns = [column.strip() for column in frame.columns]
        with (ROOT / row.output_path).open("rb") as handle:
            payload = pickle.load(handle)
        trace = str(frame["Chromosome index"].iloc[0])
        index = int(np.flatnonzero(payload["trace_ids"] == trace)[0])
        segments = [1, len(payload["loci"]) // 2 + 1, len(payload["loci"])]
        for segment in segments:
            source_row = frame[
                (frame["Chromosome index"].astype(str) == trace) & (frame["Segment index"] == segment)
            ].iloc[0]
            expected = source_row[["X", "Y", "Z"]].to_numpy(dtype=float)
            actual = payload["coordinates_nm"][index, segment - 1]
            record(
                f"bintu_source_coordinates:{row.dataset_id}:{segment}",
                np.allclose(actual, expected, equal_nan=True, rtol=0, atol=0),
                {"actual": actual.tolist(), "expected": expected.tolist()},
            )


def validate_orca_source_spotcheck(manifest: pd.DataFrame) -> None:
    rows = manifest[manifest.dataset_id.str.contains("drosophila_orca")]
    record("orca_three_files", len(rows) == 3, len(rows))
    for row in rows.itertuples(index=False):
        source = ROOT / row.source_path
        frame = pd.read_csv(source, usecols=["x", "y", "z", "h", "read", "dataType", "fov", "s"])
        frame = frame[frame.dataType.eq("H")].sort_values("h", ascending=False).drop_duplicates(["fov", "s", "read"])
        frame["trace"] = "fov" + frame.fov.astype(str) + "_s" + frame.s.astype(str)
        trace = str(frame.trace.iloc[0])
        with (ROOT / row.output_path).open("rb") as handle:
            payload = pickle.load(handle)
        index = int(np.flatnonzero(payload["trace_ids"] == trace)[0])
        source_trace = frame[frame.trace.eq(trace)]
        for read in [1, len(payload["loci"]) // 2 + 1, len(payload["loci"])]:
            selected = source_trace[source_trace.read.eq(read)]
            actual = payload["coordinates_nm"][index, read - 1]
            if len(selected):
                expected = selected[["x", "y", "z"]].iloc[0].to_numpy(dtype=float)
            else:
                expected = np.full(3, np.nan)
            record(
                f"orca_source_coordinates:{row.dataset_id}:{read}",
                np.allclose(actual, expected, equal_nan=True, rtol=0, atol=0),
                {"actual": actual.tolist(), "expected": expected.tolist()},
            )


def validate_npz(path: Path, n_bins: int) -> tuple[int, int]:
    with np.load(path, allow_pickle=False) as data:
        record(f"npz_keys:{path.name}", set(data.files) == {"bin1", "bin2", "count"}, data.files)
        a, b, w = data["bin1"], data["bin2"], data["count"]
    record(f"npz_lengths:{path.name}", len(a) == len(b) == len(w), [len(a), len(b), len(w)])
    record(f"npz_dtypes:{path.name}", a.dtype == np.int32 and b.dtype == np.int32 and w.dtype == np.int64,
           [str(a.dtype), str(b.dtype), str(w.dtype)])
    if not len(w):
        return 0, 0
    record(f"npz_bin_range:{path.name}", bool((a >= 0).all() and (b < n_bins).all()), [int(a.min()), int(b.max())])
    record(f"npz_upper:{path.name}", bool((a <= b).all()), "")
    record(f"npz_counts:{path.name}", bool((w > 0).all()), int(w.min()))
    keys = a.astype(np.int64) * 10_000_000 + b.astype(np.int64)
    record(f"npz_sorted_unique:{path.name}", bool((np.diff(keys) > 0).all()), len(keys))
    return len(w), int(w.sum())


def validate_schic() -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for dataset, expected_cells in EXPECTED_CELLS.items():
        directory = OUT / "schic" / dataset
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        bins = pd.read_csv(directory / "bins.csv.gz")
        cells = pd.read_csv(directory / "cells.csv")
        record(f"schic_cell_count:{dataset}", len(cells) == expected_cells == metadata["n_cells"],
               {"actual": len(cells), "expected": expected_cells})
        record(f"schic_unique_cells:{dataset}", cells.cell_id.is_unique, len(cells))
        record(f"schic_bins:{dataset}", np.array_equal(bins.bin_id.to_numpy(), np.arange(len(bins))), len(bins))
        record(f"schic_bin_intervals:{dataset}", bool((bins.end > bins.start).all()), "")
        record(f"schic_integer_counts:{dataset}", "never binarized" in metadata["array_schema"]["count"], "")
        record(
            f"schic_nonbinary_counts:{dataset}",
            int(cells.output_count_sum.sum()) > int(cells.nonzero_bin_pairs.sum()),
            {
                "contact_count": int(cells.output_count_sum.sum()),
                "nonzero_bin_pairs": int(cells.nonzero_bin_pairs.sum()),
            },
        )
        for row in cells.itertuples(index=False):
            path = ROOT / row.output_path
            nonzero, total = validate_npz(path, len(bins))
            record(f"cell_nonzero:{dataset}:{row.cell_id}", nonzero == int(row.nonzero_bin_pairs),
                   {"actual": nonzero, "expected": int(row.nonzero_bin_pairs)})
            record(f"cell_total:{dataset}:{row.cell_id}", total == int(row.output_count_sum),
                   {"actual": total, "expected": int(row.output_count_sum)})
            expected_total = int(row.valid_source_count_sum) if dataset == "mouse_nagano_30kb_mm9" else int(row.source_count_sum)
            record(f"source_total:{dataset}:{row.cell_id}", total == expected_total,
                   {"actual": total, "expected": expected_total})
        if dataset == "mouse_nagano_30kb_mm9":
            record("nagano_source_qc_preserved", int(cells.qc_pass.sum()) == 1992, int(cells.qc_pass.sum()))
        if dataset == "mouse_scnano_30kb_mm10":
            record("scnano_archive_counts", cells.groupby("archive").size().to_dict() ==
                   {"GSM7182112": 96, "GSM7182113": 96, "GSM7182114": 96}, cells.groupby("archive").size().to_dict())
        if dataset == "mouse_lee2023_1kb_mm10":
            record("lee_group_counts", cells.groupby("group").size().to_dict() == {"ESC": 94, "NPC": 188},
                   cells.groupby("group").size().to_dict())
        summaries.append(
            {
                "modality": "scHi-C",
                "dataset_id": dataset,
                "assembly": metadata["assembly"],
                "resolution_bp": metadata["bin_size_bp"],
                "n_cells_or_traces": len(cells),
                "n_loci_or_bins": len(bins),
                "n_missing_loci": 0,
                "total_contacts": int(cells.output_count_sum.sum()),
                "nonzero_bin_pairs": int(cells.nonzero_bin_pairs.sum()),
            }
        )
    validate_ulyanov_source_spotcheck()
    validate_nagano_source_spotcheck()
    validate_scnano_source_spotcheck()
    validate_lee_source_spotcheck()
    return summaries


def compare_arrays(name: str, path: Path, expected: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    with np.load(path, allow_pickle=False) as data:
        actual = (data["bin1"], data["bin2"], data["count"])
    record(name, all(np.array_equal(a, e) for a, e in zip(actual, expected)),
           {"nonzero": len(expected[2]), "count_sum": int(expected[2].sum())})


def validate_ulyanov_source_spotcheck() -> None:
    cells = pd.read_csv(OUT / "schic" / "drosophila_ulyanov_10kb_dm3" / "cells.csv")
    for row in [cells.iloc[0], cells.iloc[-1]]:
        with h5py.File(ROOT / row.source_path, "r") as handle:
            expected = aggregate_pairs(
                handle["pixels/bin1_id"][:], handle["pixels/bin2_id"][:], handle["pixels/count"][:]
            )
        compare_arrays(f"ulyanov_exact_source:{row.cell_id}", ROOT / row.output_path, expected)


def nagano_arrays_for_row(row: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    chromsizes = read_mm9_chromsizes()
    bins = fixed_bins(chromsizes, 30_000)
    offsets = bins.groupby("chrom", sort=False).bin_id.min().to_dict()
    names = [name for name, _ in chromsizes]
    fend_chrom, fend_coord = load_nagano_fends(names)
    archive, member_name = row.source_path.split("::", 1)
    with tarfile.open(ROOT / archive, "r|gz") as tar:
        for member in tar:
            if member.name == member_name:
                frame = pd.read_csv(io.BytesIO(tar.extractfile(member).read()), sep="\t")
                break
        else:
            raise KeyError(member_name)
    f1 = frame.fend1.to_numpy(np.int64)
    f2 = frame.fend2.to_numpy(np.int64)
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
    for index, name in enumerate(names):
        offset = int(offsets[name])
        m1, m2 = c1 == index, c2 == index
        b1[m1] = offset + p1[m1] // 30_000
        b2[m2] = offset + p2[m2] // 30_000
    return aggregate_pairs(b1, b2, weights)


def validate_nagano_source_spotcheck() -> None:
    cells = pd.read_csv(OUT / "schic" / "mouse_nagano_30kb_mm9" / "cells.csv")
    # One QC-passing and one QC-failing cell ensure neither group was filtered.
    selected = [cells[cells.qc_pass.eq(1)].iloc[0], cells[cells.qc_pass.eq(0)].iloc[0]]
    for row in selected:
        expected = nagano_arrays_for_row(row)
        compare_arrays(f"nagano_exact_source:{row.cell_id}", ROOT / row.output_path, expected)


def scnano_arrays_for_row(row: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    chromsizes = read_mm10_chromsizes()
    bins = fixed_bins(chromsizes, 30_000)
    offsets = bins.groupby("chrom", sort=False).bin_id.min().to_dict()
    columns = [
        "read_name", "align1_chrom", "align1_start", "align1_end", "align1_align_idx",
        "align2_chrom", "align2_start", "align2_end", "align2_align_idx",
    ]
    archive, member_name = row.source_path.split("::", 1)
    with tarfile.open(ROOT / archive, "r|gz") as tar:
        for member in tar:
            if member.name == member_name:
                frame = pq.read_table(io.BytesIO(tar.extractfile(member).read()), columns=columns).to_pandas()
                break
        else:
            raise KeyError(member_name)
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
    return aggregate_pairs(b1, b2)


def validate_scnano_source_spotcheck() -> None:
    cells = pd.read_csv(OUT / "schic" / "mouse_scnano_30kb_mm10" / "cells.csv")
    for row in [cells.iloc[0], cells.iloc[-1]]:
        expected = scnano_arrays_for_row(row)
        compare_arrays(f"scnano_exact_source:{row.cell_id}", ROOT / row.output_path, expected)


def validate_lee_source_spotcheck() -> None:
    cells = pd.read_csv(OUT / "schic" / "mouse_lee2023_1kb_mm10" / "cells.csv")
    chromsizes = read_mm10_chromsizes()
    bins = fixed_bins(chromsizes, 1_000)
    offsets = bins.groupby("chrom", sort=False).bin_id.min().to_dict()
    for row in [cells.iloc[0], cells.iloc[-1]]:
        accumulated: dict[int, int] = {}
        with gzip.open(ROOT / row.source_path, "rt", encoding="utf-8") as handle:
            reader = pd.read_csv(
                handle, sep="\t", header=None, usecols=[2, 3, 6, 7],
                names=["chrom1", "pos1", "chrom2", "pos2"], chunksize=1_000_000,
            )
            for chunk in reader:
                b1 = np.full(len(chunk), -1, dtype=np.int64)
                b2 = np.full(len(chunk), -1, dtype=np.int64)
                c1, c2 = chunk.chrom1.to_numpy(str), chunk.chrom2.to_numpy(str)
                p1, p2 = chunk.pos1.to_numpy(np.int64), chunk.pos2.to_numpy(np.int64)
                for chrom, offset in offsets.items():
                    m1, m2 = c1 == chrom, c2 == chrom
                    b1[m1] = int(offset) + (p1[m1] - 1) // 1_000
                    b2[m2] = int(offset) + (p2[m2] - 1) // 1_000
                valid = (b1 >= 0) & (b2 >= 0) & (p1 > 0) & (p2 > 0)
                a, b, w = aggregate_pairs(b1[valid], b2[valid])
                keys = a.astype(np.int64) * 10_000_000 + b.astype(np.int64)
                for key, value in zip(keys.tolist(), w.tolist()):
                    accumulated[key] = accumulated.get(key, 0) + int(value)
        keys = np.array(sorted(accumulated), dtype=np.int64)
        expected = (
            (keys // 10_000_000).astype(np.int32),
            (keys % 10_000_000).astype(np.int32),
            np.array([accumulated[int(key)] for key in keys], dtype=np.int64),
        )
        compare_arrays(f"lee_exact_source:{row.cell_id}", ROOT / row.output_path, expected)


def main() -> None:
    started = time.time()
    fish = validate_fish()
    if "--fish-only" in sys.argv:
        report = {
            "status": "passed",
            "checks_passed": len(checks),
            "checks_failed": 0,
            "fish_files": len(fish),
            "fish_traces": int(fish.n_traces.sum()),
            "fish_missing_loci": int(fish.n_missing_loci.sum()),
            "runtime_seconds": time.time() - started,
            "checks": checks,
        }
        write_json(OUT / "fish" / "validation.json", report)
        print(json.dumps({key: value for key, value in report.items() if key != "checks"}, indent=2), flush=True)
        return
    schic = validate_schic()
    fish_summary = {
        "modality": "FISH",
        "dataset_id": "all_fish_files",
        "assembly": "dm3/mm10/hg38 nominal; per-file values in fish/manifest.csv",
        "resolution_bp": 0,
        "n_cells_or_traces": int(fish.n_traces.sum()),
        "n_loci_or_bins": int(fish.n_loci.sum()),
        "n_missing_loci": int(fish.n_missing_loci.sum()),
        "total_contacts": 0,
        "nonzero_bin_pairs": 0,
    }
    summary = pd.DataFrame([fish_summary, *schic])
    summary.to_csv(OUT / "dataset_summary.csv", index=False)
    dataset_metadata = {}
    for dataset in EXPECTED_CELLS:
        dataset_metadata[dataset] = json.loads((OUT / "schic" / dataset / "metadata.json").read_text(encoding="utf-8"))
    write_json(
        OUT / "manifest.json",
        {
            "schema_version": "transitivity-processed-v1",
            "fish": json.loads((OUT / "fish" / "metadata.json").read_text(encoding="utf-8")),
            "schic": dataset_metadata,
            "dataset_summary": "dataset_summary.csv",
            "validation": "validation.json",
        },
    )
    report = {
        "status": "passed",
        "checks_passed": len(checks),
        "checks_failed": 0,
        "fish_files": len(fish),
        "fish_traces": int(fish.n_traces.sum()),
        "fish_missing_loci": int(fish.n_missing_loci.sum()),
        "schic_datasets": schic,
        "runtime_seconds": time.time() - started,
        "checks": checks,
    }
    write_json(OUT / "validation.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "checks"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
