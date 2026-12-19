"""Prepare measured Huang 2021 5-kb Sox2 FISH and matched single-cell Hi-C.

No coordinate imputation is performed. Both alleles use the same 41 measured
GRCm38/mm10 reference bins. The CAST-specific insertion is not assigned a
reference coordinate. Nagano mm9 fragment ends use the previously verified
unique same-chromosome plus-strand liftover map; scNanoHi-C is native mm10.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "analysis" / "matched_recovery"
CACHE = HERE / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
SUP = ROOT / "analysis" / "supplementary_figures"
sys.path.insert(0, str(ROOT / "analysis" / "fish"))
sys.path.insert(0, str(SUP))
from fish_core import load_fof_ct, prepare_trace_arrays, graph_metrics, pairwise_distances
from prepare_figure_data import RADII, assign_grid, rows_for_cell

ACCESSIONS = {
    "4DNFI2RCYFJU": dict(md5="f4f42729347643116671e6759c33792c", source_name="4CBS_rep1_core_table.csv"),
    "4DNFI9KE6AII": dict(md5="c3b5e71ed21188c3591cc50356923472", source_name="4CBS_rep2_core_table.csv"),
}
NAGANO_DIR = ROOT / "data" / "raw" / "nagano_schic_archives"
SCANANO_DIR = ROOT / "data" / "raw" / "scnano_schic_archives"
MAX_FEND = 12_830_332
METADATA = {
    "study": "Huang et al. 2021, Nature Genetics 53:1064-1074",
    "doi": "10.1038/s41588-021-00863-6",
    "pmid": "34002095",
    "experiment_set": "4DNESC5PKTQ9",
    "source_urls": [
        "https://data.4dnucleome.org/files-processed/4DNFI2RCYFJU/",
        "https://data.4dnucleome.org/files-processed/4DNFI9KE6AII/",
        "https://pubmed.ncbi.nlm.nih.gov/34002095/",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC10423204/",
        "https://fish-omics-format.readthedocs.io/en/latest/core.html",
    ],
    "genome_assembly": "GRCm38/mm10",
    "coordinate_convention": "FOF-CT Chrom_Start is 0-based; no start-coordinate shift",
    "cell_type": "F123 CASTx129 hybrid mESC with four CTCF-binding sites inserted on CAST",
    "comparison_caveat": "Unphased Nagano/scNanoHi-C from different mESC experiments; operational cross-dataset comparison, not allele-specific Hi-C",
}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare_fish():
    output = CACHE / "huang_fish_per_trace.csv.gz"
    grid_output = CACHE / "huang_coordinate_grid.csv"
    if output.exists() and grid_output.exists():
        return pd.read_csv(output), pd.read_csv(grid_output), json.loads((CACHE / "huang_fish_metadata.json").read_text())
    rows = []
    metadata = dict(METADATA)
    metadata["accessions"] = {}
    common_loci = None
    for accession, info in ACCESSIONS.items():
        path = ROOT / "analysis" / "fish" / "data" / "Huang_2021" / f"{accession}.csv"
        actual_md5 = md5(path)
        assert actual_md5 == info["md5"], (accession, actual_md5)
        table = load_fof_ct(path)
        assert table.metadata["genome_assembly"] == "GRCm38"
        assert table.metadata["XYZ_unit"] == "nm"
        traces, inventory = prepare_trace_arrays(table, min_detected=3)
        assert inventory["n_target_loci"] == 41
        loci = (table.frame[["Chrom", "Chrom_Start", "Chrom_End"]].drop_duplicates()
                .sort_values(["Chrom_Start", "Chrom_End"]).reset_index(drop=True))
        assert len(loci) == 41 and (loci.Chrom == "chr3").all()
        assert np.array_equal(loci.Chrom_Start.to_numpy()[:-1] + 5000, loci.Chrom_Start.to_numpy()[1:])
        if common_loci is None:
            common_loci = loci
        else:
            pd.testing.assert_frame_equal(loci, common_loci)
        cell_sets = {}
        for allele in ["129", "CAST"]:
            selected = [t for t in traces if t["allele_id"] == allele]
            cells = []
            for trace in selected:
                cell = trace["cell_id"] or trace["trace_id"].rsplit("_", 1)[0]
                cells.append(cell)
                distances = pairwise_distances(trace["coordinates"])
                assert trace["n_detected"] <= 41
                for radius in RADII:
                    rows.append(dict(accession=accession, cell_id=cell, allele=allele,
                                     trace_id=trace["trace_id"], radius_nm=float(radius),
                                     **graph_metrics(distances <= radius)))
            assert len(cells) == len(set(cells)), (accession, allele, "duplicate allele within cell")
            cell_sets[allele] = set(cells)
        assert cell_sets["129"] == cell_sets["CAST"], (accession, "unpaired alleles")
        metadata["accessions"][accession] = dict(
            source_name=info["source_name"], md5=actual_md5, n_whole_cells=len(cell_sets["129"]),
            n_traces=len(traces), detection_fraction=inventory["detection_fraction"],
            detected_locus_rows=inventory["detected_locus_rows"],
            missing_locus_rows=inventory["missing_locus_rows"],
            description=table.metadata.get("description", ""),
            declared_cell_id=not bool(table.metadata.get("undeclared_width_columns_dropped")),
        )
        print("Huang FISH", accession, len(cell_sets["129"]), "paired cells", flush=True)
    common_loci.insert(0, "bin", np.arange(41))
    common_loci.to_csv(grid_output, index=False)
    fish = pd.DataFrame(rows)
    assert len(fish) == 3974 * len(RADII)
    fish.to_csv(output, index=False)
    metadata.update(n_total_cells=1987, n_total_allele_traces=3974, n_reference_bins=41,
                    n_cast_only_insertion_coordinates=int((common_loci.Chrom != "chr3").sum()),
                    measured_interval="chr3:34601078-34806078", radii_nm=RADII.tolist(),
                    imputation=False, insertion_coordinate_policy="No non-reference coordinate is present in either processed core table; only the 41 common reference bins are used.")
    (CACHE / "huang_fish_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return fish, common_loci, metadata


def nagano_bin_map(loci):
    mapped = pd.read_csv(SUP / "cache" / "nagano_chr3_mm10_fends.csv.gz")
    assert list(mapped.columns) == ["fend", "mm9_coord", "mm10_coord"]
    grid = dict(chrom="chr3", mm10_start=loci.Chrom_Start.to_numpy(np.int64),
                mm10_end=loci.Chrom_End.to_numpy(np.int64))
    bins = assign_grid(np.repeat("chr3", len(mapped)), mapped.mm10_coord.to_numpy(np.int64), pd.DataFrame(grid))
    result = np.full(MAX_FEND, -1, dtype=np.int16)
    result[mapped.fend.to_numpy(np.int64)] = bins
    return result


def process_nagano(loci):
    index = nagano_bin_map(loci)
    qc = pd.read_csv(ROOT / "downloads/nagano/GSE94489_2i_diploids_features_table.txt.gz", sep="\t")
    qc_map = dict(zip(qc.cell_nm, qc.passed_qc.astype(int)))
    frames = []
    for path in sorted(NAGANO_DIR.glob("*.tar.gz")):
        archive = path.name.replace("schic_hyb_", "").replace("_adj_files.tar.gz", "")
        checkpoint = CACHE / f"huang_nagano_{archive}.csv.gz"
        if checkpoint.exists():
            frames.append(pd.read_csv(checkpoint))
            continue
        rows = []
        with tarfile.open(path, "r|gz") as tar:
            for member in tar:
                if not member.isreg():
                    continue
                cell = member.name.split("/")[0]
                if not qc_map.get(cell.replace(".", "_"), 0):
                    continue
                df = pd.read_csv(io.BytesIO(tar.extractfile(member).read()), sep="\t")
                f1, f2 = df.fend1.to_numpy(np.int64), df.fend2.to_numpy(np.int64)
                weights = df["count"].to_numpy(np.int64)
                valid = (f1 >= 0) & (f2 >= 0) & (f1 < MAX_FEND) & (f2 < MAX_FEND) & (weights > 0)
                f1, f2, weights = f1[valid], f2[valid], weights[valid]
                b1, b2 = index[f1], index[f2]
                mask = (b1 >= 0) & (b2 >= 0)
                rows.extend(rows_for_cell("Nagano_scHi-C", archive, cell, "Huang5kb_Sox2", "5 kb", "chr3", 41,
                                          "all", int(weights[mask].sum()), b1[mask], b2[mask], weights[mask]))
        frame = pd.DataFrame(rows)
        frame.to_csv(checkpoint, index=False)
        frames.append(frame)
        print("Huang Nagano", archive, len(frame) // 2, "cells", flush=True)
    result = pd.concat(frames, ignore_index=True)
    assert result.cell.nunique() == 1992
    return result


def process_scnano(loci):
    grid = dict(chrom="chr3", mm10_start=loci.Chrom_Start.to_numpy(np.int64),
                mm10_end=loci.Chrom_End.to_numpy(np.int64))
    columns = ["read_name", "contact_is_direct", "align1_chrom", "align1_start", "align1_end",
               "align2_chrom", "align2_start", "align2_end", "align1_align_idx", "align2_align_idx"]
    frames = []
    for path in sorted(SCANANO_DIR.glob("*.tar.gz")):
        archive = path.name.split("_mESC")[0]
        checkpoint = CACHE / f"huang_scnano_{archive}.csv.gz"
        if checkpoint.exists():
            frames.append(pd.read_csv(checkpoint))
            continue
        rows = []
        with tarfile.open(path, "r|gz") as tar:
            for member in tar:
                if not member.isreg():
                    continue
                cell = Path(member.name).name.split("_mm10")[0]
                df = pq.read_table(io.BytesIO(tar.extractfile(member).read()), columns=columns).to_pandas()
                a = np.minimum(df.align1_align_idx.to_numpy(), df.align2_align_idx.to_numpy())
                b = np.maximum(df.align1_align_idx.to_numpy(), df.align2_align_idx.to_numpy())
                df = df.assign(_a=a, _b=b).drop_duplicates(["read_name", "_a", "_b"])
                p1 = (df.align1_start.to_numpy(np.int64) + df.align1_end.to_numpy(np.int64)) // 2
                p2 = (df.align2_start.to_numpy(np.int64) + df.align2_end.to_numpy(np.int64)) // 2
                b1, b2 = assign_grid(df.align1_chrom, p1, pd.DataFrame(grid)), assign_grid(df.align2_chrom, p2, pd.DataFrame(grid))
                valid = (b1 >= 0) & (b2 >= 0)
                direct = df.contact_is_direct.to_numpy(bool)
                for contact_class in ["all", "direct_only"]:
                    mask = valid if contact_class == "all" else valid & direct
                    rows.extend(rows_for_cell("scNanoHi-C", archive, cell, "Huang5kb_Sox2", "5 kb", "chr3", 41,
                                              contact_class, int(mask.sum()), b1[mask], b2[mask], np.ones(int(mask.sum()), dtype=np.int64)))
        frame = pd.DataFrame(rows)
        frame.to_csv(checkpoint, index=False)
        frames.append(frame)
        print("Huang scNanoHi-C", archive, frame.cell.nunique(), "cells", flush=True)
    result = pd.concat(frames, ignore_index=True)
    assert result.cell.nunique() == 288
    return result


def main():
    fish, loci, fish_metadata = prepare_fish()
    hic_output = CACHE / "huang_hic_per_cell.csv.gz"
    if hic_output.exists():
        hic = pd.read_csv(hic_output)
    else:
        hic = pd.concat([process_nagano(loci), process_scnano(loci)], ignore_index=True)
        hic.to_csv(hic_output, index=False)
    metadata = dict(fish_metadata)
    metadata.update(hic_cells={dataset: int(group.cell.nunique()) for dataset, group in hic.groupby("dataset")},
                    hic_region="Huang5kb_Sox2", hic_resolution="5 kb", min_sep=1,
                    nagano_coordinate_policy="Individual mm9 GATC fragment ends, unique same-chromosome plus-strand liftover to mm10",
                    scnano_coordinate_policy="Native mm10 alignment midpoint assigned to measured reference bins",
                    scnano_deduplication="read_name plus sorted alignment-index pair",
                    all_pairs_caveat="scNanoHi-C all-pair decomposition is not evidence of simultaneous multiway colocalization; direct-only remains separate")
    (CACHE / "huang_preparation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(dict(fish_cells=metadata["n_total_cells"], fish_traces=metadata["n_total_allele_traces"],
                          hic_cells=metadata["hic_cells"], reference_bins=41), indent=2), flush=True)


if __name__ == "__main__":
    main()
