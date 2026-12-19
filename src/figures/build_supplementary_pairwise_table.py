"""Build and independently verify the supplementary capture-radius table.

The displayed table contains 28 original full-cohort comparisons after restricting
Nagano scHi-C to its 404 QC-passing G1 cells, plus three Figure 3b depth-matched
Murphy HoxA comparisons. The immutable source still contains all 68 comparisons;
all 68 original intersections and all 68,000 saved original-bootstrap roots are
verified before export. The three depth-matched rows are independently rebuilt
from all 30,000 saved 10,000-repetition bootstrap roots.

By default, packaged results are validated without rerunning an analysis. Use
``--recompute-depth`` to rerun Figure 3b with exactly 10,000 repetitions first.

The exporter writes exactly two deliverables into the existing ``results/tables``
directory: ``supplementary_table_rc_pc_all_pairs.xlsx`` and
``supplementary_table_rc_pc_all_pairs.tex``. Run it end to end from the driver
notebook ``supplementary_table_contacts_n_pairs.ipynb`` in the repository root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "src" / "figures"
CACHE = HERE / "cache" / "supplementary_pairwise"
DEPTH_CACHE = HERE / "cache" / "fig3b_depth"
RESULTS = ROOT / "results" / "tables"
SOURCE_DATA = ROOT / "results" / "source_data"
sys.path.insert(0, str(ROOT / "src" / "analysis" / "theory"))
from recovery import solve_all_intersections  # noqa: E402

SOURCE = HERE / "supplementary_pairwise_estimates.csv"
DEPTH_ESTIMATES = HERE / "fig3b_depth_matched_estimates.csv"
DEPTH_ANALYSIS_MANIFEST = HERE / "fig3b_depth_analysis_manifest.json"
XLSX_OUTPUT = RESULTS / "supplementary_table_rc_pc_all_pairs.xlsx"
TEX_OUTPUT = RESULTS / "supplementary_table_rc_pc_all_pairs.tex"
FONT = "CMU Serif"
ACCENT = "24445C"
PALE_BLUE = "EDF3F7"
PALE_GREEN = "EAF4EE"
PALE_RED = "FCEBE8"
GRID = "D7DEE3"
EXPECTED_SCOPE = {"rows": 68, "estimable": 61, "no_valid": 7}
NAGANO_PHASES = ("G1", "early-S", "late-S/G2", "post-M", "pre-M")
ORIGINAL_ANALYSIS = "Original full cohort"
DEPTH_ANALYSIS = "Depth-matched (12 valid pairs/cell)"
DEPTH_DATASETS = ("Nagano_2017_scHi-C_G1", "Li_2023_scNanoHi-C_direct", "Lee_2023_scHi-C")
EXPECTED_DEPTH_CELLS = {
    "Nagano_2017_scHi-C_G1": (404, 49),
    "Li_2023_scNanoHi-C_direct": (288, 27),
    "Lee_2023_scHi-C": (94, 50),
}

COLUMNS = [
    "Organism",
    "Analysis",
    "FISH dataset",
    "FISH group",
    "Region",
    "Resolution (kbp)",
    "Hi-C reference",
    "Nagano cell-cycle phase",
    "Hi-C contact class",
    "Matched depth (pairs/cell)",
    "FISH units (n)",
    "Hi-C cohort cells (n)",
    "Hi-C cells used (n)",
    "r_c (nm)",
    "r_c 95% CI lower (nm)",
    "r_c 95% CI upper (nm)",
    "p_c",
    "p_c 95% CI lower",
    "p_c 95% CI upper",
    "Bootstrap replicates (n)",
    "Unique valid replicates (n)",
    "Status",
    "Comparison ID",
]


class SourceNotReadyError(RuntimeError):
    """Raised when a required packaged source is absent or inconsistent."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _as_boolean(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype(bool)
    mapped = series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    assert mapped.notna().all(), "estimate_available must contain only Boolean values"
    return mapped.astype(bool)


def assert_close(actual, expected, label: str) -> None:
    if pd.isna(actual) or pd.isna(expected):
        assert pd.isna(actual) and pd.isna(expected), label
    else:
        assert np.isclose(actual, expected, rtol=2e-12, atol=2e-12), (label, actual, expected)


def _assert_no_jensen(source: pd.DataFrame) -> None:
    for column in ("comparison_id", "source_comparison_id", "family", "panel", "panel_id"):
        if column in source.columns:
            values = source[column].fillna("").astype(str)
            assert not values.str.contains("jensen", case=False, regex=False).any(), (
                f"Jensen is excluded from the current scope; found it in {column}"
            )


def nagano_cell_cycle(row: pd.Series) -> str | None:
    if "nagano" not in str(row.get("hic_protocol", "")).lower():
        return None
    phase = str(row.get("cell_cycle", ""))
    assert phase in NAGANO_PHASES, (
        f"Nagano comparison {row.get('comparison_id', '<unknown>')} has invalid phase {phase!r}"
    )
    return phase


def fish_labels(row: pd.Series) -> tuple[str, str, str]:
    panel = row.panel_id
    if panel.startswith("hafner"):
        return "Hafner et al. 2023", "WT pooled", row.region_key.replace("Hafner30_", "")
    if panel.startswith("takei"):
        return "Takei et al. 2021", row.fish_group, "20 ROIs × 60 loci"
    if panel == "huang_129":
        return "Huang et al. 2021", "129 allele", "Sox2–super-enhancer"
    if panel == "huang_CAST":
        return "Huang et al. 2021", "CAST allele", "Sox2–super-enhancer"
    if panel == "murphy":
        return "Murphy et al. 2024", "pooled replicates", "HoxA, chr6:52.090–52.350 Mb"
    if panel == "dros_700":
        return "Mateo et al. 2019", row.fish_group, "700-kb ORCA region"
    if panel == "dros_130":
        return "Mateo et al. 2019", "2-kb rep1", "130-kb ORCA; 2→10 kb"
    raise ValueError(f"Unknown panel: {panel}")


def hic_label(row: pd.Series) -> str:
    if str(row.hic_protocol).startswith("Nagano_scHi-C"):
        return "Nagano et al. 2017, G1 scHi-C"
    if row.hic_protocol == "scNanoHi-C":
        contact = "all pairs" if row.contact_class == "all" else "direct only"
        return f"Li et al. 2023, scNanoHi-C ({contact})"
    if row.hic_protocol == "Lee_2023_ESC":
        return "Lee et al. 2023, mESC scHi-C"
    if row.hic_protocol == "scHi-C":
        return "Ulyanov et al. 2021, scHi-C"
    raise ValueError(f"Unknown Hi-C protocol: {row.hic_protocol}")


def _validate_source(source: pd.DataFrame) -> None:
    required = {
        "comparison_id", "source_comparison_id", "analysis_group", "panel_id",
        "region_key", "fish_group", "hic_protocol", "contact_class", "status",
        "estimate_available", "min_count", "min_sep", "n_bootstrap", "cell_cycle",
    }
    assert required.issubset(source.columns), f"Missing source columns: {sorted(required - set(source.columns))}"
    source["estimate_available"] = _as_boolean(source["estimate_available"])
    observed = {
        "rows": len(source),
        "estimable": int(source.estimate_available.sum()),
        "no_valid": int(source.status.eq("no_valid_intersection").sum()),
    }
    if observed != EXPECTED_SCOPE:
        raise SourceNotReadyError(f"Expected {EXPECTED_SCOPE}, observed {observed}")
    _assert_no_jensen(source)
    assert source.comparison_id.is_unique and source.source_comparison_id.is_unique
    assert source.min_count.eq(1).all() and source.min_sep.eq(1).all()
    assert source.n_bootstrap.eq(1000).all()
    assert source.estimate_available.eq(source.status.eq("unique_valid")).all()
    assert source.status.isin(["unique_valid", "no_valid_intersection"]).all()
    assert set(source.analysis_group) == {"mESC", "Drosophila"}

    mesc = source[source.analysis_group.eq("mESC")]
    expected_non_nagano = {("scNanoHi-C", "all"), ("scNanoHi-C", "direct_only"), ("Lee_2023_ESC", "all")}
    for panel, group in mesc.groupby("panel_id", sort=False):
        nagano = group[group.hic_protocol.astype(str).str.startswith("Nagano_scHi-C")]
        other = group[~group.hic_protocol.astype(str).str.startswith("Nagano_scHi-C")]
        assert len(other) == 3, (panel, "expected three non-Nagano comparisons", len(other))
        assert set(zip(other.hic_protocol, other.contact_class)) == expected_non_nagano
        assert len(nagano) == 5, (panel, "expected five Nagano phases", len(nagano))
        phases = [nagano_cell_cycle(row) for _, row in nagano.iterrows()]
        assert len(set(phases)) == 5 and set(phases) == set(NAGANO_PHASES), (panel, phases)
    drosophila = source[source.analysis_group.eq("Drosophila")]
    assert set(zip(drosophila.hic_protocol, drosophila.contact_class)) == {("scHi-C", "all")}


def _original_row(row: pd.Series) -> dict:
    study, fish_group, region = fish_labels(row)
    return {
        "Organism": "Mus musculus (mESC)" if row.analysis_group == "mESC" else "Drosophila melanogaster",
        "Analysis": ORIGINAL_ANALYSIS,
        "FISH dataset": study,
        "FISH group": fish_group,
        "Region": region,
        "Resolution (kbp)": int(row.resolution_kb),
        "Hi-C reference": hic_label(row),
        "Nagano cell-cycle phase": nagano_cell_cycle(row),
        "Hi-C contact class": row.contact_class,
        "Matched depth (pairs/cell)": np.nan,
        "FISH units (n)": int(row.n_fish_units),
        "Hi-C cohort cells (n)": int(row.n_hic_cells),
        "Hi-C cells used (n)": int(row.n_hic_cells),
        "r_c (nm)": row.rc_nm,
        "r_c 95% CI lower (nm)": row.rc_ci_low_nm,
        "r_c 95% CI upper (nm)": row.rc_ci_high_nm,
        "p_c": row.q,
        "p_c 95% CI lower": row.q_ci_low,
        "p_c 95% CI upper": row.q_ci_high,
        "Bootstrap replicates (n)": int(row.n_bootstrap),
        "Unique valid replicates (n)": int(row.n_bootstrap_unique_valid),
        "Status": "Unique valid estimate" if row.status == "unique_valid" else "No valid intersection",
        "Comparison ID": row.comparison_id,
    }


def load_original_source() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not SOURCE.is_file():
        raise SourceNotReadyError(f"Missing rebuilt source: {SOURCE}")
    source = pd.read_csv(SOURCE)
    _validate_source(source)
    is_nagano = source.hic_protocol.astype(str).str.startswith("Nagano_scHi-C")
    is_li_all_pairs = source.hic_protocol.eq("scNanoHi-C") & source.contact_class.eq("all")
    keep = (~is_nagano | source.cell_cycle.eq("G1")) & ~is_li_all_pairs
    retained = source[keep].copy()
    assert len(retained) == 28
    assert int(is_li_all_pairs.sum()) == 8
    assert not (retained.hic_protocol.eq("scNanoHi-C") & retained.contact_class.eq("all")).any()
    nagano_g1 = retained[retained.hic_protocol.astype(str).str.startswith("Nagano_scHi-C")]
    assert len(nagano_g1) == 8 and nagano_g1.cell_cycle.eq("G1").all()
    assert nagano_g1.n_hic_cells.eq(404).all()
    assert not retained.hic_protocol.astype(str).str.startswith("Nagano_scHi-C").any() or retained.loc[
        retained.hic_protocol.astype(str).str.startswith("Nagano_scHi-C"), "cell_cycle"
    ].eq("G1").all()
    table = pd.DataFrame([_original_row(row) for _, row in retained.iterrows()], columns=COLUMNS)
    assert not table["Comparison ID"].str.contains("jensen", case=False, regex=False).any()
    return source, table


def verification_files() -> dict[str, Path]:
    files = {
        "matched_bootstrap": CACHE / "matched_recovery_bootstrap_replicates.csv.gz",
        "new_bootstrap": CACHE / "new_bootstrap_replicates.csv.gz",
        "matched_curves": CACHE / "matched_recovery_original_curves.csv",
        "new_curves": CACHE / "new_original_curves.csv",
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise SourceNotReadyError("Missing supplementary verification files: " + "; ".join(missing))
    return files


def verify_against_saved_analysis(source: pd.DataFrame) -> dict:
    """Recompute every original intersection and bootstrap summary from saved roots."""
    files = verification_files()
    replicates = pd.concat(
        [pd.read_csv(files["matched_bootstrap"]), pd.read_csv(files["new_bootstrap"])],
        ignore_index=True,
    )
    curves = pd.concat(
        [pd.read_csv(files["matched_curves"]), pd.read_csv(files["new_curves"])],
        ignore_index=True,
    )
    keys = set(source.source_comparison_id)
    replicates = replicates[replicates.comparison_id.isin(keys)].copy()
    curves = curves[curves.comparison_id.isin(keys)].copy()
    # Matched caches also retain MC=2 comparisons used elsewhere; exclude them here.
    assert len(replicates) == 68_000 and replicates.comparison_id.nunique() == 68
    assert set(curves.comparison_id) == keys

    for _, row in source.iterrows():
        key = row.source_comparison_id
        rep = replicates[replicates.comparison_id.eq(key)]
        assert len(rep) == 1000, (key, "bootstrap roots", len(rep))
        if "bootstrap" in rep.columns:
            assert rep.bootstrap.is_unique
            assert np.array_equal(np.sort(rep.bootstrap.to_numpy(int)), np.arange(1000)), key
        counts = rep.status.value_counts()
        assert int(counts.get("unique_valid", 0)) == row.n_bootstrap_unique_valid
        assert int(counts.get("no_valid_intersection", 0)) == row.n_bootstrap_no_valid
        assert int(counts.get("nonunique_valid", 0)) == row.n_bootstrap_nonunique
        assert counts.sum() == 1000
        assert_close(len(rep[rep.status.eq("unique_valid")]) / 1000,
                     row.unique_valid_fraction, f"{key} unique-valid fraction")

        valid = rep[rep.status.eq("unique_valid")]
        invalid = rep[~rep.status.eq("unique_valid")]
        assert np.isfinite(valid.rc_nm.to_numpy(float)).all()
        assert np.isfinite(valid.q.to_numpy(float)).all()
        assert invalid.rc_nm.isna().all() and invalid.q.isna().all(), key
        if "n_valid_intersections" in rep.columns:
            assert valid.n_valid_intersections.eq(1).all(), key
            assert rep[rep.status.eq("no_valid_intersection")].n_valid_intersections.eq(0).all(), key

        for value_column, prefix in (("rc_nm", "rc"), ("q", "q")):
            values = valid[value_column].to_numpy(float)
            if len(values) >= 2:
                mean = values.mean()
                sd = values.std(ddof=1)
                low, high = np.percentile(values, [2.5, 97.5])
            else:
                mean = sd = low = high = np.nan
            expected = (
                [row.bootstrap_rc_mean_nm, row.bootstrap_rc_sd_nm, row.rc_ci_low_nm, row.rc_ci_high_nm]
                if value_column == "rc_nm"
                else [row.bootstrap_q_mean, row.bootstrap_q_sd, row.q_ci_low, row.q_ci_high]
            )
            for label, actual, target in zip(("mean", "SD", "CI low", "CI high"), (mean, sd, low, high), expected):
                assert_close(actual, target, f"{key} {value_column} {label}")

        curve = curves[curves.comparison_id.eq(key)].sort_values("radius_nm")
        assert curve.radius_nm.is_unique, (key, "duplicate original-curve radius")
        expected_radii = np.asarray([float(value) for value in str(row.radii_nm).split(";")])
        assert len(curve) == len(expected_radii), (key, "original-curve length", len(curve))
        assert np.allclose(curve.radius_nm.to_numpy(float), expected_radii, rtol=0, atol=1e-12), key
        result = solve_all_intersections(curve.radius_nm.to_numpy(), curve.q2.to_numpy(), curve.q3.to_numpy())
        if result.unique_valid_point:
            status, rc, pc = "unique_valid", result.point_estimate.radius, result.point_estimate.q
        elif len(result.valid_intersections) == 0:
            status, rc, pc = "no_valid_intersection", np.nan, np.nan
        else:
            status, rc, pc = "nonunique_valid", np.nan, np.nan
        assert status == row.status, (key, status, row.status)
        assert_close(rc, row.rc_nm, f"{key} original r_c")
        assert_close(pc, row.q, f"{key} original p_c")
        assert len(result.intersections) == row.n_intersections, key
        assert len(result.valid_intersections) == row.n_valid_intersections, key
        assert result.n_nonfinite_segments == row.n_nonfinite_segments, key

    unavailable = source[~source.estimate_available]
    assert unavailable.status.eq("no_valid_intersection").all()
    assert unavailable.rc_nm.isna().all() and unavailable.q.isna().all()
    report = {
        "original_comparisons_verified": len(source),
        "original_intersections_verified": len(source),
        "original_bootstrap_roots_verified": int(source.n_bootstrap.sum()),
        "original_estimable": int(source.estimate_available.sum()),
        "original_no_valid": len(unavailable),
    }
    print(f"Verified {len(source)} original intersections and {source.n_bootstrap.sum():,} bootstrap roots.", flush=True)
    return report


def depth_replicate_path() -> Path:
    candidates = (
        SOURCE_DATA / "fig3b_depth_bootstrap_replicates.csv.gz",
        DEPTH_CACHE / "fig3b_depth_bootstrap_replicates.csv.gz",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise SourceNotReadyError("Missing Figure 3b depth-matched bootstrap replicates: " + "; ".join(map(str, candidates)))


def _depth_base_source(source: pd.DataFrame, dataset: str) -> pd.Series:
    base = source[source.panel_id.eq("murphy")]
    if dataset == "Nagano_2017_scHi-C_G1":
        selected = base[base.hic_protocol.astype(str).str.startswith("Nagano_scHi-C") & base.cell_cycle.eq("G1")]
    elif dataset == "Li_2023_scNanoHi-C_direct":
        selected = base[base.hic_protocol.eq("scNanoHi-C") & base.contact_class.eq("direct_only")]
    elif dataset == "Lee_2023_scHi-C":
        selected = base[base.hic_protocol.eq("Lee_2023_ESC") & base.contact_class.eq("all")]
    else:
        raise ValueError(dataset)
    assert len(selected) == 1, (dataset, len(selected))
    return selected.iloc[0]


def prepare_depth_rows(source: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    estimates = pd.read_csv(DEPTH_ESTIMATES)
    assert set(estimates.dataset) == set(DEPTH_DATASETS) and len(estimates) == 3
    assert estimates.dataset.is_unique and estimates.success.all()
    assert estimates.depth.eq(12).all() and estimates.depth_status.eq("downsampled").all()
    assert estimates.n_bootstrap.eq(10_000).all()
    manifest = json.loads(DEPTH_ANALYSIS_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and manifest["n_bootstrap"] == 10_000
    assert manifest["target_depth_unique_offdiagonal_valid_pairs_per_cell"] == 12
    assert manifest["seed_base"] == 20261218
    assert manifest["min_count"] == 1 and manifest["min_separation_bins"] == 1
    fish_cache = DEPTH_CACHE / "murphy_fish_count_tables.npz"
    assert _sha256(fish_cache) == manifest["fish_reference"]["sha256"]
    assert manifest["fish_reference"]["n_traces_total"] == 26_128

    replicate_path = depth_replicate_path()
    replicates = pd.read_csv(replicate_path)
    assert len(replicates) == 30_000
    assert set(replicates.dataset) == set(DEPTH_DATASETS)
    rows, details = [], {}
    for dataset in DEPTH_DATASETS:
        estimate = estimates[estimates.dataset.eq(dataset)].iloc[0]
        total, used = EXPECTED_DEPTH_CELLS[dataset]
        assert (int(estimate.n_cells_total), int(estimate.n_cells)) == (total, used)
        cache_path = DEPTH_CACHE / f"{dataset}_matrices.npz"
        assert _sha256(cache_path) == estimate.cache_sha256
        rep = replicates[replicates.dataset.eq(dataset)].copy()
        assert len(rep) == 10_000
        assert np.array_equal(np.sort(rep.bootstrap.to_numpy(int)), np.arange(10_000))
        accepted = rep[rep.status.eq("unique_valid")]
        no_valid = rep[rep.status.eq("no_valid_intersection")]
        nonunique = rep[rep.status.eq("nonunique_valid")]
        assert len(accepted) == int(estimate.n_unique_valid)
        assert len(no_valid) == int(estimate.n_no_valid_intersection)
        assert len(nonunique) == int(estimate.n_nonunique_valid)
        assert len(nonunique) == 0
        assert np.isfinite(accepted.r_c_nm).all() and np.isfinite(accepted.p_c).all()
        assert rep[~rep.status.eq("unique_valid")].r_c_nm.isna().all()
        assert rep[~rep.status.eq("unique_valid")].p_c.isna().all()
        summaries = {
            "n_bootstrap": 10_000,
            "n_unique_valid": int(len(accepted)),
            "n_no_valid_intersection": int(len(no_valid)),
            "n_nonunique_valid": int(len(nonunique)),
            "bootstrap_acceptance": float(len(accepted) / 10_000),
            "r_c_bootstrap_mean_nm": float(accepted.r_c_nm.mean()),
            "r_c_bootstrap_sd_nm": float(accepted.r_c_nm.std(ddof=1)),
            "p_c_bootstrap_mean": float(accepted.p_c.mean()),
            "p_c_bootstrap_sd": float(accepted.p_c.std(ddof=1)),
            "r_c_ci95_lo": float(accepted.r_c_nm.quantile(0.025)),
            "r_c_ci95_hi": float(accepted.r_c_nm.quantile(0.975)),
            "p_c_ci95_lo": float(accepted.p_c.quantile(0.025)),
            "p_c_ci95_hi": float(accepted.p_c.quantile(0.975)),
        }
        for key, actual in summaries.items():
            assert_close(actual, estimate[key], f"{dataset} {key}")

        base = _depth_base_source(source, dataset)
        native = manifest["native_point_regressions"][dataset]
        assert int(native["n_cells"]) == total
        assert_close(native["r_c_nm"], base.rc_nm, f"{dataset} native r_c")
        assert_close(native["p_c"], base.q, f"{dataset} native p_c")
        row = _original_row(base)
        row.update({
            "Analysis": DEPTH_ANALYSIS,
            "Matched depth (pairs/cell)": 12,
            "Hi-C cohort cells (n)": total,
            "Hi-C cells used (n)": used,
            "r_c (nm)": float(estimate.r_c_nm),
            "r_c 95% CI lower (nm)": summaries["r_c_ci95_lo"],
            "r_c 95% CI upper (nm)": summaries["r_c_ci95_hi"],
            "p_c": float(estimate.p_c),
            "p_c 95% CI lower": summaries["p_c_ci95_lo"],
            "p_c 95% CI upper": summaries["p_c_ci95_hi"],
            "Bootstrap replicates (n)": 10_000,
            "Unique valid replicates (n)": len(accepted),
            "Status": "Unique valid estimate",
            "Comparison ID": f"DepthMatched|{dataset}|Murphy_HoxA|12_pairs_per_cell",
        })
        assert int(row["FISH units (n)"]) == 26_128
        rows.append(row)
        details[dataset] = {
            "total_cells": total,
            "used_cells": used,
            "target_depth_unique_offdiagonal_valid_pairs_per_cell": 12,
            "r_c_nm": float(estimate.r_c_nm),
            "p_c": float(estimate.p_c),
            "native_r_c_nm": float(native["r_c_nm"]),
            "native_p_c": float(native["p_c"]),
            "recomputed": summaries,
            "matrix_cache_sha256": estimate.cache_sha256,
        }
    table = pd.DataFrame(rows, columns=COLUMNS)
    report = {
        "rows": 3,
        "bootstrap_roots_verified": len(replicates),
        "replicate_source": _relative(replicate_path),
        "datasets": details,
    }
    print("Verified 3 depth-matched intersections and 30,000 depth-bootstrap roots.", flush=True)
    return table, report


def combine_tables(original: pd.DataFrame, depth: pd.DataFrame) -> pd.DataFrame:
    mesc_mask = original.Organism.eq("Mus musculus (mESC)")
    drosophila = original[~mesc_mask]
    mesc = original[mesc_mask]
    assert len(drosophila) == 4 and len(mesc) == 24
    # Match the corrected manuscript table: Drosophila first, then mESC, then matched rows.
    table = pd.concat([drosophila, mesc, depth], ignore_index=True)
    assert len(table) == 31 and len(original) == 28 and len(depth) == 3
    assert table.Analysis.value_counts().to_dict() == {ORIGINAL_ANALYSIS: 28, DEPTH_ANALYSIS: 3}
    assert table.Status.eq("Unique valid estimate").all()
    nagano = table["Hi-C reference"].str.startswith("Nagano")
    assert table.loc[nagano, "Nagano cell-cycle phase"].eq("G1").all()
    assert table.loc[nagano, "Hi-C cohort cells (n)"].eq(404).all()
    assert table.loc[~nagano, "Nagano cell-cycle phase"].isna().all()
    assert table["Comparison ID"].is_unique
    return table


def clean_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def write_workbook(table: pd.DataFrame) -> None:
    n_pairs = len(table)
    n_estimable = int(table["Status"].eq("Unique valid estimate").sum())
    n_no_valid = int(table["Status"].eq("No valid intersection").sum())
    files = verification_files()
    wb = Workbook()
    ws = wb.active
    ws.title = "Pairwise estimates"
    ws.sheet_view.showGridLines = False
    ncols = len(COLUMNS)
    last_col = get_column_letter(ncols)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncols)
    ws.cell(1, 1, "Supplementary Table S1. Capture-radius and contact-recovery estimates")
    ws.cell(1, 1).font = Font(name=FONT, size=15, bold=True, color=ACCENT)
    ws.cell(1, 1).alignment = Alignment(vertical="center")
    ws.row_dimensions[1].height = 26
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=ncols)
    ws.cell(2, 1, "28 original full-cohort comparisons (Nagano G1 only) + 3 depth-matched HoxA comparisons | "
                  "MC = 1 | minimum separation = 1 | 95% bootstrap percentile CIs")
    ws.cell(2, 1).font = Font(name=FONT, size=10, italic=True, color="52636D")
    ws.cell(2, 1).alignment = Alignment(vertical="center")
    ws.row_dimensions[2].height = 21

    header_row = 4
    for col, name in enumerate(COLUMNS, 1):
        cell = ws.cell(header_row, col, name)
        cell.font = Font(name=FONT, size=9, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=ACCENT)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[header_row].height = 42
    thin = Side(style="thin", color=GRID)
    previous_group = None
    band = False
    for row_index, (_, row) in enumerate(table.iterrows(), header_row + 1):
        group = (row["Organism"], row["Analysis"], row["FISH dataset"], row["FISH group"], row["Region"])
        if group != previous_group:
            band = not band
            previous_group = group
        for col_index, name in enumerate(COLUMNS, 1):
            cell = ws.cell(row_index, col_index, clean_value(row[name]))
            cell.font = Font(name=FONT, size=9, color="1C2529")
            cell.alignment = Alignment(vertical="center", wrap_text=name in {
                "Analysis", "FISH group", "Region", "Hi-C reference", "Nagano cell-cycle phase", "Status"
            })
            cell.border = Border(bottom=thin)
            if row["Status"] != "Unique valid estimate":
                cell.fill = PatternFill("solid", fgColor=PALE_RED)
            elif row["Analysis"] == DEPTH_ANALYSIS:
                cell.fill = PatternFill("solid", fgColor=PALE_GREEN)
            elif band:
                cell.fill = PatternFill("solid", fgColor=PALE_BLUE)
        ws.row_dimensions[row_index].height = 31

    first_data, last_data = header_row + 1, header_row + len(table)
    for name in ("r_c (nm)", "r_c 95% CI lower (nm)", "r_c 95% CI upper (nm)"):
        index = COLUMNS.index(name) + 1
        for row_index in range(first_data, last_data + 1):
            ws.cell(row_index, index).number_format = "0.00"
            ws.cell(row_index, index).alignment = Alignment(horizontal="right", vertical="center")
    for name in ("p_c", "p_c 95% CI lower", "p_c 95% CI upper"):
        index = COLUMNS.index(name) + 1
        for row_index in range(first_data, last_data + 1):
            ws.cell(row_index, index).number_format = "0.0000"
            ws.cell(row_index, index).alignment = Alignment(horizontal="right", vertical="center")
    for name in ("Resolution (kbp)", "Matched depth (pairs/cell)", "FISH units (n)", "Hi-C cohort cells (n)",
                 "Hi-C cells used (n)", "Bootstrap replicates (n)", "Unique valid replicates (n)"):
        index = COLUMNS.index(name) + 1
        for row_index in range(first_data, last_data + 1):
            ws.cell(row_index, index).number_format = "#,##0"
            ws.cell(row_index, index).alignment = Alignment(horizontal="right", vertical="center")

    comments = {
        "Analysis": "Original full cohort or Figure 3b depth-matched analysis at 12 unique off-diagonal valid pairs per cell.",
        "r_c (nm)": "Capture radius from the original pooled additive-count Pairs–triples intersection; not a bootstrap mean.",
        "p_c": "Operational contact recovery at the pooled intersection; not a direct biochemical ligation probability.",
        "Matched depth (pairs/cell)": "Exact downsampled depth for Figure 3b rows; blank for original full-cohort rows.",
        "Hi-C cohort cells (n)": "Total full cohort before depth-eligibility filtering. Every displayed Nagano row starts from exactly 404 G1 cells.",
        "Hi-C cells used (n)": "Cells entering the estimate. Equal to cohort size for original rows; eligible cells for depth-matched rows.",
        "r_c 95% CI lower (nm)": "2.5th percentile of accepted whole-cell bootstrap r_c estimates.",
        "r_c 95% CI upper (nm)": "97.5th percentile of accepted whole-cell bootstrap r_c estimates.",
        "p_c 95% CI lower": "2.5th percentile of accepted whole-cell bootstrap p_c estimates.",
        "p_c 95% CI upper": "97.5th percentile of accepted whole-cell bootstrap p_c estimates.",
        "Nagano cell-cycle phase": "Only G1 is displayed. All other Nagano phases remain in the immutable 68-row source but are excluded from this table.",
        "Unique valid replicates (n)": "Intervals and SDs are conditional on replicates with exactly one valid intersection.",
        "Status": "Every displayed row has one unique valid pooled intersection; no-valid source rows excluded by the corrected table scope are not displayed.",
    }
    for name, text in comments.items():
        ws.cell(header_row, COLUMNS.index(name) + 1).comment = Comment(text, "Kimi")
    widths = {
        "Organism": 24, "Analysis": 28, "FISH dataset": 22, "FISH group": 22, "Region": 32,
        "Resolution (kbp)": 12, "Hi-C reference": 37, "Nagano cell-cycle phase": 20,
        "Hi-C contact class": 16, "Matched depth (pairs/cell)": 17, "FISH units (n)": 13,
        "Hi-C cohort cells (n)": 15, "Hi-C cells used (n)": 14,
        "r_c (nm)": 12, "r_c 95% CI lower (nm)": 15, "r_c 95% CI upper (nm)": 15,
        "p_c": 11, "p_c 95% CI lower": 14, "p_c 95% CI upper": 14,
        "Bootstrap replicates (n)": 14, "Unique valid replicates (n)": 15,
        "Status": 24, "Comparison ID": 72,
    }
    for index, name in enumerate(COLUMNS, 1):
        ws.column_dimensions[get_column_letter(index)].width = widths[name]
    ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A{header_row}:{last_col}{last_data}"
    ws.print_title_rows = f"1:{header_row}"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.page_margins.left = ws.page_margins.right = 0.25
    ws.page_margins.top = ws.page_margins.bottom = 0.45
    ws.oddFooter.center.text = "Page &P of &N"
    ws.oddFooter.center.size = 8
    ws.oddFooter.center.font = FONT

    notes = wb.create_sheet("Notes")
    notes.sheet_view.showGridLines = False
    notes.merge_cells("A1:B1")
    notes["A1"] = "Supplementary Table S1 — definitions, scope, and reproduction"
    notes["A1"].font = Font(name=FONT, size=15, bold=True, color=ACCENT)
    notes.row_dimensions[1].height = 27
    entries = [
        ("Scope", f"{n_pairs} displayed rows: 28 original full-cohort comparisons plus three Figure 3b "
                  f"depth-matched Murphy HoxA comparisons. {n_estimable} rows have unique valid estimates; "
                  f"{n_no_valid} no-valid rows are displayed. The immutable 68-row source is verified before filtering."),
        ("Nagano G1", "Only Nagano G1 is displayed. Every original and depth-matched Nagano row starts from exactly "
                      "404 QC-passing G1 cells. The other four phases remain unchanged in the 68-row source and are not mixed into this table."),
        ("Depth matching", "Nagano G1, Li direct-only, and Lee ESC cells with at least 12 unique off-diagonal valid HoxA read pairs "
                           "were retained and downsampled exactly without replacement to 12 pairs. Total/used cells are 404/49, 288/27, "
                           "and 94/50. All three use the same 26,128-trace Murphy FISH reference."),
        ("Point estimates", "r_c and p_c are obtained from pooled additive-count intersections, not bootstrap means. p_c denotes operational "
                            "contact recovery, not a direct biochemical ligation probability."),
        ("Confidence intervals", "Original intervals use 1,000 whole-FISH-unit and whole-Hi-C-cell bootstrap repetitions. Depth-matched intervals "
                                 "use 10,000 repetitions. Limits are the 2.5th and 97.5th percentiles conditional on a unique valid intersection."),
        ("Depth bootstrap", "FISH traces are resampled independently within each Murphy accession and shared across protocols; Hi-C cells are "
                            "resampled independently within each protocol. Seed base: 20261218. Acceptance counts include all repetitions."),
        ("Blank numerical cells", "Original rows have blank matched-depth cells. Blank phase cells are not applicable to non-Nagano references; "
                                  "the retained G1 phase is also stated in the Nagano Hi-C reference label."),
        ("Contact classes", "Only Li scNanoHi-C direct_only comparisons are displayed; all eight Li all-pairs comparisons are excluded. "
                            "Other protocols use all contacts. MC = 2, alternative Dip fits, and Correlation optima are not mixed into this table."),
        ("Primary original source", _relative(SOURCE)),
        ("Saved original curves", _relative(files["matched_curves"]) + " ; " + _relative(files["new_curves"])),
        ("Saved original bootstrap roots", _relative(files["matched_bootstrap"]) + " ; " + _relative(files["new_bootstrap"])),
        ("Depth estimates and metadata", _relative(DEPTH_ESTIMATES) + " ; " + _relative(DEPTH_ANALYSIS_MANIFEST)),
        ("Depth bootstrap roots", _relative(DEPTH_CACHE / "fig3b_depth_bootstrap_replicates.csv.gz") + " ; packaged cache; the exporter "
                                         "prefers results/source_data/fig3b_depth_bootstrap_replicates.csv.gz when present"),
        ("Reproduction", "Run supplementary_table_contacts_n_pairs.ipynb in the repository root"),
        ("Optional full recomputation", "python supplementary_table_contacts_n_pairs.py --recompute-depth"),
        ("Validation without rewriting", "python supplementary_table_contacts_n_pairs.py --check-only"),
    ]
    for row_index, (label, value) in enumerate(entries, 3):
        notes.cell(row_index, 1, label)
        notes.cell(row_index, 2, value)
        notes.cell(row_index, 1).font = Font(name=FONT, size=10, bold=True, color=ACCENT)
        notes.cell(row_index, 2).font = Font(name=FONT, size=10, color="1C2529")
        notes.cell(row_index, 1).alignment = Alignment(vertical="top", wrap_text=True)
        notes.cell(row_index, 2).alignment = Alignment(vertical="top", wrap_text=True)
        notes.cell(row_index, 1).border = Border(bottom=thin)
        notes.cell(row_index, 2).border = Border(bottom=thin)
        notes.row_dimensions[row_index].height = 48 if len(value) > 150 else 34
    notes.column_dimensions["A"].width = 30
    notes.column_dimensions["B"].width = 118
    notes.freeze_panes = "A3"
    wb.properties.title = "Capture-radius and contact-recovery estimates"
    wb.properties.subject = "Nagano G1 full-cohort and depth-matched Pairs–triples estimates"
    wb.properties.creator = "Kirill Polovnikov Projects"
    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True
    wb.calculation.calcMode = "auto"
    wb.save(XLSX_OUTPUT)


def latex_escape(value: str) -> str:
    mapping = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "–": "--", "—": "---", "×": r"$\times$", "→": r"$\rightarrow$",
    }
    return "".join(mapping.get(char, char) for char in str(value))


def write_latex(table: pd.DataFrame) -> None:
    n_estimable = int(table["Status"].eq("Unique valid estimate").sum())
    n_no_valid = len(table) - n_estimable
    header = (
        "FISH dataset & Region & Res. & Hi-C reference & $n_{\\mathrm{FISH}}$ & "
        "$n_{\\mathrm{Hi\\mbox{-}C}}$ & $r_c$ & 95\\% CI & $p_c$ & 95\\% CI & Valid \\\\"
    )
    second_header = "& & (kbp) & & & & (nm) & & & & replicates \\\\"
    lines = [
        "\\begin{landscape}", "\\begingroup", "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.2pt}", "\\renewcommand{\\arraystretch}{1.16}",
        "\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{29mm}",
        "                        >{\\raggedright\\arraybackslash}p{25mm}",
        "                        r",
        "                        >{\\raggedright\\arraybackslash}p{30mm}",
        "                        >{\\raggedright\\arraybackslash}p{10mm}",
        "                        r r r r c r c r@{}}",
        "\\caption{Pairs--triples estimates of capture radius $r_c$ and operational contact recovery $p_c$ "
        "for 28 original full-cohort FISH--Hi-C comparisons, with Nagano restricted to G1, and three "
        f"depth-matched Murphy HoxA comparisons ({n_estimable} estimable; {n_no_valid} with no valid original intersection).}}",
        "\\label{tab:supp_pairwise_rc_pc}\\\\", "\\toprule", header, second_header, "\\midrule", "\\endfirsthead",
        "\\multicolumn{13}{l}{\\tablename\\ \\thetable\\ -- continued from previous page}\\\\",
        "\\toprule", header, second_header, "\\midrule", "\\endhead",
        "\\midrule", "\\multicolumn{13}{r@{}}{\\textit{Continued on next page}}\\\\", "\\endfoot",
        "\\bottomrule", "\\endlastfoot",
    ]
    current_organism = current_analysis = None
    for _, row in table.iterrows():
        if row["Organism"] != current_organism:
            if current_organism is None:
                lines.append("\\addlinespace[2pt]")
            current_organism = row["Organism"]
            current_analysis = None
            organism = "\\textit{Mus musculus} (mESC)" if current_organism.startswith("Mus") else "\\textit{Drosophila melanogaster}"
            lines.append(f"\\multicolumn{{13}}{{l}}{{\\textbf{{{organism}}}}}\\\\")
        if row["Analysis"] != current_analysis:
            current_analysis = row["Analysis"]
            lines.extend([f"\\multicolumn{{13}}{{l}}{{\\textit{{{latex_escape(current_analysis)}}}}}\\\\", "\\addlinespace[1pt]"])
        fish = f"{row['FISH dataset']}, {row['FISH group']}"
        used = int(row["Hi-C cells used (n)"])
        total = int(row["Hi-C cohort cells (n)"])
        # Preserve the supplied Drosophila used/total notation; all other original
        # rows show one full-cohort count and matched rows show cells used.
        hic_cells = f"{used:,}/{total:,}" if row["Organism"].startswith("Drosophila") else f"{used:,}"
        prefix = [
            latex_escape(fish), latex_escape(row["Region"]), str(row["Resolution (kbp)"]),
            latex_escape(row["Hi-C reference"]), f"{row['FISH units (n)']:,}", hic_cells,
        ]
        valid = f"{int(row['Unique valid replicates (n)']):,}/{int(row['Bootstrap replicates (n)']):,}"
        lines.append(f"% pair: {row['Comparison ID']}")
        if row["Status"] == "Unique valid estimate":
            estimates = [
                f"{row['r_c (nm)']:.2f}",
                f"[{row['r_c 95% CI lower (nm)']:.2f}, {row['r_c 95% CI upper (nm)']:.2f}]",
                f"{row['p_c']:.4f}",
                f"[{row['p_c 95% CI lower']:.4f}, {row['p_c 95% CI upper']:.4f}]",
            ]
            lines.append(" & ".join(prefix + estimates + [valid]) + " \\\\")
        else:
            lines.append(" & ".join(prefix) + " & \\multicolumn{4}{c}{No valid intersection} & " + valid + " \\\\")
    lines.extend([
        "\\addlinespace[2pt]", "\\end{longtable}", "\\vspace{-0.5em}",
        "\\noindent\\parbox{\\linewidth}{\\footnotesize Res., genomic resolution; Valid, accepted/total "
        "bootstrap repetitions. Original comparisons use 1{,}000 repetitions and depth-matched comparisons "
        "use 10{,}000. Nagano is G1 only, with exactly 404 total cells in every Nagano row. Depth-matched "
        "total/used cells are 404/49 (Nagano), 288/27 (Li direct-only), and 94/50 (Lee ESC). Intervals are "
        "2.5th/97.5th percentiles conditional on a unique valid intersection. $p_c$ is operational contact "
        "recovery, not a direct biochemical ligation probability.}",
        "\\endgroup", "\\end{landscape}", "",
    ])
    TEX_OUTPUT.write_text("\n".join(lines), encoding="utf-8")


def _source_file_record(path: Path) -> dict:
    return {"path": _relative(path), "bytes": path.stat().st_size, "sha256": _sha256(path)}


def write_outputs(table: pd.DataFrame, original_report: dict, depth_report: dict) -> None:
    """Write the two deliverables (.xlsx and .tex) into the existing results/tables directory."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_workbook(table)
    write_latex(table)


def _assert_cell(actual, target, label: str) -> None:
    target = clean_value(target)
    if target is None:
        assert pd.isna(actual), (label, actual, target)
    elif isinstance(target, float):
        assert_close(actual, target, label)
    else:
        assert actual == target, (label, actual, target)


def validate_outputs(table: pd.DataFrame) -> None:
    outputs = (XLSX_OUTPUT, TEX_OUTPUT)
    for path in outputs:
        assert path.is_file(), f"Missing deliverable: {path}"
    wb = load_workbook(XLSX_OUTPUT, data_only=False)
    assert wb.sheetnames == ["Pairwise estimates", "Notes"]
    ws = wb["Pairwise estimates"]
    assert ws.max_row == 4 + len(table) and ws.max_column == len(COLUMNS)
    assert [ws.cell(4, col).value for col in range(1, len(COLUMNS) + 1)] == COLUMNS
    for row_offset, (_, expected) in enumerate(table.iterrows(), 5):
        for col, name in enumerate(COLUMNS, 1):
            _assert_cell(ws.cell(row_offset, col).value, expected[name], f"XLSX row {row_offset} {name}")
    formula_cells = [f"{sheet.title}!{cell.coordinate}" for sheet in wb for row in sheet.iter_rows() for cell in row
                     if isinstance(cell.value, str) and cell.value.startswith("=")]
    assert not formula_cells

    tex = TEX_OUTPUT.read_text(encoding="utf-8")
    n_no_valid = int(table["Status"].eq("No valid intersection").sum())
    assert tex.count("% pair:") == len(table)
    assert tex.count("\\multicolumn{4}{c}{No valid intersection}") == n_no_valid
    assert "Nagano is G1 only" in tex and "404 total" in tex and "10{,}000" in tex
    assert "\\begin{longtable}" in tex and "\\end{longtable}" in tex
    assert "\\begin{landscape}" in tex and "\\end{landscape}" in tex
    assert tex.count("\\endfirsthead") == 1 and tex.count("\\endhead") == 1

    print(f"Validated {len(table)} XLSX and matching LaTeX rows "
          f"({len(table) - n_no_valid - int((table.Analysis == DEPTH_ANALYSIS).sum())} original + "
          f"{int((table.Analysis == DEPTH_ANALYSIS).sum())} matched).", flush=True)
    for path in outputs:
        print(f"{path.name}: {path}", flush=True)


def recompute_depth() -> None:
    command = [sys.executable, str(HERE / "run_fig3b_depth_normalization.py"), "--n-bootstrap", "10000"]
    subprocess.run(command, cwd=ROOT, check=True)
    shutil.copy2(SOURCE_DATA / "fig3b_depth_bootstrap_replicates.csv.gz",
                 DEPTH_CACHE / "fig3b_depth_bootstrap_replicates.csv.gz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-only", action="store_true",
                        help="Verify packaged sources and existing deliverables without rewriting them.")
    action.add_argument("--recompute-depth", action="store_true",
                        help="Rerun Figure 3b with exactly 10,000 repetitions before verifying and exporting.")
    args = parser.parse_args()
    if args.recompute_depth:
        recompute_depth()
    try:
        source, original = load_original_source()
        if not DEPTH_ESTIMATES.is_file() or not DEPTH_ANALYSIS_MANIFEST.is_file():
            raise SourceNotReadyError("Depth-matched estimates or analysis manifest is missing")
        original_report = verify_against_saved_analysis(source)
        depth, depth_report = prepare_depth_rows(source)
        table = combine_tables(original, depth)
    except SourceNotReadyError as exc:
        parser.exit(2, f"Source is not ready; no deliverables were written. {exc}\n")
    if not args.check_only:
        write_outputs(table, original_report, depth_report)
    validate_outputs(table)
    if args.check_only:
        print("Check-only verification passed; no deliverable was rewritten.", flush=True)


if __name__ == "__main__":
    main()
