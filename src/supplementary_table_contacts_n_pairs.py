"""Build and verify the 31-row supplementary r_c/p_c table, writing only two deliverables.

Validates all 68 original intersections, 68,000 original bootstrap roots, and
30,000 depth-matched bootstrap roots, then exports the 28 original and three matched
rows as XLSX and LaTeX into the existing ``results/tables`` directory. The same
pipeline is available as ``notebooks/supplementary_table_contacts_n_pairs.ipynb``.
``--check-only`` performs validation without writing; ``--recompute-depth`` first
reruns Figure 3b with exactly 10,000 repetitions.

Run from anywhere:  python src/supplementary_table_contacts_n_pairs.py [--check-only]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "figures"))

import build_supplementary_pairwise_table as exporter  # noqa: E402


if __name__ == "__main__":
    exporter.main()
