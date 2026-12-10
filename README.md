# Pair-triples: Effective contact recovery and contact radius radius estimation from single-cell FISH and single-cell Hi-C

This repository contains analysis code and figure notebooks for comparing graph-theoretic
contact statistics from single-cell multiplexed DNA-FISH and single-cell Hi-C. Their
agreement is used to estimate a physical interaction radius `r_c` and operational contact
recovery `p_c` in Drosophila and mouse embryonic stem cells.

## Repository structure

```
.
├── notebooks/            # Preprocessing, analysis, and figure notebooks
├── src/
│   ├── analysis/         # FISH parsing, graph estimators, recovery, and preprocessing
│   ├── figures/          # Figure scripts, shared style, fonts, and organism icons
│   ├── vendor/           # Pinned third-party estimator with license and provenance
│   └── download_raw_data.sh  # Checksum-verified GitHub/Zenodo downloader
├── data/                 # Local only: raw inputs and unified processed outputs
│   ├── raw/              # Downloaded source files
│   └── processed/        # Coordinate payloads, graph tables, and analysis caches
└── results/              # Local only: figures and plotted source data
```

`data/`, legacy download directories, and `results/` are ignored by Git. Code, notebooks,
and small source assets are versioned; raw data and generated results are not.

## Data availability and preprocessing

All source datasets are publicly available. The main providers are:

| Dataset | Modality | Public source |
|---|---|---|
| Mateo et al. 2019 (Drosophila BX-C) | ORCA DNA-FISH | GitHub `MinheeparkLab/BXC-ORCA-data` |
| Ulianov et al. 2021 (Drosophila) | single-cell Hi-C | GEO `GSE131811` |
| Nagano et al. 2017 (mouse) | single-cell Hi-C | GEO `GSE94489` |
| Li et al. 2023 | scNanoHi-C | GEO `GSE217189` |
| Lee et al. 2023 (mouse mESC/mNPC) | single-cell Hi-C | GEO `GSE210585` |
| Takei et al. 2021 | DNA seqFISH+ | Zenodo `3735329` |
| Huang, Hafner, Murphy, and Jensen FISH studies | multiplexed DNA-FISH | 4D Nucleome |
| Bintu et al. 2018 | multiplexed DNA-FISH | GitHub `BogdanBintu/ChromatinImaging` |

The workbook registry has been replaced by executable instructions. Use
`src/download_raw_data.sh` for the commit-pinned GitHub sources and the Takei Zenodo
archive:

```bash
bash src/download_raw_data.sh fig06         # minimal supplementary-noise inputs
bash src/download_raw_data.sh orca
bash src/download_raw_data.sh bintu
bash src/download_raw_data.sh takei
bash src/download_raw_data.sh all-supported # GitHub, Zenodo, and Springer only
bash src/download_raw_data.sh verify
```

Downloads are written under `data/raw/`; existing files are accepted only after size and
checksum validation. Git LFS pointer files are avoided by using the ORCA media URLs.

**Start with `notebooks/00_preprocessing.ipynb`.** It documents raw-to-processed commands,
expected outputs, validation, and the remaining legacy reference-file requirements. The
supported preprocessing stages are:

```bash
python src/analysis/finalize_processed_data/prepare_processed_data.py fish
python src/analysis/finalize_processed_data/prepare_processed_data.py takei
python src/analysis/finalize_processed_data/prepare_processed_data.py ulyanov
python src/analysis/finalize_processed_data/prepare_processed_data.py nagano
python src/analysis/finalize_processed_data/prepare_processed_data.py scnano
python src/analysis/finalize_processed_data/prepare_processed_data.py lee
python src/analysis/finalize_processed_data/prepare_colleague_data.py all --threads 4
```

All standardized outputs now go directly to `data/processed/`; there is no separate
interim directory. Some historical processed tables and the valid-pair downsampling
experiment do not yet have a complete raw-to-table rebuild command. Notebook 00 identifies
these limitations explicitly rather than presenting an incomplete pipeline as reproducible.

## Software requirements

- Python 3.11+
- Bash, `curl`, and `unzip` for the supported downloader
- Git Bash or WSL on Windows

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
```

Main Figures 3–5 use bundled CMU Serif with Computer Modern math. Supplementary figures
use DejaVu Sans. Fonts and organism icons are bundled under `src/figures/assets/`.

## Reproducing the figures

Each notebook auto-detects the repository root. Main and supplementary figures are written
to `results/figures/`; calibration and synthetic analyses have dedicated subdirectories
under `results/`.

| Order | Notebook | Produces |
|---|---|---|
| 00 | `notebooks/00_preprocessing.ipynb` | Guided downloads, raw-to-processed commands, and validation |
| 01 | `notebooks/01_chromatin_transitivity.ipynb` | Gaussian finite-chain reference and FISH calibration |
| 02 | `notebooks/02_fig3_dros_mouse.ipynb` | `fig3_dros_mouse.{png,pdf,svg}` |
| 03 | `notebooks/03_fig4_alt_methods.ipynb` | `fig4_alt_methods.{png,pdf,svg}` |
| 04 | `notebooks/04_fig5_sensitivity.ipynb` | `fig5_sensitivity.{png,pdf,svg}` |
| 05 | `notebooks/05_sensitivity_synthetic.ipynb` | Synthetic recovery, estimator benchmarks, and sensitivity |
| 06 | `notebooks/06_supplementary_transitivity.ipynb` | Both localization-noise and valid-pair supplementary figures |

Notebook 04 replots saved sensitivity results by default; set `RECOMPUTE_ANALYSIS = True`
to rerun its full design. In notebook 06, `RECOMPUTE_NOISE` and
`RECOMPUTE_VALID_PAIRS` control the two analyses independently. Missing local summaries
trigger the corresponding rebuild automatically. The noise panel (d) reuses the Figure 5
cohort and seeds and validates all 501 saved Bintu recovery records.

Notebooks 01 and 05 retain their publication-scale simulation, bootstrap, and fitting
defaults. Notebook 05 uses the vendored Polovnikov–Starkov estimator pinned to commit
`bef90aa0eaef976e17a79341d4703441b5beb9b4`; no cloning occurs at runtime.

## Main results

- **Cross-modality agreement (Fig. 3).** FISH- and Hi-C-derived graph statistics agree on
  a common physical interaction radius and operational recovery for Drosophila and mESC.
- **Method comparison (Fig. 4).** Pairs–triples recovery, contact-curve dips, and
  FISH–Hi-C correlation provide complementary radius estimates.
- **Robustness (Fig. 5).** Estimates are evaluated under localization noise, reduced cell
  numbers, reduced Hi-C contact depth, and artificial FISH sparsity.

## License

Code is released under the [MIT License](LICENSE). The vendored estimator retains its
upstream license. CMU Serif is distributed under the SIL Open Font License in
`src/figures/assets/OFL.txt`. Source datasets remain under their original providers'
terms.

## Contact

Questions and issues: open a GitHub issue or contact the repository maintainer.
