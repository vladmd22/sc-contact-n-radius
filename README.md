# Pair-triples: Effective contact recovery and contact radius radius estimation from multiplex FISH and single-cell Hi-C

This repository accompanies the preprint by Chervinskaya et al. 2026, providing code that compares graph-theoretic contact statistics from single-cell multiplexed DNA-FISH and single-cell Hi-C. Their agreement estimates a physical interaction radius
`r_c` and operational contact recovery `p_c` in Drosophila and mouse embryonic stem cells.

Chervinskaya, A., Mityukov, V., Ulianov, S. V., & Polovnikov, K. E. (2026). Closed, open, and missed: contact transitivity reveals chromatin geometry and recovery efficiency in single-cell Hi-C. *bioRxiv*. https://doi.org/10.64898/2026.12.11.773309

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25413222.svg)](https://doi.org/10.5281/zenodo.25413222)

## Repository structure

```
.
├── notebooks/                       # Preprocessing, analysis, and figure notebooks
├── src/
│   ├── analysis/                    # FISH parsing, graph estimators, recovery, preprocessing
│   ├── figures/                     # Figure scripts, saved estimates, caches, fonts, assets
│   ├── supplementary_table_contacts_n_pairs.py  # Pairs–triples estimates of rc and pc (CLI)
│   ├── vendor/                      # Pinned third-party estimator and license
│   └── download_raw_data.sh          # Optional external raw-data downloader
├── data/processed/                  # Curated figure/table inputs; availible at Zenodo
├── manifests/                       # Release inventory and checksums; availible at Zenodo
└── results/                         # Final figures, source data, and tables; availible at Zenodo
```

## Data availability

All source datasets are public. The main providers are:

| Dataset | Modality | Public source |
|---|---|---|
| Mateo et al. 2019 (Drosophila BX-C) | ORCA DNA-FISH | GitHub `MinheeparkLab/BXC-ORCA-data` |
| Ulianov et al. 2021 (Drosophila) | single-cell Hi-C | GEO `GSE131811` |
| Nagano et al. 2017 (mouse) | single-cell Hi-C | GEO `GSE94489` |
| Li et al. 2023 | scNanoHi-C | GEO `GSE217189` |
| Lee et al. 2023 (mouse mESC/mNPC) | single-cell Hi-C | GEO `GSE210585` |
| Takei et al. 2021 | DNA seqFISH+ | Zenodo `3735329` |
| Huang, Hafner and Murphy, FISH studies | multiplexed DNA-FISH | 4D Nucleome |
| Bintu et al. 2018 | multiplexed DNA-FISH | GitHub `BogdanBintu/ChromatinImaging` |

The Zenodo archive retains only processed numerical inputs required by the default figure and
table commands, together with their final outputs. Raw FISH and scHi-C data are not included.

The optional downloader can retrieve supported public raw inputs into a separate working copy:

```bash
bash src/download_raw_data.sh fig06         # Minimal supplementary-noise inputs
bash src/download_raw_data.sh orca
bash src/download_raw_data.sh bintu
bash src/download_raw_data.sh takei
bash src/download_raw_data.sh all-supported # GitHub, Zenodo, and Springer only
bash src/download_raw_data.sh verify        # Offline size/checksum verification
```

This downloader deliberately does not download 4DN/GEO legacy inputs. A raw-to-processed rerun
therefore requires those source datasets to be obtained separately; they are not silently
substituted by the processed Zenodo archive.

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

Main Figures use bundled CMU Serif with Computer Modern math. Supplementary styles and
organism icons are configured under `src/figures/`; bundled assets are in `src/figures/assets/`.

## Reproducing Supplementary Table S7 Pairs–triples estimates of rc and pc

Run `notebooks/supplementary_table_contacts_n_pairs.ipynb` top to bottom, or use the
command-line driver from the repository root:

```bash
# Validate packaged analyses and export the XLSX and LaTeX deliverables.
python src/supplementary_table_contacts_n_pairs.py

# Validate packaged analyses and existing outputs without rewriting them.
python src/supplementary_table_contacts_n_pairs.py --check-only

# Optional: rerun Figure 3b with exactly 10,000 repetitions before exporting.
python src/supplementary_table_contacts_n_pairs.py --recompute-depth
```

The exporter writes exactly two files
`supplementary_table_rc_pc_all_pairs.{xlsx,tex}` and  into `results/tables/`:

The displayed table has **28 original full-cohort comparisons** plus **three
Figure 3b depth-matched Murphy HoxA comparisons**.

## Reproducing figures

```bash
# Optional: recompute the matched-depth analysis (default: 10,000 repetitions).
python src/figures/run_fig3b_depth_normalization.py --n-bootstrap 10000

# Main figures and plotted source data; packaged caches are sufficient.
python src/figures/build_figure_3.py
python src/figures/build_figure_4.py

# Supplementary sensitivity figure; packaged results are sufficient.
python src/figures/supplementary_sensitivity_analysis.py --plot-only

# Additional supplementary figures; these use Zenodo processed inputs.
python src/figures/supplementary_min_count_recovery.py              # full bootstrap analysis + figure
python src/figures/supplementary_min_count_recovery.py --plot-only  # redraw from saved source data
python src/figures/supplementary_network_statistics.py
python src/figures/supplementary_valid_pairs_transitivity.py
python src/figures/supplementary_noise_transitivity.py
```

### Optional raw-cache rebuild (external raw workspace only)

The curated Zenodo archive does not contain canonical per-cell stores or raw archives. To rebuild
the Figure 3b depth caches, run from a separately prepared raw-data workspace:

```bash
python src/figures/prepare_fig3b_depth_cache.py
```

The script accepts canonical Lee data under `data/processed/schic/`

## Raw-to-processed workflow (external source data required)

The following provenance workflow requires a separate raw-data working copy; the curated Zenodo
archive alone is insufficient. With all source datasets in place, start with
`notebooks/00_preprocessing.ipynb`, or run:

```bash
python src/analysis/finalize_processed_data/prepare_processed_data.py fish
python src/analysis/finalize_processed_data/prepare_processed_data.py takei
python src/analysis/finalize_processed_data/prepare_processed_data.py ulyanov
python src/analysis/finalize_processed_data/prepare_processed_data.py nagano
python src/analysis/finalize_processed_data/prepare_processed_data.py scnano
python src/analysis/finalize_processed_data/prepare_processed_data.py lee
python src/analysis/finalize_processed_data/prepare_colleague_data.py all --threads 4
```

All standardized outputs go to `data/processed/`. The Nagano preprocessing step also exports the
small QC/phase annotation retained in this release. Lee manifest paths written with Windows
separators are normalized internally for portability.

| Order | Notebook | Produces |
|---|---|---|
| 00 | `notebooks/00_preprocessing.ipynb` | Guided downloads, raw-to-processed commands, validation |
| 01 | `notebooks/01_chromatin_transitivity.ipynb` | Gaussian finite-chain reference and FISH calibration |
| 02 | `notebooks/02_fig3_dros_mouse.ipynb` | Figure 3 |
| 03 | `notebooks/03_fig4_alt_methods.ipynb` | Figure 4  |
| 04 | `notebooks/04_figS_sensitivity.ipynb` | Supplementary sensitivity analysis |
| 05 | `notebooks/05_sensitivity_synthetic.ipynb` | Synthetic recovery and estimator benchmarks |
| 06 | `notebooks/06_supplementary_transitivity.ipynb` | Localization-noise, valid-pair, and minimum-count supplements |
| 07 | `notebooks/07_supplementary_table_contacts_n_pairs.ipynb` | Supplementary Table S7 |

## License

Code is released under the [MIT License](LICENSE). The vendored estimator retains its upstream
license. CMU Serif is distributed under the SIL Open Font License in `src/figures/assets/OFL.txt`.
Source datasets remain under their original providers' terms.

## Contact

Questions and issues: open a GitHub issue or contact the repository maintainer.
