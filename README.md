# sc-contact-n-radius
This repository provides the source code for the paper Closed, open, and missed: inferring chromatin geometry and contact detection from single-cell contact networks article

### Chromatin transitivity and Gaussian polymer theory

`01_chromatin_transitivity.ipynb`

- Semi-analytical calculation of pairwise contact probabilities
  and transitivity in finite Gaussian chains.
- Validation against Monte Carlo simulations.
- Comparison with experimental chromatin-tracing (FISH) data
  and estimation of effective polymer length scales.
- Analysis of chromatin organization following cohesin depletion.

### Synthetic validation of capture-parameter inference

`5. Sensitivity.ipynb`

- Validation of joint inference of the effective capture radius
  and contact recovery probability.
- Comparison of hard-cutoff and Gaussian capture kernels.
- Benchmarking against alternative estimators using ideal Gaussian
  chains and experimental Drosophila and mouse chromatin traces.
- Sensitivity analysis with respect to localization noise,
  sample size, and missing loci.
- Analysis of local deviations from Gaussian polymer statistics.
