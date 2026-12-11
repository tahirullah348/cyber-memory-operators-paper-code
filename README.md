# Fading-reference stochastic fractional operators: code for the paper

Code accompanying *New exponentially-decaying fractional stochastic cyber-memory operators with a tunable fading reference for anomaly detection* (T. U. Khan, C. Markarian, C. Fachkha).

It reproduces every table and figure of the paper: the numerical verification of the theory (Theorems 10–12, Proposition 13), the simulation studies, and the NAB and anomaly-detection benchmarks.

## Requirements
Python 3.10 or later and the packages in `requirements.txt`:
```
pip install -r requirements.txt
```
The real-world data come from the public Numenta Anomaly Benchmark. `run_all.sh` clones it into `NAB/` automatically.

## Reproducing everything
```
bash run_all.sh
```
Outputs (JSON results and LaTeX table rows) are written to `out/` and figures to `figures/`. The full run takes about 25 minutes on a laptop.

## Script-to-result map
| Script (in `src/`) | Reproduces |
|---|---|
| `verify_theory.py` | Numerical checks of Theorems 10–12 (closed form, exact rates, derivative identity) |
| `verify_nab_orig.py` | Tables 5 and 6 (NAB machine temperature, operator and EWMA) |
| `bench.py`, `tables.py` | Table 7, Fig. 14 and Supplementary per-series results (46 NAB series, two-fold cross-series tuning) |
| `anchoring_study.py` | Fig. 13 (anchoring schemes and block-phase artefact) |
| `exp_theory_check.py` | Fig. 15 (drift–noise trade-off) |
| `prop13_covariance.py` | Proposition 13 with and without the covariance term C |
| `exp_phase.py` | Fig. 16 (drift–persistence phase study) |
| `figs_theory.py`, `figs_data.py`, `figs_bench.py`, `figs_phase.py` | All figures |

Core implementations:
- `fro.py`: discrete operators (sliding and block anchoring, Grünwald–Letnikov weights) and baselines.
- `ml.py`: evaluation of the Mittag-Leffler function.
- `nab_load.py`: NAB loading and labels.

## Random seeds and configurations
All random seeds are fixed in the scripts and listed in `configs.json`. The same file also records:
- the hyperparameter grids;
- the calibration and cross-validation protocol;
- the configuration selected in each cross-validation fold;
- the settings of the simulation studies.

The CATS results (Table 4) use the public CATS dataset (https://doi.org/10.5281/zenodo.8338435) with the block-anchored pipeline described in Section 4.3. That pipeline is implemented by `fro.fro_block`.
