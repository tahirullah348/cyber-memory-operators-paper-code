#!/usr/bin/env bash
# Reproduces every table and figure of the paper. Run from the repository root.
set -e
[ -d NAB ] || git clone --depth 1 https://github.com/numenta/NAB NAB
mkdir -p out figures
cd src
python verify_theory.py          # Theorems 10-12: closed form, rates, derivative identity
python verify_nab_orig.py        # Tables 5 and 6 (NAB machine temperature, EWMA)
python bench.py                  # Table 7 and Fig. 14 data (46 NAB series, ~3 min)
python tables.py                 # LaTeX rows of Table 7 and per-series results
python anchoring_study.py        # Fig. 13 data (anchoring schemes)
python exp_theory_check.py       # Fig. 15 data (drift-noise trade-off)
python prop13_covariance.py      # Proposition 13 with and without the covariance term C
python exp_phase.py              # Fig. 16 data (phase study, ~10 min)
python figs_theory.py            # Figs. 1-3 and 5-8, Fig. 15
python figs_data.py              # Figs. 9-12
python figs_bench.py             # Figs. 13-14
python figs_phase.py             # Fig. 16
