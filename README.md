# COHWES: Cardinal-Ordinal Hybrid Weighted Sum Method

Reference implementation, simulation code, and reproducibility materials for:

> Demirer, Ö. (2026). *The Cardinal-Ordinal Hybrid Weighted Sum Method (COHWES): A New Multi-Criteria Decision-Making Method Integrating Cardinal and Ordinal Information at the Criterion Level.* Submitted to Expert Systems with Applications.

## Overview

COHWES is a multi-criteria decision-making (MCDM) method that combines cardinal (magnitude-based) and ordinal (rank-based) information at the level of each individual criterion through a tunable balance parameter λⱼ. Two operating modes are provided:

- **Standard mode** (COHWES-S / COHWES-A): λⱼ is set by the decision maker or derived adaptively from the data.
- **Frozen calibration mode** (COHWES-F): references are frozen at an initial calibration set, providing full immunity to rank reversal without requiring a priori bound information.

## Repository structure

```
code/               Core method implementation and all simulation/analysis scripts
data/               Monte Carlo and recovery-experiment result files (CSV)
figures/            All manuscript figures (Turkish and English versions)
case_studies/       Decision matrices and verification scripts for the two real-world cases
```

### `code/`
| File | Purpose |
|---|---|
| `cohwes_core.py` | COHWES engine (cardinal/ordinal scores, adaptive λⱼ, DNMA, SAW-P, benchmark wrappers) |
| `simulate.py` | Data generation, weighting schemes, outlier injection, per-cell metric computation |
| `metrics.py` | Spearman/Kendall correlation, top-1 stability, mean absolute rank change |
| `run_simulation.py` | Main Monte Carlo runner (900 cells × configurable repetitions) |
| `run_sawp.py` | Main Monte Carlo runner for the SAW-P robust-normalization baseline |
| `deney_kurtarma.py` / `kurtarma_sawp.py` | True-ranking recovery experiment (Table 6) |
| `deney_cohwesf.py` | COHWES-F rank-reversal verification and stability-bound checks |
| `deney_lambda_sens.py` | Hyperparameter sensitivity and λⱼ-distribution analysis |
| `deney47.py` | λ sweep (robustness–fidelity trade-off) and scale-invariance test |
| `analyze.py`, `fig_en.py`, `fig_final.py`, `fig_outlier.py`, `fig_rr_scatter.py` | Statistical tests (Friedman/Nemenyi/Wilcoxon) and figure generation |

### `data/`
- `results_montecarlo.csv` — full main simulation output (13 methods × 900 cells)
- `results_sawp.csv` — SAW-P baseline simulation output
- `kurtarma_sonuc.csv`, `kurtarma_sawp.csv` — true-ranking recovery experiment results

### `case_studies/`
- `case1_3PL_jovcic_prusa_2021.py` — 3PL provider selection data set and verification against the published ranking (Jovčić & Průša, 2021)
- `case2_supplier_chen_2020.py` — Building material supplier selection data set (Chen, 2020)

## Requirements

```
python >= 3.10
numpy
scipy
pandas
pymcdm
scikit-posthocs
matplotlib
```

Install with:
```
pip install numpy scipy pandas pymcdm scikit-posthocs matplotlib
```

## Reproducing the results

```bash
cd code
python run_simulation.py --reps 1000        # main Monte Carlo (900,000 matrices)
python run_sawp.py --reps 1000              # SAW-P baseline
python analyze.py                            # Friedman/Nemenyi/Wilcoxon + figures
python deney_kurtarma.py                     # Table 6 (recovery experiment)
python deney_cohwesf.py                      # COHWES-F verification (Table 7, Proposition 1)
python deney_lambda_sens.py                  # hyperparameter sensitivity
python deney47.py                            # lambda sweep + scale invariance
cd ../case_studies
python case1_3PL_jovcic_prusa_2021.py
python case2_supplier_chen_2020.py
```

All random number generation uses fixed seeds; results are exactly reproducible.

## License

MIT License (see `LICENSE`).

## Contact

Ömür Demirer — omurdemirer@hitit.edu.tr
Department of International Trade and Logistics, Hitit University, Çorum, Türkiye
