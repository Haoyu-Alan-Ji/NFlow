# Camera-ready appendix · Tables A1 and A2

Each row uses seeds 400–409. Brackets give 95% percentile bootstrap intervals from 5,000 resamples of the ten seeds. Following the camera-ready tables, we sorted seeds in ascending order and used the same resampling indices across methods and metrics (NumPy `default_rng`, seed 2027).

## A1 · Traditional MFVB-DSS

| Setting | Mean Marginal W1 × 100 [95% CI] |
|---|---:|
| Gaussian baseline | 2.413 [2.194, 2.656] |
| AR(1) ρ = 0.25 | 2.618 [2.293, 2.949] |
| AR(1) ρ = 0.50 | 3.435 [2.844, 4.056] |
| AR(1) ρ = 0.75 | 7.850 [5.612, 10.937] |
| Poisson | 0.847 [0.513, 1.255] |
| Synthetic logistic | 90.794 [55.740, 127.206] |
| Weak signal | 2.838 [2.135, 3.551] |
| Low SNR | 9.887 [8.321, 11.406] |
| High-dimensional p > n | 10.902 [7.296, 15.072] |

For each seed, the [flow scoring rule](../../../test/AAAI/unified_formal/posterior_metrics.py) applies `scipy.stats.wasserstein_distance` separately to the 5,000 MFVB-DSS and 5,000 matched R ReLU ESS draws for each true active coefficient. The seed statistic is the median of those ten distances. The table scales the mean and its interval by 100. The CSV files use the original units.

The [final 10-seed archive](../final_10seed/hpc/per_seed_scores.csv) supplied 80 posteriors. For high-dimensional runs, the ten posteriors came from the accepted 100C MFVB-DSS fits used as [formal donors](../../../test/AAAI/unified_formal/cases.py). All 90 data and reference hashes and the ten active indices per seed matched the three flow methods. The 80 overlapping posterior hashes also matched the donor archive.

[MFVB-DSS by seed](mfvb_marginal_w1_per_seed.csv) · [A1 summary](mfvb_marginal_w1_summary.csv)

## A2 · Slow Metropolis–Hastings

| Setting | Fit (s) | Draw 5,000 (s) | Total (s) | Peak RSS median (MiB) | Peak RSS max (MiB) |
|---|---:|---:|---:|---:|---:|
| Gaussian baseline | 277.035 [273.371, 278.788] | — | 277.039 [273.375, 278.793] | 118.91 [118.64, 119.18] | 121.00 |
| AR(1) ρ = 0.25 | 347.673 [325.476, 373.729] | — | 347.678 [325.486, 373.736] | 117.18 [117.01, 117.39] | 119.21 |
| AR(1) ρ = 0.50 | 349.256 [324.828, 390.556] | — | 349.262 [324.834, 390.561] | 117.25 [117.10, 118.24] | 119.17 |
| AR(1) ρ = 0.75 | 413.129 [374.750, 540.199] | — | 413.136 [374.756, 540.207] | 117.22 [117.13, 117.30] | 117.40 |
| Poisson | 378.565 [347.123, 395.878] | — | 378.570 [347.128, 395.888] | 117.86 [117.72, 117.97] | 118.04 |
| Synthetic logistic | 537.889 [447.781, 576.768] | — | 537.897 [447.786, 576.774] | 87.71 [87.59, 88.05] | 88.43 |
| Weak signal | 283.742 [275.032, 297.966] | — | 283.746 [275.037, 297.970] | 119.04 [118.70, 119.11] | 119.23 |
| Low SNR | 299.853 [290.066, 307.152] | — | 299.858 [290.070, 307.157] | 118.12 [117.84, 118.57] | 118.84 |
| High-dimensional p > n | 3433.771 [3375.621, 3704.173] | — | 3433.775 [3375.625, 3704.178] | 122.92 [122.75, 123.03] | 124.94 |

Fit, Total and Peak RSS are seed medians. Max RSS is the largest observed process peak across the ten seeds. For each seed, Fit equals the sum of eight sequential chain times divided by eight (`mh_runtime_s / 8`). Total also includes R-side overhead (`total_runtime_s / 8`). Both are parallel-equivalent estimates. MH produces draws during sampling, so the separate draw column is inapplicable.

**Use the R process peak for A2.** VI records the Python process high-water mark immediately after posterior generation using [RUSAGE_SELF](../../../test/AAAI/unified_formal/flow_fit.py). The closest MH measure is [GNU time’s peak](../../../test/AAAI/unified_formal/mh.py) for the R process running eight chains sequentially, converted from KiB to MiB. These runs provide no measurement of simultaneous eight-chain memory.

For the three AR(1) settings, Poisson and logistic, the [formal records](mh_per_seed.csv) store this measure as `R_peak_RSS_MiB`. Slurm’s `peak_RSS_MiB` describes the batch step. The worker field records elapsed time only. For baseline, weak signal, low SNR and high dimension, GNU time logs from arrays 14277406, 14277408, 14277407 and 14277409 were matched by setting, seed and runtime to the archived R summaries.

[MH by seed and source](mh_a2_per_seed.csv) · [A2 summary](mh_a2_supplement.csv) · [Unified formal results](REPORT.md)
