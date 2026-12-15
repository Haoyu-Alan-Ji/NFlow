# Representative MCMC traces

[Vector figure](../../figures/ratflow/mcmc_convergence_representative.pdf) · [Preview](../../figures/ratflow/mcmc_convergence_representative.png)

**Caption**  
Representative MCMC traces for selected coefficients across six simulation settings. Each panel shows 5,000 retained draws after warm-up.

## Selection

We fixed seed 400 across all six settings and inspected the ten active coefficients in each archived panel set. The first five designs share the same active indices. We used $\beta_{98}$ throughout to compare a single coordinate across those designs. The high-dimensional design has a different support. We chose $\beta_{45}$ to show both its early returns to zero and its later variation away from zero. These single-chain examples illustrate sampling behavior and cannot establish convergence.

| Panel | Setting | Seed | Coefficient | Draws | Archive page and row | Reason for selection |
|---|---|---:|---|---:|---|---|
| (a) | Gaussian baseline | 400 | [β₉₈](../../data/ratflow/_mcmc_original_R/baseline/seed_400/mcmc_beta_draws.csv.gz) | 5,000 | 1, row 10 | The sustained negative band is typical of the larger signals in this design. |
| (b) | AR(1), ρ = 0.50 | 400 | [β₉₈](../../data/ratflow/_mcmc_original_R/baseline_rho0.5/seed_400/mcmc_beta_draws.csv.gz) | 5,000 | 3, row 10 | The same coordinate fluctuates around a similar level with more pronounced excursions. |
| (c) | Poisson | 400 | [β₉₈](../../data/ratflow/_mcmc_original_R/poisson_baseline/seed_400/mcmc_beta_draws.csv.gz) | 5,000 | 5, row 10 | Repeated transitions between zero and negative values show both parts of the posterior. |
| (d) | Synthetic logistic | 400 | [β₉₈](../../data/ratflow/logistic_signal_scale_seed400/ess/_mcmc_original_R/logistic_baseline/seed_400/mcmc_beta_draws.csv.gz) | 5,000 | 6, row 10 | The trace retains the broad fluctuations and the deep negative excursion near draw 1,100. |
| (e) | Weak signal | 400 | [β₉₈](../../data/ratflow/_mcmc_original_R/weak_signal/seed_400/mcmc_beta_draws.csv.gz) | 5,000 | 7, row 10 | Frequent returns to zero contrast with the sustained negative band in (a). |
| (f) | High-dimensional, $p>n$ | 400 | [β₄₅](../../data/ratflow/_mcmc_original_R/p_gt_n/seed_400/mcmc_beta_draws.csv.gz) | 5,000 | 9, row 3 | Several early intervals at zero precede longer stretches of positive values. |

## Source and plotting

The source is the nine-page seed-400 trace archive `R_ReLU_ESS_seed400_local.pdf` (SHA-256 `4ef4118d93692e7cb731f1451c96aa04172d03ac71f1caeac65f232857140436`). Page and row numbers start at 1. The coefficient links point to the local draw files used to make that archive. Their ordered values match the archived HPC fingerprints at float32 precision only.

The curves use the original coefficient values in stored order after 1,000 warm-up sweeps. The displayed indices 98 and 45 refer to columns `b97` and `b44`. Draw IDs 0–4,999 appear as draws 1–5,000. All 30,000 points were checked against the corresponding archived paths. The figure preserves exact zeros and all excursions without smoothing, thinning or clipping. Panels (a) and (b) share one vertical scale, and (c) and (e) share another.
