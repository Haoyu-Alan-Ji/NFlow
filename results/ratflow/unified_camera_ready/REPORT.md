# Unified camera-ready simulations · seed 400

The comparison contains nine RAT results at 800 epochs and 18 architecture controls at 1,100 epochs. The high-dimensional RAT row uses the selected one of four candidates, giving 30 fits in total. Each fit retained 5,000 posterior draws from its selected checkpoint. The protocol covers seeds 400–409. This pilot uses only seed 400.

## Frozen configurations

Within each setting all three methods share the data split, likelihood, same-seed Traditional MFVB-DSS donor, training temperature, learning-rate decay rule and checkpoint statistic. The comparisons measure the combined effect of coupling architecture, donor calibration and optimization budget.

The transform below is (gate logit slope, gate logit offset, conditional slab mean multiplier, conditional slab SD multiplier). Both controls use **(1, 0, 1, 1)** on every setting. All cells use 64 ELBO samples per step and a two-hidden-layer ReLU conditioner of width 64. Posterior scoring uses the hard coefficient $s\,\mathbf{1}(u>t)$.

| Setting | K | Fixed T | Initial LR | LR decay / floor fraction | RAT donor transform | Checkpoint from epoch |
|---|---:|---:|---:|---|---|---|
| Gaussian baseline | 4 | 0.075 | 5e-06 | 0.9 / 0.5 | (1.25, 1.8, 0.995, 1.18) | LASSO recovery score, ≥25 |
| AR(1) ρ=.25 | 4 | 0.075 | 5e-06 | 0.9 / 0.5 | (1.15, 2.1, 0.995, 1.22) | LASSO recovery score, ≥25 |
| AR(1) ρ=.50 | 4 | 0.075 | 5e-06 | 0.9 / 0.5 | (1.02, 2.15, 0.995, 1.31) | LASSO recovery score, ≥25 |
| AR(1) ρ=.75 | 4 | 0.075 | 5e-06 | 0.9 / 0.5 | (0.9, 2.3, 1.02, 1.7) | LASSO recovery score, ≥25 |
| Poisson | 4 | 0.075 | 5e-06 | 0.9 / 0.5 | (0.7, 0.3, 0.86, 1.1) | LASSO recovery score, ≥25 |
| Synthetic logistic | 4 | 0.1 | 7.5e-06 | 1 / 1 | (0.65, 2, 2.5, 5) | validation predictive NLL, ≥50 |
| Weak signal | 8 | 0.05 | 2.5e-06 | 0.9 / 0.5 | (1, -0.45, 1.08, 1.15) | smoothed negative ELBO, ≥100 |
| Low SNR | 4 | 0.1 | 1.25e-05 | 0.8 / 0.5 | (1, 0, 1, 1.25) | LASSO recovery score, ≥25 |
| High-dimensional p>n | 8 | 0.075 | 5e-06 | 0.9 / 0.5 | (1.15, 0.75, 1, 1.18) | LASSO recovery score, ≥25 |

For staged fits, the original 100-epoch warmup and original stage boundaries are preserved. The last stage length repeats to the fixed budget, shortening only the last stage if needed. After warmup the LR decays by stage to its floor. The selection rule considers stage starts, scheduled 25-epoch checks and stage endpoints. Logistic uses constant LR and checks validation NLL every 50 epochs. The first 150–180 epochs of all eight existing RAT settings exactly reproduce their saved local loss, gradient norm, LR and temperature trajectories. [Frozen protocol and stage lengths](../../../test/AAAI/unified_camera_ready/protocol.json) · [Original eight-setting source](../../../test/AAAI/final_10seed/settings.json)

## High-dimensional choice

For n=100, p=500, four RAT configurations were fixed before fitting. Each completed 800 epochs. All selected the ten true variables with zero false inclusions. The selection rule first required scores for all ten planned pairs and marginals, then minimized Pairwise SKL, breaking ties by Marginal SKL and fit time.

| RAT candidate | K | T | Gate slope / offset | Slab mean / SD multipliers | Pairwise SKL | Marginal SKL | W1 | Fit (s) | Selected epoch |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| a_k4_direct | 4 | 0.075 | 1 / 0 | 1 / 1 | 4.3750 | 2.1875 | 0.2716 | 24.805 | 800 |
| b_k4_calibrated | 4 | 0.075 | 1.15 / 0.75 | 1 / 1.18 | 3.7498 | 1.9236 | 0.2662 | 24.587 | 800 |
| c_k8_calibrated (selected) | 8 | 0.075 | 1.15 / 0.75 | 1 / 1.18 | 2.8819 | 1.5438 | 0.2502 | 44.104 | 800 |
| d_k8_lower_tau | 8 | 0.05 | 1.15 / 0.75 | 1 / 1.18 | 2.9006 | 1.5382 | 0.2490 | 44.599 | 800 |

At K=8, T=0.075 gave the lower pairwise distance. T=0.05 gave a slightly lower marginal distance. The historical K=64, 10,025-epoch configuration recorded Pairwise/Marginal SKL of 2.2790/1.1369 on this seed. The lightweight choice trades some of that recovery for a shorter fit. The search and pilot reuse the same seed and the selected fit. [All candidate scores and timings](p_gt_n_seed400_candidates.csv) · [Historical seed-400 matrix](../camera_ready_100C/experiment_matrix.csv)

## Matched seed-400 results

Each posterior row gives **Pairwise SKL / Marginal SKL / marginal W1**. SKL uses the median over the ten prespecified active pairs or the ten true active coordinates. W1 is empirical one-dimensional Wasserstein distance, including zeros, summarized by the median over those coordinates. The matched R ReLU ESS used 6,000 iterations with 1,000 burn-in. Selection uses empirical PIPs at >0.5, except for logistic, which uses the frozen expected-FDP 0.20 rule.

Times are single-process wall seconds on the local CPU, one compute thread per fit, with cells running concurrently. Fit includes donor initialization, every optimization step through epoch 800 or 1,100, checkpoint diagnostics and restoring the selected weights. Total is fit plus posterior generation. Peak RSS is the process high-water mark through sampling (MiB). Shared donor fitting, reference generation, scoring and disk writes are outside these times.

| Setting | Measure | RAT-Flow · 800 epochs | Generic affine · 1,100 | Signal-partition / Semantic-Affine · 1,100 |
|---|---|---:|---:|---:|
| **Gaussian baseline** | Pairwise SKL / Marginal SKL / W1 | 0.0287 / 0.0081 / 0.0123 | 0.1433 / 0.0690 / 0.0208 | 0.1438 / 0.0688 / 0.0203 |
|  | TPR / FPR / AUROC / AUPRC / support | 1.00 / 0.000 / 1.000 / 1.000 / 10 | 1.00 / 0.000 / 1.000 / 1.000 / 10 | 1.00 / 0.000 / 1.000 / 1.000 / 10 |
|  | Test MSE / selected epoch (checkpoint ID) | 0.8277 / 740 (#132) | 0.8502 / 1080 (#200) | 0.8354 / 1091 (#203) |
|  | Fit / 5k draws / total (s) / peak RSS (MiB) | 10.364 / 0.083 / 10.447 / 366.48 | 15.917 / 0.111 / 16.028 / 363.43 | 23.046 / 0.151 / 23.197 / 358.55 |
| **AR(1) ρ=.25** | Pairwise SKL / Marginal SKL / W1 | 0.0339 / 0.0067 / 0.0097 | 0.1328 / 0.0555 / 0.0162 | 0.1368 / 0.0626 / 0.0192 |
|  | TPR / FPR / AUROC / AUPRC / support | 0.90 / 0.000 / 0.999 / 0.991 / 9 | 0.90 / 0.000 / 1.000 / 1.000 / 9 | 0.90 / 0.000 / 1.000 / 1.000 / 9 |
|  | Test MSE / selected epoch (checkpoint ID) | 0.9932 / 740 (#132) | 1.0068 / 1041 (#193) | 1.0069 / 1081 (#201) |
|  | Fit / 5k draws / total (s) / peak RSS (MiB) | 10.435 / 0.096 / 10.531 / 366.52 | 15.828 / 0.114 / 15.941 / 371.09 | 23.051 / 0.150 / 23.202 / 358.61 |
| **AR(1) ρ=.50** | Pairwise SKL / Marginal SKL / W1 | 0.0406 / 0.0124 / 0.0127 | 0.1762 / 0.0754 / 0.0198 | 0.1803 / 0.0843 / 0.0229 |
|  | TPR / FPR / AUROC / AUPRC / support | 0.90 / 0.000 / 1.000 / 1.000 / 9 | 0.90 / 0.000 / 1.000 / 1.000 / 9 | 0.90 / 0.000 / 1.000 / 1.000 / 9 |
|  | Test MSE / selected epoch (checkpoint ID) | 0.9973 / 740 (#132) | 0.9931 / 1041 (#193) | 0.9932 / 1100 (#204) |
|  | Fit / 5k draws / total (s) / peak RSS (MiB) | 10.443 / 0.097 / 10.540 / 366.53 | 15.916 / 0.116 / 16.032 / 370.25 | 23.023 / 0.151 / 23.174 / 357.93 |
| **AR(1) ρ=.75** | Pairwise SKL / Marginal SKL / W1 | 0.0813 / 0.0179 / 0.0143 | 0.5553 / 0.2934 / 0.0453 | 0.5804 / 0.2905 / 0.0484 |
|  | TPR / FPR / AUROC / AUPRC / support | 0.90 / 0.044 / 0.990 / 0.953 / 13 | 0.90 / 0.000 / 0.993 / 0.963 / 9 | 0.90 / 0.000 / 0.993 / 0.963 / 9 |
|  | Test MSE / selected epoch (checkpoint ID) | 1.0687 / 740 (#132) | 1.0275 / 1080 (#200) | 1.0134 / 1080 (#200) |
|  | Fit / 5k draws / total (s) / peak RSS (MiB) | 10.439 / 0.098 / 10.537 / 366.79 | 16.296 / 0.111 / 16.407 / 363.93 | 23.332 / 0.141 / 23.474 / 357.31 |
| **Poisson** | Pairwise SKL / Marginal SKL / W1 | 0.4379 / 0.1709 / 0.0071 | 0.5903 / 0.1270 / 0.0110 | 0.6834 / 0.0619 / 0.0083 |
|  | TPR / FPR / AUROC / AUPRC / support | 0.10 / 0.000 / 0.796 / 0.677 / 1 | 0.10 / 0.000 / 0.781 / 0.694 / 1 | 0.10 / 0.000 / 0.748 / 0.670 / 1 |
|  | Test NLL / selected epoch (checkpoint ID) | 1.2567 / 410 (#66) | 1.2502 / 1100 (#204) | 1.2523 / 1011 (#187) |
|  | Fit / 5k draws / total (s) / peak RSS (MiB) | 10.519 / 0.094 / 10.613 / 366.21 | 16.396 / 0.120 / 16.516 / 370.46 | 23.466 / 0.139 / 23.605 / 357.92 |
| **Synthetic logistic** | Pairwise SKL / Marginal SKL / W1 | 3.5624 / 1.7028 / 1.1828 | 2.5201 / 1.2390 / 0.6160 | 2.0818 / 0.9362 / 0.5935 |
|  | TPR / FPR / AUROC / AUPRC / support | 0.20 / 0.000 / 0.849 / 0.678 / 2 | 0.70 / 0.089 / 0.822 / 0.650 / 15 | 0.80 / 0.122 / 0.877 / 0.677 / 19 |
|  | Test NLL / selected epoch (checkpoint ID) | 0.5857 / 800 (#16) | 0.5954 / 800 (#16) | 0.5817 / 1100 (#22) |
|  | Fit / 5k draws / total (s) / peak RSS (MiB) | 12.082 / 0.099 / 12.182 / 375.38 | 17.536 / 0.108 / 17.645 / 384.44 | 24.865 / 0.143 / 25.008 / 377.26 |
| **Weak signal** | Pairwise SKL / Marginal SKL / W1 | 0.1496 / 0.0544 / 0.0212 | 0.2626 / 0.1184 / 0.0421 | 0.2609 / 0.1159 / 0.0406 |
|  | TPR / FPR / AUROC / AUPRC / support | 0.60 / 0.000 / 0.900 / 0.794 / 6 | 0.70 / 0.022 / 0.906 / 0.797 / 9 | 0.70 / 0.022 / 0.904 / 0.799 / 9 |
|  | Test MSE / selected epoch (checkpoint ID) | 1.0563 / 800 (#180) | 1.0296 / 1095 (#253) | 1.0244 / 1087 (#251) |
|  | Fit / 5k draws / total (s) / peak RSS (MiB) | 20.779 / 0.152 / 20.931 / 365.20 | 31.094 / 0.216 / 31.311 / 378.07 | 45.252 / 0.256 / 45.508 / 368.48 |
| **Low SNR** | Pairwise SKL / Marginal SKL / W1 | 0.2518 / 0.0963 / 0.0710 | 0.3375 / 0.1372 / 0.0981 | 0.3603 / 0.1704 / 0.0967 |
|  | TPR / FPR / AUROC / AUPRC / support | 0.70 / 0.000 / 0.966 / 0.877 / 7 | 0.80 / 0.000 / 0.952 / 0.865 / 8 | 0.80 / 0.000 / 0.966 / 0.883 / 8 |
|  | Test MSE / selected epoch (checkpoint ID) | 10.8846 / 780 (#140) | 10.9392 / 990 (#182) | 10.9634 / 1010 (#186) |
|  | Fit / 5k draws / total (s) / peak RSS (MiB) | 11.418 / 0.101 / 11.519 / 365.83 | 16.660 / 0.114 / 16.774 / 362.58 | 23.640 / 0.138 / 23.778 / 358.33 |
| **High-dimensional p>n** | Pairwise SKL / Marginal SKL / W1 | 2.8819 / 1.5438 / 0.2502 | 2.1120 / 0.7896 / 0.1822 | 2.2838 / 1.0695 / 0.2210 |
|  | TPR / FPR / AUROC / AUPRC / support | 1.00 / 0.000 / 1.000 / 1.000 / 10 | 1.00 / 0.000 / 1.000 / 1.000 / 10 | 1.00 / 0.000 / 1.000 / 1.000 / 10 |
|  | Test MSE / selected epoch (checkpoint ID) | 1.1949 / 800 (#144) | 1.2443 / 1100 (#204) | 1.2390 / 1100 (#204) |
|  | Fit / 5k draws / total (s) / peak RSS (MiB) | 44.104 / 0.581 / 44.685 / 501.49 | 75.362 / 0.917 / 76.278 / 528.01 | 99.965 / 1.035 / 101.001 / 522.69 |

RAT had the lowest Pairwise SKL in seven of nine settings at seed 400. Semantic-Affine had the lowest value for logistic, and Generic affine for high-dimensional Gaussian. All three recovered exactly the ten active coefficients in the high-dimensional support. For Poisson, all three selected only one of the ten active coefficients.

**Logistic is sensitive to the longer budget.** Under the frozen validation-NLL rule, RAT selected epoch 800. Validation NLL fell from 0.5484 at epoch 150 to 0.5172 at epoch 800. Against the matched ESS, Pairwise SKL rose from 1.3520 to 3.5624, Marginal SKL from 0.4771 to 1.7028, and selected support fell from 5 to 2. Low-SNR RAT also gave a larger Pairwise SKL at its new checkpoint (0.1301 to 0.2518). The checkpoint rules and configurations were kept as frozen. [Original shorter-run results](../final_10seed/local/per_seed_scores.csv)

For logistic, RAT recovered two true variables with zero false inclusions. Generic affine recovered seven with eight false inclusions. Semantic-Affine recovered eight with eleven false inclusions.

All 27 comparison cells completed their full budgets. All 270 planned pairs and 270 active marginal KDEs gave finite scores. Full-precision scores, checkpoint IDs, resource measurements, SHA-256 fingerprints and local artifact paths are in the [27-row result table](per_seed_scores.csv). The [seed-400 input index](../../../data/ratflow/unified_camera_ready/seed400_inputs.csv) identifies the exact data, reference and donor for every setting.
