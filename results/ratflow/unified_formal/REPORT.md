# Unified camera-ready rerun

[Appendix A1 and A2 supplement](APPENDIX_SUPPLEMENT.md) gives MFVB-DSS Marginal W1, eight-chain parallel-equivalent MH times and observed R-process peak RSS for all nine settings.

Seeds 400–409 completed all 270 VI fits and 50 slow-MH benchmarks (400 sequential chains in total). RAT trained for 800 epochs and the two controls for 1,100. Each reported posterior contains 5,000 draws. High-dimensional RAT uses epoch 300 on every seed. Thinner partition retains the pilot’s five blocks (first and second contiguous halves of s, first and second contiguous halves of u, and t).

The [original HPC bundle](../../../data/ratflow/unified_formal/frozen.zip) contains the protocol used for these fits (SHA-256 `1345461e226fb26da81d910294d99924e58da2a6b0bfd8c77bc20696babb71dc`). The [working protocol](../../../test/AAAI/unified_formal/protocol.json) retains the same 27 method configurations after removal of the seed-400 pilot inputs and scripts. Use the original bundle to verify historical fit hashes.

## VI results

RAT-Flow had the lowest mean Pairwise SKL in all nine settings and beat both controls on the same seed in 79 of 90 comparisons. For Gaussian baseline the means were 0.0414 (RAT), 0.1454 (Generic affine) and 0.1457 (Thinner partition). Poisson was the closest comparison. RAT had the lowest mean (0.1536 versus 0.1681 and 0.1683), but the lowest score on only four of ten seeds. The methods differ in training budget, checkpoint rule and how they use the same-seed MFVB initialization, as well as in coupling structure.

Each fit was scored against its matched R ReLU ESS reference. Within each seed, Pairwise SKL is the median over ten prespecified active pairs. Marginal SKL and W1 are medians over the ten active coefficients. Across seeds, selection and prediction entries are means. Prediction is test MSE for Gaussian outcomes and posterior predictive NLL for Poisson and logistic outcomes. VI total time runs from fitting through generation of 5,000 draws and excludes preparation of the MFVB donor and R reference.

| Setting | Method | Pairwise SKL mean / median | Marginal SKL | Marginal W1 | TPR / FPR | AUROC / AUPRC | Support size | Prediction | Fit / draw / total (s), median | Peak RSS (MiB), median / max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian baseline | RAT-Flow | 0.04142 / 0.0433 | 0.01368 | 0.01646 | 0.98 / 0.005556 | 0.9993 / 0.9947 | 10.3 | 1.307 | 19.64 / 0.1573 / 19.79 | 454.3 / 456.7 |
| Gaussian baseline | Generic affine | 0.1454 / 0.1431 | 0.07449 | 0.02041 | 0.98 / 0.004444 | 0.9994 / 0.9957 | 10.2 | 1.301 | 27.77 / 0.2678 / 28.03 | 460.1 / 464.6 |
| Gaussian baseline | Thinner partition | 0.1457 / 0.145 | 0.07286 | 0.0214 | 0.98 / 0.002222 | 0.9994 / 0.9957 | 10 | 1.29 | 36.39 / 0.2497 / 36.65 | 455 / 461.2 |
| AR(1) ρ=.25 | RAT-Flow | 0.05483 / 0.04869 | 0.01511 | 0.01584 | 0.96 / 0.01111 | 0.9936 / 0.9822 | 10.6 | 1.207 | 21.96 / 0.2177 / 22.13 | 454.1 / 458.3 |
| AR(1) ρ=.25 | Generic affine | 0.1775 / 0.1862 | 0.08899 | 0.02282 | 0.96 / 0.004444 | 0.9941 / 0.9841 | 10 | 1.191 | 34.51 / 0.3473 / 34.78 | 463.4 / 468.1 |
| AR(1) ρ=.25 | Thinner partition | 0.1799 / 0.1777 | 0.08567 | 0.02318 | 0.96 / 0.003333 | 0.9938 / 0.9839 | 9.9 | 1.172 | 46.4 / 0.3739 / 46.74 | 449.2 / 460.7 |
| AR(1) ρ=.50 | RAT-Flow | 0.09824 / 0.05718 | 0.02535 | 0.01697 | 0.96 / 0.007778 | 0.991 / 0.9831 | 10.3 | 1.229 | 19.51 / 0.1326 / 19.64 | 455.3 / 462.3 |
| AR(1) ρ=.50 | Generic affine | 0.3357 / 0.2417 | 0.1293 | 0.03068 | 0.96 / 0.003333 | 0.9913 / 0.9832 | 9.9 | 1.201 | 31.96 / 0.2663 / 32.25 | 459.9 / 464.2 |
| AR(1) ρ=.50 | Thinner partition | 0.348 / 0.2407 | 0.1333 | 0.03122 | 0.96 / 0.003333 | 0.9907 / 0.983 | 9.9 | 1.185 | 42.41 / 0.2766 / 42.67 | 450.4 / 461.5 |
| AR(1) ρ=.75 | RAT-Flow | 0.4885 / 0.2244 | 0.1243 | 0.05375 | 0.93 / 0.03111 | 0.9768 / 0.9406 | 12.1 | 1.549 | 17.62 / 0.1351 / 17.77 | 455.7 / 463.2 |
| AR(1) ρ=.75 | Generic affine | 1.497 / 0.7579 | 0.543 | 0.07292 | 0.91 / 0.01444 | 0.9771 / 0.9457 | 10.4 | 1.513 | 27.31 / 0.2486 / 27.57 | 459.4 / 466.8 |
| AR(1) ρ=.75 | Thinner partition | 1.522 / 0.794 | 0.5441 | 0.07302 | 0.9 / 0.01444 | 0.9751 / 0.9436 | 10.3 | 1.503 | 34.24 / 0.2489 / 34.48 | 451.5 / 460.8 |
| Poisson | RAT-Flow | 0.1536 / 0.1298 | 0.0627 | 0.003243 | 0.13 / 0 | 0.7881 / 0.5111 | 1.3 | 1.35 | 17.72 / 0.1483 / 17.87 | 458.8 / 464 |
| Poisson | Generic affine | 0.1681 / 0.1188 | 0.06267 | 0.003642 | 0.15 / 0.002222 | 0.7894 / 0.5145 | 1.7 | 1.351 | 27.46 / 0.267 / 27.73 | 463.3 / 468.5 |
| Poisson | Thinner partition | 0.1683 / 0.1163 | 0.046 | 0.003117 | 0.14 / 0 | 0.7887 / 0.5104 | 1.4 | 1.355 | 36.52 / 0.2927 / 36.8 | 454.1 / 462.7 |
| Synthetic logistic | RAT-Flow | 1.358 / 1.162 | 0.5448 | 0.5102 | 0.4 / 0.006667 | 0.844 / 0.6721 | 4.6 | 0.5294 | 17.84 / 0.1369 / 17.98 | 464.7 / 468.9 |
| Synthetic logistic | Generic affine | 3.466 / 2.645 | 1.559 | 0.5214 | 0.43 / 0.03222 | 0.8508 / 0.6998 | 7.2 | 0.4976 | 30.71 / 0.2094 / 30.92 | 473.6 / 484.4 |
| Synthetic logistic | Thinner partition | 4.137 / 3.114 | 1.966 | 0.5887 | 0.39 / 0.04 | 0.8604 / 0.6806 | 7.5 | 0.5118 | 44.22 / 0.2747 / 44.51 | 467 / 470.9 |
| Weak signal | RAT-Flow | 0.1267 / 0.1175 | 0.04386 | 0.01463 | 0.5 / 0.005556 | 0.8872 / 0.7277 | 5.5 | 1.574 | 28.76 / 0.2649 / 29.04 | 467.5 / 470.2 |
| Weak signal | Generic affine | 0.3027 / 0.2605 | 0.1405 | 0.02946 | 0.57 / 0.01556 | 0.885 / 0.7273 | 7.1 | 1.581 | 44.42 / 0.3729 / 45 | 469.1 / 477.5 |
| Weak signal | Thinner partition | 0.265 / 0.2059 | 0.1197 | 0.02803 | 0.57 / 0.01556 | 0.8854 / 0.7284 | 7.1 | 1.581 | 67.66 / 0.5224 / 68.21 | 465.3 / 469.9 |
| Low SNR | RAT-Flow | 0.1233 / 0.1355 | 0.06093 | 0.07157 | 0.65 / 0.006667 | 0.9222 / 0.804 | 7.1 | 14.95 | 17.7 / 0.1295 / 17.84 | 459.1 / 462.9 |
| Low SNR | Generic affine | 0.4895 / 0.4276 | 0.1613 | 0.1 | 0.65 / 0.008889 | 0.9119 / 0.7957 | 7.3 | 14.88 | 29.2 / 0.2719 / 29.47 | 461.5 / 468 |
| Low SNR | Thinner partition | 0.4904 / 0.4218 | 0.1698 | 0.09768 | 0.64 / 0.006667 | 0.9236 / 0.8021 | 7 | 14.83 | 43.73 / 0.3515 / 44.11 | 451.2 / 464.5 |
| High-dimensional | RAT-Flow | 1.046 / 0.6349 | 0.5527 | 0.1035 | 0.8 / 0.00102 | 0.9638 / 0.8716 | 8.5 | 1.632 | 154.9 / 3.029 / 157.9 | 850.9 / 890.9 |
| High-dimensional | Generic affine | 1.378 / 1.264 | 0.7865 | 0.1115 | 0.8 / 0.00102 | 0.9446 / 0.8695 | 8.5 | 1.636 | 337 / 6.21 / 343.5 | 891.6 / 949 |
| High-dimensional | Thinner partition | 1.434 / 1.385 | 0.8085 | 0.1156 | 0.8 / 0.00102 | 0.9539 / 0.873 | 8.5 | 1.65 | 433.2 / 6.344 / 439.4 | 865.6 / 916.8 |

For high-dimensional Generic affine at seed 403, the fitted draws gave a singular KDE for variable 131 and for pair (332, 131), using one-based indices. The corresponding SKLs are blank in the detail tables. This fit's Pairwise and Marginal SKL each use nine valid values. All other fits have ten valid values for both metrics.

## Slow-MH runtime

Each setting has ten slow-MH jobs. The correlated Gaussian runs use the recovered manuscript R script. Poisson and logistic replace its Gaussian likelihood with the corresponding archived likelihood. Each chain sum covers eight sequential R chains. R total includes the sampler’s R-side overhead. Job wall covers the Slurm allocation, and batch peak RSS is the MaxRSS recorded for its single batch step. The per-seed CSV also gives the Python worker’s wall time and GNU time’s R-process wall time and peak RSS.

| Setting | Chain sum (s), median | R total (s), median | Job wall (s), median | R peak (MiB), median / max | Batch peak (MiB), median / max |
|---|---:|---:|---:|---:|---:|
| AR(1) ρ=.25 | 2781.4 | 2781.4 | 2828.0 | 117.2 / 119.2 | 627.0 / 647.7 |
| AR(1) ρ=.50 | 2794.1 | 2794.1 | 2839.5 | 117.3 / 119.2 | 510.3 / 631.2 |
| AR(1) ρ=.75 | 3305.0 | 3305.1 | 3355.5 | 117.2 / 117.4 | 545.1 / 632.3 |
| Poisson | 3028.5 | 3028.6 | 3063.0 | 117.9 / 118.0 | 374.0 / 646.8 |
| Synthetic logistic | 4303.1 | 4303.2 | 4327.0 | 87.7 / 88.4 | 422.4 / 617.9 |

## Local result files

[VI summaries](vi_summary.csv) · [VI per seed](vi_per_seed.csv) · [MH summaries](mh_summary.csv) · [MH per seed](mh_per_seed.csv) · [MH per chain](mh_per_chain.csv)

The [per-variable scores](../../../data/ratflow/unified_formal/feature_scores.csv) contain 39,000 rows across the 270 fits, with the true coefficient, PIP and selection indicator for each variable. Marginal SKL and W1 were evaluated on active coefficients only. The [per-pair scores](../../../data/ratflow/unified_formal/pair_scores.csv) contain 2,700 rows, ten prespecified pairs per fit, with their indices and Pairwise SKL. Match either table to the VI per-seed table by `setting`, `method` and `seed`. The coordinate indices are one-based.

The HPC source directory is `/users/5/ji000232/NFlow/unified_formal_3deb6d3e93b5e853`. The original per-fit scores and posterior draws are under `runs/`, matched input records under `cases/` and MH records under `mh/`. During execution, 258 VI tasks stopped before fitting because the environment lacked `psutil`. Those tasks were retried with the frozen configuration, and the summary job was resubmitted once.
