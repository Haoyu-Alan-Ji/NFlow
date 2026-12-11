# Table 1. Gaussian baseline

| Setting | Method | Pairwise SKL ↓ | Marginal SKL ↓ | Marginal W1 ↓ | PIP RMSE ↓ | Fit (s) | 5,000 draws (s) | Total (s) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian baseline | Traditional MFVB-DSS | 0.1687 [0.161, 0.1767] | 0.082 [0.0783, 0.0857] | 0.0232 [0.0223, 0.0241] | 0.0672 [0.0592, 0.076] | 12.105 [10.488, 16.063] | 0.0223 [0.0198, 0.0254] | 12.13 [10.502, 16.095] | 414.5 [414.4, 414.6] |
| Gaussian baseline | Generic affine | NA | NA | NA | NA | NA | NA | NA | NA |
| Gaussian baseline | RAT-Flow | 0.4861 [0.2672, 0.785] | 0.1987 [0.1321, 0.3003] | 0.0404 [0.0339, 0.049] | 0.1278 [0.0902, 0.1722] | 20.928 [19.882, 21.682] | 0.2017 [0.1888, 0.22] | 21.13 [20.173, 21.949] | 464.1 [461.4, 465.7] |
| Gaussian baseline | Thinner / signal-partition | NA | NA | NA | NA | NA | NA | NA | NA |
| Gaussian baseline | MCMC (Metropolis–Hastings) | — | — | — | — | — | — | 127.4 | 987.6 |

Simulation recovery and selection entries are means with paired-seed 95% percentile bootstrap intervals (100 scheduled seeds, 5,000 resamples).

Within each seed, pairwise SKL is the median of valid KDE-based scores over ten prespecified pairs of true active coefficients. PIP RMSE compares each predictor’s PIP with its true 0/1 inclusion.

SKL and W1 compare fitted draws with the matched R ESS posterior. Each W1 entry uses the median of coordinate-wise empirical Wasserstein-1 distances over true active coefficients in simulations or original predictors in real data, including draws at zero.

Fit includes checkpoint evaluation. Sampling covers 5,000 posterior draws. VI total includes fit and sampling. Peak RSS is the measured peak of the fit and draw process in MiB.

Simulation times and peak RSS are medians with paired-seed 95% bootstrap intervals. Each total is formed within seed before aggregation.

The MCMC row reports the formal seed-400 Metropolis–Hastings benchmark. Total is the sum of eight chain wall times including warmup and any extensions. The R ESS reference provides the discrepancy target. Dashes mark inapplicable or unevaluated cells. MH memory for Gaussian baseline is the largest Slurm-reported benchmark job-step MaxRSS across its allocations.

NA for Generic affine and Thinner / signal-partition denotes an architecture omitted from the formal baseline matrix.
