# Table 2. Robustness to predictor correlation and outcome family

## A. Correlated predictors

| Setting | Method | Pairwise SKL ↓ | Marginal SKL ↓ | Marginal W1 ↓ | PIP RMSE ↓ | Fit (s) | 5,000 draws (s) | Total (s) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Correlated ρ=.25 | Traditional MFVB-DSS | 0.1855 [0.1744, 0.1982] | 0.0913 [0.0849, 0.0982] | 0.0254 [0.0241, 0.0268] | 0.0634 [0.0565, 0.071] | 11.976 [10.331, 14.915] | 0.019 [0.018, 0.0209] | 11.991 [10.355, 14.941] | 414.5 [414.3, 414.7] |
| Correlated ρ=.25 | RAT-Flow | 0.3324 [0.2179, 0.5466] | 0.1706 [0.1227, 0.2566] | 0.0416 [0.0369, 0.0489] | 0.0733 [0.0563, 0.0946] | 27.18 [24.841, 30.578] | 0.1205 [0.1064, 0.145] | 27.598 [25.014, 31.307] | 466.4 [464.4, 468.1] |
| Correlated ρ=.50 | Traditional MFVB-DSS | 0.2915 [0.2639, 0.3219] | 0.1387 [0.1261, 0.1558] | 0.0347 [0.0325, 0.0371] | 0.0683 [0.0602, 0.0772] | 10.144 [8.781, 11.626] | 0.0187 [0.0179, 0.0195] | 10.162 [8.796, 11.647] | 414.3 [414.1, 414.5] |
| Correlated ρ=.50 | RAT-Flow | 0.3475 [0.316, 0.38] | 0.1729 [0.1614, 0.1844] | 0.0446 [0.0425, 0.0467] | 0.0705 [0.0583, 0.083] | 22.713 [21.859, 25.855] | 0.1075 [0.0959, 0.1204] | 22.895 [22.004, 26.013] | 463.7 [461.7, 466.5] |
| Correlated ρ=.75 | Traditional MFVB-DSS | 1.309 [1.051, 1.663] | 0.5435 [0.4722, 0.6291] | 0.0727 [0.067, 0.0789] | 0.1194 [0.107, 0.1321] | 10.385 [9.14, 11.764] | 0.0195 [0.019, 0.0207] | 10.405 [9.164, 11.778] | 414.4 [414.3, 414.5] |
| Correlated ρ=.75 | RAT-Flow | 1.397 [1.128, 1.748] | 0.6036 [0.5022, 0.7244] | 0.0842 [0.0761, 0.0935] | 0.1327 [0.1181, 0.1473] | 25.799 [23.4, 28.081] | 0.1088 [0.0995, 0.1232] | 26.467 [23.605, 28.369] | 466.8 [463.2, 468.5] |

## B. Outcome family

| Setting | Method | Pairwise SKL ↓ | Marginal SKL ↓ | Marginal W1 ↓ | PIP RMSE ↓ | Fit (s) | 5,000 draws (s) | Total (s) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic Poisson | Traditional MFVB-DSS | 0.8175 [0.7147, 0.9388] | 0.4779 [0.4453, 0.5116] | 0.0093 [0.0077, 0.011] | 0.2939 [0.2904, 0.2974] | 10.507 [8.821, 12.102] | 0.021 [0.0192, 0.0239] | 10.528 [8.84, 12.126] | 415.5 [415.3, 415.6] |
| Synthetic Poisson | RAT-Flow | 2.71 [2.201, 3.261] | 1.109 [0.9349, 1.314] | 0.0127 [0.0106, 0.0151] | 0.2985 [0.2947, 0.3025] | 22.437 [20.786, 24.031] | 0.1044 [0.0902, 0.1137] | 22.557 [20.878, 24.118] | 465.5 [462.3, 467.4] |
| Synthetic binary / logistic | Traditional MFVB-DSS | 9.514 [9.081, 9.933] | 5.887 [5.471, 6.32] | 0.825 [0.7387, 0.9145] | 0.2517 [0.2459, 0.2571] | 6.047 [5.602, 6.882] | 0.0201 [0.0193, 0.0209] | 6.066 [5.62, 6.906] | 415 [414.9, 415.1] |
| Synthetic binary / logistic | RAT-Flow | 6.926 [6.325, 7.542] | 3.817 [3.312, 4.363] | 0.7753 [0.6921, 0.8651] | 0.2634 [0.2552, 0.2712] | 81.19 [79.98, 82.448] | 0.5904 [0.5672, 0.6093] | 81.766 [80.461, 83.024] | 523.8 [522.6, 525] |

Simulation recovery and selection entries are means with paired-seed 95% percentile bootstrap intervals (100 scheduled seeds, 5,000 resamples).

Within each seed, pairwise SKL is the median of valid KDE-based scores over ten prespecified pairs of true active coefficients. PIP RMSE compares each predictor’s PIP with its true 0/1 inclusion.

SKL and W1 compare fitted draws with the matched R ESS posterior. Each W1 entry uses the median of coordinate-wise empirical Wasserstein-1 distances over true active coefficients in simulations or original predictors in real data, including draws at zero.

Fit includes checkpoint evaluation. Sampling covers 5,000 posterior draws. VI total includes fit and sampling. Peak RSS is the measured peak of the fit and draw process in MiB.

Simulation times and peak RSS are medians with paired-seed 95% bootstrap intervals. Each total is formed within seed before aggregation.

For six Poisson seeds, RAT-Flow had no valid pairwise KDE score. The paired SKL comparison uses the remaining 94 seeds for both methods.
