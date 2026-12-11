# Table 4. Architecture comparison in challenging regimes

| Setting | Method | Pairwise SKL ↓ | Marginal SKL ↓ | Marginal W1 ↓ | PIP RMSE ↓ | Fit (s) | 5,000 draws (s) | Total (s) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weak signal | Traditional MFVB-DSS | 0.3808 [0.3268, 0.442] | 0.1281 [0.1094, 0.1484] | 0.027 [0.0237, 0.0304] | 0.2317 [0.2249, 0.2389] | 8.35 [7.448, 9.493] | 0.019 [0.0186, 0.0201] | 8.374 [7.475, 9.511] | 414.4 [414.2, 414.6] |
| Weak signal | Generic affine | 2.148 [1.669, 2.677] | 0.7424 [0.6437, 0.8454] | 0.0452 [0.0409, 0.0496] | 0.2465 [0.2393, 0.2535] | 87.627 [82.227, 99.397] | 0.271 [0.2482, 0.2862] | 87.96 [82.453, 99.683] | 490.7 [490.3, 491.1] |
| Weak signal | RAT-Flow | 1.567 [1.159, 2.072] | 0.5962 [0.525, 0.6748] | 0.0401 [0.0362, 0.0442] | 0.245 [0.2378, 0.2522] | 59.493 [58.289, 60.084] | 0.3466 [0.3357, 0.3739] | 59.864 [58.642, 60.593] | 479.4 [477.8, 481.8] |
| Weak signal | Thinner / signal-partition | 2.028 [1.561, 2.564] | 0.7329 [0.6332, 0.8437] | 0.0486 [0.044, 0.0533] | 0.2447 [0.2372, 0.2519] | 128.1 [120.1, 144.7] | 0.3692 [0.3145, 0.3944] | 128.5 [120.4, 145.1] | 490.9 [490.3, 491.4] |
| Low SNR | Traditional MFVB-DSS | 0.3339 [0.2999, 0.3742] | 0.1578 [0.1421, 0.1776] | 0.0942 [0.0873, 0.1016] | 0.2055 [0.1981, 0.213] | 11.76 [9.153, 17.293] | 0.0192 [0.0187, 0.02] | 11.78 [9.171, 17.321] | 414.4 [414.1, 414.6] |
| Low SNR | Generic affine | 0.6012 [0.5121, 0.7058] | 0.2951 [0.2546, 0.3399] | 0.1248 [0.1169, 0.1333] | 0.2123 [0.2041, 0.2206] | 355.4 [344, 372.6] | 0.4677 [0.4278, 0.5447] | 355.8 [344.4, 373.1] | 522.9 [522.1, 523.4] |
| Low SNR | RAT-Flow | 0.381 [0.3466, 0.4194] | 0.1399 [0.1282, 0.1516] | 0.0916 [0.0862, 0.0971] | 0.2341 [0.2258, 0.2426] | 289.1 [286.6, 291.7] | 0.6859 [0.6717, 0.7402] | 289.9 [287.3, 292.6] | 512.2 [511, 513.4] |
| Low SNR | Thinner / signal-partition | 0.4076 [0.3689, 0.4491] | 0.16 [0.1433, 0.1788] | 0.104 [0.095, 0.114] | 0.2648 [0.2371, 0.3002] | 565.5 [553.3, 600.1] | 0.6655 [0.5523, 0.7253] | 566 [553.8, 601.1] | 533.2 [532.6, 534.2] |
| High-dimensional (p>n) | Traditional MFVB-DSS | 3.677 [2.695, 4.763] | 1.844 [1.337, 2.397] | 0.1521 [0.125, 0.1823] | 0.0849 [0.0754, 0.0944] | 11.22 [9.979, 12.56] | 0.0832 [0.0798, 0.0851] | 11.306 [10.048, 12.656] | 438 [437.8, 438.2] |
| High-dimensional (p>n) | Generic affine | 9.233 [7.601, 10.979] | 5.154 [4.132, 6.221] | 0.3267 [0.2817, 0.3725] | 0.1373 [0.1293, 0.1445] | 4176.9 [3904.2, 4621.7] | 3.216 [3.12, 3.292] | 4180.9 [3907.2, 4623.9] | 1154.9 [1146.4, 1160.7] |
| High-dimensional (p>n) | RAT-Flow | 2.876 [2.04, 3.815] | 1.608 [1.13, 2.161] | 0.1542 [0.1304, 0.1811] | 0.0794 [0.07, 0.0888] | 2987.4 [2831.4, 3423] | 1.923 [1.862, 2.026] | 3014.9 [2841.8, 3434.9] | 1042.9 [1037.3, 1045.7] |
| High-dimensional (p>n) | Thinner / signal-partition | 9.453 [7.86, 11.124] | 5.623 [4.52, 6.808] | 0.3436 [0.2927, 0.3951] | 0.1396 [0.1318, 0.1471] | 5894.8 [5473.5, 6277.6] | 3.847 [3.652, 4.167] | 5899.3 [5477.2, 6284] | 1225.6 [1224.1, 1226.2] |

Simulation recovery and selection entries are means with paired-seed 95% percentile bootstrap intervals (100 scheduled seeds, 5,000 resamples).

Within each seed, pairwise SKL is the median of valid KDE-based scores over ten prespecified pairs of true active coefficients. PIP RMSE compares each predictor’s PIP with its true 0/1 inclusion.

SKL and W1 compare fitted draws with the matched R ESS posterior. Each W1 entry uses the median of coordinate-wise empirical Wasserstein-1 distances over true active coefficients in simulations or original predictors in real data, including draws at zero.

Fit includes checkpoint evaluation. Sampling covers 5,000 posterior draws. VI total includes fit and sampling. Peak RSS is the measured peak of the fit and draw process in MiB. High-dimensional RAT-Flow total includes its MFVB donor fit once.

Simulation times and peak RSS are medians with paired-seed 95% bootstrap intervals. Each total is formed within seed before aggregation.

For RAT-Flow, weak signal uses K=16, T=0.02, LR=0.0001. Low SNR uses K=32, T=0.075, LR=0.0001. High dimension uses K=64, T=0.1, LR=0.00005 and the same-seed MFVB support/slab initialization.
