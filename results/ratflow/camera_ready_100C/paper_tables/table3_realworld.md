# Table 3. Real-world applications

| Setting | Method | Pairwise SKL ↓ | Marginal SKL ↓ | Marginal W1 ↓ | PIP RMSE ↓ | Test MSE ↓ | Test NLL ↓ | Test AUROC ↑ | Test AUPRC ↑ | Fit (s) | 5,000 draws (s) | Total (s) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Boston Housing | Traditional MFVB-DSS | 0.9187 | 0.3989 | 0.0042 | — | 0.3164 | NA | — | — | 8.918 | 0.005 | 8.923 | 409.3 |
| Boston Housing | RAT-Flow | 0.729 | 0.4983 | 0.0123 | — | 0.3207 | NA | — | — | 44.942 | 0.0624 | 45.005 | 429.5 |
| Boston Housing | MCMC (Metropolis–Hastings) | — | — | — | — | — | — | — | — | — | — | 79.386 | 544.5 |
| GSE32448 | Traditional MFVB-DSS | 7.331 | 5.061 | 0.4857 | — | — | 0.6134 | 0.8594 | 0.9219 | 8.469 | 0.0149 | 8.484 | 414 |
| GSE32448 | RAT-Flow | 1.121 | 0.4952 | 0.325 | — | — | 0.4951 | 0.8125 | 0.826 | 25.807 | 5.032 | 39.308 | 451 |
| GSE32448 | MCMC (Metropolis–Hastings) | — | — | — | — | — | — | — | — | — | — | 134.2 | 818.5 |

Each entry refers to one frozen seed-400 fit per method and dataset.

SKL and W1 compare fitted draws with the matched R ESS posterior. Each W1 entry uses the median of coordinate-wise empirical Wasserstein-1 distances over true active coefficients in simulations or original predictors in real data, including draws at zero.

Fit includes checkpoint evaluation. Sampling covers 5,000 posterior draws. VI total includes fit and sampling. Peak RSS is the measured peak of the fit and draw process in MiB. GSE RAT-Flow total includes its MFVB donor fit once.

The MCMC row reports the formal seed-400 Metropolis–Hastings benchmark. Total is the sum of eight chain wall times including warmup and any extensions. The R ESS reference provides the discrepancy target. Dashes mark inapplicable or unevaluated cells. MH memory for Boston Housing, GSE32448 is the largest Slurm-reported benchmark job-step MaxRSS across its allocations.

PIP RMSE has no full-support target here. Table 5B reports the negative controls. Boston test NLL was not defined in the frozen scoring protocol. GSE AUROC and average precision (AUPRC) are computed from saved held-out tumor labels and posterior predictive probabilities. The MH benchmark has no saved prediction scores.
