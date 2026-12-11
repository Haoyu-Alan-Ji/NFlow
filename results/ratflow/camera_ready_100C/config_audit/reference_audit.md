# Posterior reference

**Seed 400 reproduces the frozen reference at binary32 precision in all 11 settings.** All 5,000 coefficient vectors in each chain match in their original order at this precision. Across all coordinates, the largest differences in the mean and sample SD are 2.22e-16 and 1.11e-16; every reference PIP is identical. Tiny binary64 differences remain. This excludes a material change of reference as an explanation for the same-seed result gaps.

The frozen seed-400 comparison and the formal run use the original R ESS-Gibbs ReLU posterior. Each formal setting/seed has one fresh reference shared by all its fitted methods. The hard-DSS Metropolis–Hastings jobs provide a separate computational benchmark. The score records contain a unique data hash and reference hash per accepted setting/seed across all 2,404 fits. Every one of the 902 accepted setting/seeds has both a measured data phase and a reference phase in the accepted Slurm attempt.

The protocol uses 6,000 iterations, 1,000 burn-in, thinning 1, 5,000 retained beta draws, at most 100 bracket proposals per coordinate, and beta_eps 0.05. The coefficient is V × max(W − W0, 0). The reference uses independent unit-normal priors on V, W and W0. R initializes V to the true beta in simulations (zeros for real data), W to ones and W0 to zero. R sets the data seed, then resets RNG to 12345 for its split. The bridge permutes input rows so the R training observations align with the Python split, preserving the patient-level GSE split (24/8/8 patients; 48/16/16 samples). Gaussian uses the original normal likelihood; Poisson and Bernoulli use their likelihood-specific extensions.

| Setting | Fresh references | Likelihood | Protocol | Seed-400 draw CSV vs local freeze |
|---|---:|---|---|---|
| baseline | 100 | gaussian | MATCH | different decompressed draw table |
| rho025 | 100 | gaussian | MATCH | different decompressed draw table |
| rho050 | 100 | gaussian | MATCH | different decompressed draw table |
| rho075 | 100 | gaussian | MATCH | different decompressed draw table |
| weak_signal | 100 | gaussian | MATCH | different decompressed draw table |
| low_snr | 100 | gaussian | MATCH | different decompressed draw table |
| p_gt_n | 100 | gaussian | MATCH | different decompressed draw table |
| logistic_raw_scale | 100 | logistic | MATCH | different decompressed draw table |
| poisson | 100 | poisson | MATCH | different decompressed draw table |
| boston | 1 | gaussian | MATCH | different decompressed draw table |
| gse32448 | 1 | logistic | MATCH | different decompressed draw table |

The last column compares SHA-256 after decompressing both saved seed-400 CSVs. Different text hashes do not by themselves identify a change in the numeric draws. The binary comparison below tests all coefficient values in their stored row/column order. The bridge’s separate input fingerprint covers both serialized input and R source text; the HPC copy adds phase timers.

| Setting | Local seed-400 draw CSV SHA-256 | HPC seed-400 draw CSV SHA-256 |
|---|---|---|
| baseline | `8e335940370221c93383643ea7fcc22706567f632033c99252b3b8aebc06f5e7` | `7f3a7ad8f7b2bc9d96e6ba1e18ae150a87af0dfd363c1005ffc23ee6edf82c12` |
| rho025 | `889756f22d12a53d53eba0e804af8e1e4bc24ecc0fc2b96fb78a4f135ec84daf` | `73360d1506f1be0d71372a1e47be32642e229b64cdf31245760eb2e353ab8a86` |
| rho050 | `327ec5eb5a679c4abe84cbefa7b5a8d1eb843fe3e41483e3d2ef5c5ca4fc6b16` | `ed29a02b8168413e17ae89edd188b4bf0502e6d55b5d146db7cdb162628337f3` |
| rho075 | `561eed3cd2a9d3506c356644ec4939d01c02965f83225795616159f8170f9779` | `e40fcf4f33277e5035970df031a2e0b0a0723ee6c9d4294ac58c2b0403872ac0` |
| weak_signal | `57ed1a09cd84c1c97a06d1f7b967290bc79573e6f710f2860296ed1697aa043b` | `eb70f5d677ca4ad728f8449087ca86293412d357ce79eca9a7cd59133003f283` |
| low_snr | `e999a0f8ba2d16844ca277ef9af663e56b1c4e6fab7c1f105cc742580cdacbaa` | `a44c172e870cba4d3ccca1579297cb567e325ec98d2bf0f18b038dfff54b5a76` |
| p_gt_n | `c04e6ea421c3b63d913999878d7d6b6be4a37aaadadd05e032b33796abf54a4d` | `a28d9a14d4d816de59ede54e28a26a571c7be7a1654f08b43788846a2c0b6b8f` |
| logistic_raw_scale | `7e253b86223f7c6fe61b18326c7d3142b1038b2e1d99e577fbbd6ba878924359` | `85bbd4c3f682bbc9f19276631b866eb8a3da9146296a42121c317b41cbbefbfa` |
| poisson | `6740e6e35984e5ab7998e1cededc73538b1d33810fe21b812d35b596b63aca02` | `114db1eafb069547a91fdd3b948a96928f1f9965cccd5b91aee156ca3f0d7457` |
| boston | `390fc73dda01fff9dc611e526f6ccd1ea3a53cf2ca7cf14bbff72c3e67fe6148` | `57f29280ac47f9520ebd840d3d36869c52aa1c85be955d839b1e2149665d923f` |
| gse32448 | `cebded5a3c531e0d707a4e9f473816759696fcd3489c6a7e4b0b411a4c39e4d7` | `7e6dcb9cd53df084aa16d2b84cae9c6b96cdb8af0d199d5bd2e90c2e9096f4c0` |

After CRLF-to-LF normalization, 0/11 local tables match the HPC uncompressed CSV hash (0/11 pilot files had any CRLF). Text inequality alone cannot establish a difference in coefficient values. The HPC R executable is R 4.2.2 on Linux; the frozen preflight prepare.py names R 4.5.1 on Windows.

### Numeric identity of seed-400 references

Each signed coefficient in CSV order was parsed as a float and packed as little-endian binary64 or binary32. Each digest covers all 5,000 draws and all variables. The last three columns give the largest absolute difference over coordinates in the posterior mean, sample SD and PIP (|beta| > 0.05), comparing the frozen seed-400 chain with the formal seed-400 chain.

| Setting | binary64 identity | binary32 identity | Max mean difference | Max SD difference | Max PIP difference |
|---|---|---|---:|---:|---:|
| baseline | False | True | 4.337e-19 | 1.388e-17 | 0 |
| rho025 | False | True | 1.388e-17 | 1.388e-17 | 0 |
| rho050 | False | True | 2.22e-16 | 1.388e-17 | 0 |
| rho075 | False | True | 4.337e-19 | 2.776e-17 | 0 |
| weak_signal | False | True | 8.674e-19 | 2.776e-17 | 0 |
| low_snr | False | True | 6.939e-18 | 2.776e-17 | 0 |
| p_gt_n | False | True | 3.469e-18 | 1.388e-17 | 0 |
| logistic_raw_scale | False | True | 1.388e-17 | 1.11e-16 | 0 |
| poisson | False | True | 1.735e-18 | 1.388e-17 | 0 |
| boston | False | True | 0 | 1.388e-17 | 0 |
| gse32448 | False | True | 1.388e-17 | 0 | 0 |

**Sources**

- Frozen protocol and seed-400 draws: `data/ratflow/camera_ready_preflight_seed400/ess/_mcmc_original_R/` and `data/ratflow/logistic_signal_scale_seed400/ess/_mcmc_original_R/logistic_baseline/seed_400/`.
- Formal inputs: `~/NFlow/camera_ready_100C/runs/<setting>/seed_<seed>/accepted.json` identifies the attempt. Its `data/data.json`, `reference/reference.json` and `methods/<method>/score/score.json` link the data and reference to the fit. The timing-instrumented R source and exact command are recorded in the reference metadata.
- Frozen deployment: `data/ratflow/camera_ready_hpc_deploy/20261209_seed400_frozen/snapshot/`, including `test/AAAI/camera_ready_hpc/reference.py`, `Python/ratflow/r_bridge.py` and `test/AAAI/run.R`; formal score hashes in `data/ratflow/camera_ready_hpc_tables/summaries/per_seed_scores.csv`.
