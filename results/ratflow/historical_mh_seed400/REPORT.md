# Gaussian baseline, seed 400 — recovering the manuscript MH benchmark

**The slow benchmark reproduced.** All eight chain seeds, acceptance rates and final proposal-SD summaries match the manuscript run to the saved precision. The replay took **2,689.499 s** for eight sequential chains, 21.0% above the historical 2,222.573 s. All 80 logged acceptance-rate checkpoints match. Both jobs saved trajectory summaries only, which limits the comparison to the recorded statistics.

## Source and data

The fixed-length driver still exists on MSI at `~/NFlow/test/run_mh_hard_dss.R`. Its SHA-256 is `3b4040c18d9a9d12be0f72438530640e266496f002e4fa4579e57288af5388dc`. The Positron revision `7182de50/MatK.R` of the same file, saved on July 28 at 08:49 UTC, matches after converting CRLF to LF. Its original Windows SHA-256 is `6a4cd92c8454e534fca8270aff02f02b2810c664675bec103bb529b48abb2b56`. The historical Slurm log records the exact invocation, host and stopping rule. The raw seed-400 CSV and the manuscript runtime table agree. [Recovered R source](../../../test/AAAI/historical_mh/run_mh_hard_dss.R) · [Original Slurm output](../../../data/ratflow/historical_mh_seed400_msi/original/mh8-n160p100-14277406_1.out) · [Historical per-seed table](../runtime_raw.csv)

No Git commit was found for the fixed driver. Commit `36da693590245f046a5b23973c6dd0d984efe9bf` contains the later diagnostic version (blob `041ee039df62d166cf1f95b98afabfaf1649a0af`). It runs interleaved chain segments with R-hat/ESS stopping and accepts different positional arguments. The supplementary pseudocode corroborates the original chain schedule. The recovered R program executes the 40,000 post-warmup sweeps and writes only chain summaries and timings. [Later R driver](../../../test/AAAI/run_mh_hard_dss.R) · [Historical Slurm launcher](../../../test/AAAI/mh_array.sh)

## Run and timing

From `~/NFlow`, the launcher loads the cluster R module, sets OpenMP, MKL and OpenBLAS to one thread and executes the following command. The replay writes to its own directory.

```bash
/usr/bin/time -v Rscript test/run_mh_hard_dss.R data/n160p100/manifest_n160p100.csv 1 data/ratflow/historical_mh_seed400_msi 8 50000 10000 0.10 12345 5000
```

| Elapsed seconds | Manuscript, acn110 | Replay, acn04 |
|---|---:|---:|
| Chain 1 · seed 100400 | 280.539 | 352.665 |
| Chain 2 · seed 200400 | 273.313 | 332.169 |
| Chain 3 · seed 300400 | 279.242 | 334.705 |
| Chain 4 · seed 400400 | 278.505 | 339.287 |
| Chain 5 · seed 500400 | 274.851 | 333.564 |
| Chain 6 · seed 600400 | 277.283 | 329.796 |
| Chain 7 · seed 700400 | 280.145 | 332.590 |
| Chain 8 · seed 800400 | 278.665 | 334.680 |
| Sum of chain timers | **2,222.543** | **2,689.456** |
| R's eight-chain job total | **2,222.573** | **2,689.499** |
| External R process wall | **2,223.86** | **2,690.34** |

Original Slurm job `14277406_1` used one core on `acn110`. The 100-seed manuscript median was 2,326.0975 s. Replay job `9743513_1` used one core on `acn04`, AMD EPYC 7763, Rocky Linux 8.10, R 4.2.2 (2022-10-31), and the cluster R's `libRblas.so`. Both jobs recorded 99% CPU. Peak RSS was 121,712 KiB originally and 121,716 KiB on replay (118.86 MiB). The replay used 2,669.15 s of user CPU and 3.22 s of system CPU. The original logs do not identify the R patch version or clock speed. A workstation attempt stopped during chain 2 when execution moved to MSI. All replay measurements above come from the completed MSI job. [Replayed chain summaries](mh_chain_summary.csv) · [R summary](mh_runtime_summary.csv) · [Replay hardware and R session](../../../data/ratflow/historical_mh_seed400_msi/slurm-9743513_1.out) · [Replay external timer](../../../data/ratflow/historical_mh_seed400_msi/slurm-9743513_1.err) · [Original external timer](../../../data/ratflow/historical_mh_seed400_msi/original/mh8-n160p100-14277406_1.err) · [100-seed summary](../runtime_summary.csv)

## What the time measures

With 96 training observations, 100 predictors and 201 latents, each scalar proposal in R rebuilds all coefficients as `V * (W > W0)`, multiplies the full design by that vector and sums all squared residuals and all squared latents. Even a proposal that leaves every coefficient unchanged pays this cost. It caches the current state's log posterior. Each chain makes 10,050,000 proposals and one initial evaluation. The eight chains therefore perform **80,400,008 full posterior evaluations**, including the eight initial evaluations outside the per-chain timers. The matrix products alone visit 771,840,076,800 design entries. The measurements identify the repeated work but give no per-operation share of elapsed time.

The modern Python launcher starts eight R processes per 5,000-sweep block. Each calls a compiled C++ kernel. It rebuilds the linear predictor once per sweep, updates affected columns for a proposal, and reuses the likelihood whenever the coefficients are unchanged. A threshold move can change several columns. When the predictor changes, likelihood evaluation still visits all observations. The prior difference uses only the proposed coordinate. The modern program also writes the full latent states and checks convergence after 50,000 sweeps. This baseline required no extension. [Modern launcher](../../../test/AAAI/camera_ready_hpc/mh.py) · [Modern kernel](../../../test/AAAI/camera_ready_hpc/mh_kernel.cpp)

The modern record gives **127.378 s** summed across chain-process walls (15.922 s per chain), **18.178 s** of parallel sampling wall time, **166.099 s** of diagnostics and **202.696 s** for the complete MH phase. The manuscript and modern chain sums differ by **17.45×** before any parallel-wall comparison. Concurrent execution gives a separate **7.01×** ratio between the modern sum and parallel wall. The 127.378 s includes R process startup. The C++ kernel calls including chain writes account for 20.954 s summed. The replay and modern jobs used the same AMD EPYC 7763 model on different hosts and still differed by **21.11×** in summed chain time. These measurements cannot separate the effects of compiled execution and cached updates, or assign the 21.0% variation between the two pure-R runs to a hardware cause. [Per-chain clocks](../../../data/ratflow/config_audit_work/raw/mh/baseline/seed_400/rounds/0000050000/chain_times.csv) · [Modern summary](../../../data/ratflow/camera_ready_hpc_tables/mh/baseline/seed_400/summary.json) · [Modern node and complete phase wall](../../../data/ratflow/camera_ready_hpc_tables/mh/baseline/seed_400/attempts/9245917_0_9245917_1796843770705424632/phases/mh.json)

Both methods use the same hard-DSS Gaussian target and scalar Gaussian random-walk mechanism *conditional on the same input*. The actual modern split used NumPy and the old split used R. Only **57 of 96** training rows overlap despite split seed 12345. On identical data and RNG a saved comparison reproduced all 201 latent coordinates over the first 201 sweeps, including two adaptation updates. It does not establish identical posteriors for the two different splits. [Matched-input kernel check](../../../data/ratflow/camera_ready_preflight_seed400/mcmc/kernel_check.csv)

## Specification to preserve

Node selection can follow availability. Freeze the recovered R bytes, the historical launcher (LF SHA-256 `2f42deba099ed0eb06ee3407487eb7506e441fb8b23da82b94ac02ec0e4bb534`), original CSVs and R split (`set.seed(12345); sample.int(160)`, first 96 rows). In the baseline manifest, row 1 uses known variance 1. The manifest, design/response and truth SHA-256 values are respectively `cfbf4baab40c91731d281a0d41923b92c3ea3d2093de8c7499bf8199a3a5b9c4`, `b16f7d5105446182b8527a6d054082cef9b505023fb90c5b4f2fd756ddfbb5a7` and `d2652fc34937b74452e7eae1a65ed985d9f60568d7f426fd3952674b7fcbf24a`. [Baseline manifest](../../../data/n160p100/manifest_n160p100.csv)

Use one R process and one CPU. In chain order 1–8 seed with `400 + 100000*c` and initialize all latents from independent standard normals. Propose in V, W, W0 order, starting every SD at 0.10. Every 100 warmup sweeps update each log SD by `0.5 / sqrt(iter/100) * (acceptance - 0.44)`, with SD bounds [0.0001, 2]. Stop at exactly 50,000 sweeps including 10,000 warmup. Print every 5,000. Preserve all three clocks (per-chain, R's eight-chain total and external process wall), node, R/BLAS version and RSS. The recovered likelihood is Gaussian. Any future Poisson or Bernoulli likelihood would be a separately identified extension of this benchmark.
