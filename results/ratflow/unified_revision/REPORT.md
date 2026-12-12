# RAT checkpoint selection and high-dimensional tuning

For the high-dimensional ten-seed experiment, freeze **K=32, fixed T=0.10, initial LR=5×10⁻⁶ and 800 epochs**. Mean Pairwise SKL was **0.795** using the ten seed-specific checkpoints selected against R ReLU ESS. Giving every seed the same checkpoint yields **1.046** at epoch 300. Both figures describe the tuning seeds. [Frozen settings and readout epochs](../../../test/AAAI/unified_revision/protocol.json)

## Eight frozen configurations, seed 400

Every fit completed 800 epochs. The eight exact replays recovered the archived loss, gradient norm, learning rate and temperature at every epoch, and reproduced the two saved sets of coefficient draws, gate indicators and PIPs for each setting. We scored all 1,057 eligible historical checkpoints against the matched R ReLU ESS chains. Every checkpoint had 5,000 posterior draws and valid scores for all ten active pairs and all ten active marginals.

The readout epoch minimizes Pairwise SKL, breaking ties by Marginal SKL and then by earlier epoch. Each seed-400 choice can now be applied as a **fixed epoch** to later seeds. The short-fit column gives the previously reported posterior on this same seed. Fit time covers the original full 800-epoch run on one CPU thread. Total adds generation of 5,000 draws from the chosen weights. The extra work of reconstructing and scoring the entire grid is separate.

| Setting | Old epoch · Pairwise SKL | Chosen epoch | Chosen Pairwise | Chosen Marginal | Epoch 800 Pairwise | Epoch 800 Marginal | Full fit (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian baseline | 130 · 0.0324 | 25 | 0.0266 | 0.0072 | 0.0326 | 0.0098 | 10.36 | 10.54 |
| AR(1) ρ=.25 | 121 · 0.0423 | 25 | 0.0301 | 0.0081 | 0.0427 | 0.0088 | 10.44 | 10.59 |
| AR(1) ρ=.50 | 100 · 0.0525 | 730 | 0.0388 | 0.0122 | 0.0632 | 0.0123 | 10.44 | 10.58 |
| AR(1) ρ=.75 | 150 · 0.0928 | 601 | 0.0745 | 0.0180 | 0.0813 | 0.0169 | 10.44 | 10.63 |
| Poisson | 130 · 0.4237 | 25 | 0.4099 | 0.1225 | 0.4556 | 0.2307 | 10.52 | 10.69 |
| Synthetic logistic | 150 · 1.3520 | 50 | 1.3114 | 0.4438 | 3.5624 | 1.7028 | 12.08 | 12.31 |
| Weak signal | 150 · 0.1175 | 175 | 0.1171 | 0.0324 | 0.1496 | 0.0544 | 20.78 | 20.98 |
| Low SNR | 171 · 0.1301 | 100 | 0.1264 | 0.0519 | 0.2661 | 0.1023 | 11.42 | 11.53 |

The largest endpoint deterioration occurred in synthetic logistic. Between epochs 50 and 800, validation NLL fell from 0.555 to 0.517 while median posterior SD across the ten active coefficients fell from 1.008 to 0.684. The reference median SD was 1.387. Pairwise and Marginal SKL both worsened, and the selected support shrank from five to two. In low SNR, Pairwise SKL more than doubled between epochs 100 and 800. With ρ=.50 and .75 the best joint posterior occurred much later. For ρ=.75 the endpoint's marginal score was slightly lower, but epoch 601 better preserved the pairwise distributions.

[Selected and terminal checkpoints](first_eight_selected.csv) · [All 1,057 checkpoint scores, draws and weights](first_eight_checkpoint_scores.csv)

## High dimension, seeds 400–409

Each candidate used the same ten Gaussian datasets (n=100, p=500, ten active coefficients, 60/20/20 split), same-seed MFVB donor and matched R ReLU ESS reference. The archived seed-400 reference was reused. The other nine were regenerated locally with the original R sampler. Each fit ran 800 epochs. At each multiple of 100 we retained the weights and generated 5,000 hard posterior draws with common random numbers across epochs. For each seed, we took the lowest Pairwise SKL among comparable checkpoints, with Marginal SKL and earlier epoch breaking ties. Each seed's SKL is a median over its ten prescribed pairs or ten active marginals. The averages below weight the ten seeds equally.

| K | Fixed T | Initial LR | Pairwise mean | Median | SD | Marginal mean | Best common epoch · Pairwise mean | Total (s), median | Peak MiB, max | Selected epochs (epoch × seeds) |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| 8 | .075 | 5e-6 | .888 | .535 | .928 | .453 | 800 · 1.040 | 72.3 | 521 | 100×3, 200×1, 400×2, 600×1, 700×1, 800×2 |
| 16 | .075 | 5e-6 | .843 | .551 | .771 | .446 | 500 · 1.053 | 138.1 | 548 | 100×4, 200×3, 800×3 |
| 24 | .075 | 5e-6 | .830 | .565 | .716 | .439 | 400 · 1.043 | 180.3 | 587 | 100×5, 200×2, 300×1, 800×2 |
| 32 | .075 | 5e-6 | .806 | .567 | .681 | .422 | 300 · 1.048 | 233.1 | 617 | 100×5, 200×3, 700×2 |
| 32 | .05 | 5e-6 | .816 | .571 | .692 | .440 | 400 · 1.055 | 237.1 | 614 | 100×6, 200×1, 400×1, 700×2 |
| **32** | **.10** | **5e-6** | **.795** | **.559** | **.684** | **.415** | **300 · 1.046** | **236.6** | **615** | **100×5, 200×3, 700×1, 800×1** |
| 32 | .10 | 2.5e-6 | .900 | .552 | .908 | .440 | 800 · 1.044 | 234.6 | 626 | 100×3, 300×3, 400×1, 500×1, 800×2 |
| 32 | .10 | 1e-5 | .834 | .612 | .655 | .435 | 100 · 1.075 | 233.8 | 613 | 100×8, 400×1, 700×1 |

All 80 fits yielded an eligible posterior. Of 640 checkpoints, three lacked a density estimate for one active pair and one marginal (seed 403, LR=1e-5, epochs 500, 600 and 700). They remain in the full checkpoint table and were ineligible for selection. The gain from K=24 to K=32 at T=.075 was 2.9%. The wider K=48 search and further donor calibration did not meet their prespecified conditions. [Candidate summaries](p_gt_n_candidate_summary.csv) · [Per-seed scores with selected and terminal checkpoints](p_gt_n_per_seed.csv) · [All checkpoint scores](p_gt_n_checkpoint_grid.csv) · [Common-epoch comparisons](p_gt_n_common_epoch.csv)

### What improves

The mean gain over the K=8 starting configuration came mainly from seeds 400 and 408, whose Pairwise SKLs fell by 0.918 and 0.376. The starting configuration had a slightly lower median across seeds (.535 versus .559). With a single checkpoint common to every seed, the best means for the two configurations were similar (K=8 at epoch 800, 1.040 and K=32 at 300, 1.046).

On **seed 400**, the selected K=32 posterior achieved **1.964 Pairwise / 0.887 Marginal** at epoch 700. Its Pairwise SKL was below Generic affine (2.112), Semantic-Affine (2.284) and historical K=64 RAT (2.279). Generic affine still had a lower Marginal SKL (0.790). With a common epoch of 300, this seed's K=32 Pairwise SKL was **2.926**. The architecture comparisons here use the archived single-seed observations and their original checkpoint rules. [Seed-400 controls](../unified_camera_ready/per_seed_scores.csv) · [Historical K=64 matrix](../camera_ready_100C/experiment_matrix.csv)

The winning ten seed-specific epochs in seed order were **700, 100, 200, 100, 200, 100, 100, 100, 800, 200**. Their mean marginal W1 was .093, TPR .800, FPR .0012, AUROC .965, AUPRC .876, support size 8.6 and test MSE 1.608. Epoch 300 gave mean Pairwise/Marginal SKL **1.046/.557** and the terminal epoch gave **1.368/.767**. The seed-specific scores use the reference both to choose and to evaluate the posterior. Epoch 300 can be applied to a new seed without looking at its reference.

Some underdispersion remains. For 94 of the 100 true active coefficients there were at least 50 nonzero draws from both posteriors. The median reference-to-RAT ratio of conditional coefficient SDs exceeded one in every seed, with a median of 1.31 across seeds. The corresponding conditional effect magnitudes were close (median reference-to-RAT ratio .975 over comparable coordinates and seeds). [Conditional coefficient estimates](../../../data/ratflow/unified_revision/p_gt_n/moments/k32_t100_lr5/active_coordinates.csv)

The frozen fit uses K_q=16 and K_g=16, 64 ELBO samples per step and the original two-hidden-layer, width-64 conditioner. The 100-epoch warmup is followed by 70 stages of ten epochs. LR decays by a factor of .9 per stage to a floor of 2.5e-6. The gate starts at 1.15 times the MFVB donor logit plus .75. The conditional slab mean multiplier is 1 and the SD multiplier is 1.18. On a single CPU thread the median full fit was 230.73 s, generation of 5,000 draws took 6.05 s and median peak RSS was 585 MiB. These wall times were measured with concurrent local fits. Computing the eight checkpoint posteriors and scores for selection brought median fit-plus-grid time to 287.25 s, excluding data, reference and donor preparation. [Matched inputs and hashes](../../../data/ratflow/unified_revision/inputs/p_gt_n/case_index.csv) · [Weights, posterior draws, configurations and training logs](../../../data/ratflow/unified_revision/p_gt_n/runs)
