# Gaussian and Poisson joint posterior recovery

[Source panels](../../../figures/ratflow/joint.pdf) · [Camera-ready Figure 1](../../../papers/aaai/Figures/intro_joint.pdf) · [Formal fits](vi_per_seed.csv)

The right panel supplies the non-Gaussian example in Figure 1. The local [Poisson](../../../data/ratflow/unified_formal/poisson_active.npz) and [Gaussian](../../../data/ratflow/unified_formal/baseline_active.npz) archives retain the ten active columns for each method and seed. Arrays `cols401` use zero-based indices. `rat401` and `mcmc401` preserve the original 5,000 rows.

**Panel (a).** This figure was selected from the prespecified active pairs in the Gaussian baseline according to joint posterior agreement between RAT-Flow and the matched MCMC reference.

**Panel (b).** The Poisson pair was selected after visual comparison of the prespecified candidates. It ranked fifth by Pairwise SKL and fourth by integrated KDE overlap. The two distinct high-density regions made their alignment easier to inspect than in the second-ranked SKL pair, where more than 86% of draws from each method were at the origin. Both panels are selected examples.

| Setting | Seed | (j, k), one-based | Pairwise SKL | Marginal SKL, j | Marginal SKL, k | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian baseline | 405 | (66, 50) | 0.024128163 | 0.006976980 | 0.006036202 | 93.39% |
| Poisson | 401 | (34, 62) | 0.035780821 | 0.004866715 | 0.022150989 | 92.56% |

**Gaussian.** We selected seed 405 after comparing candidates at full draw range. Each of the five shared levels gives a single closed contour for each method, including the outermost level. The central regions align closely and the tails are easy to compare at print size. The highest-overlap pair (seed 402, variables 50 and 85) had a separate RAT-Flow contour at the outermost level. The displayed pair ranks 16th by Pairwise SKL and 21st by overlap. Its sample correlations are small (RAT-Flow 0.022, MCMC −0.016).

**Poisson.** The two main peaks lie close to (0, 0) and (−0.31, 0) for RAT-Flow and (0, 0) and (−0.33, 0) for MCMC. Both methods give two distinct loops at the shared 50% mixture contour. The outer contours differ more below the horizontal axis. Both coefficients equal zero in 2,341 RAT-Flow draws and 2,351 MCMC draws. Both are nonzero in 167 and 201 draws, respectively.

## Selection and plotting

- The unified formal runs used seeds 400–409. For each seed the [formal scorer](../../../test/AAAI/unified_formal/posterior_metrics.py) orders the ten true active coefficients by decreasing absolute magnitude and takes the first ten unordered pairs in that order. Both selected RAT-Flow fits used epoch 25.
- We verified all 40 source file hashes against the formal fit records, then used all 5,000 saved RAT-Flow draws and all 5,000 matched R ReLU-ESS draws per seed. The two coordinates came from the same draw in each sample. We retained zeros and extremes. All pair and marginal SKLs were checked against the archived scores using the [original scoring grids](../../../Python/metric.py).
- We fitted a bivariate Gaussian KDE to each sample using SciPy's Scott rule and its full sample covariance. Overlap integrates the pointwise minimum of the two KDEs. Each common grid spans the pooled extrema plus four kernel standard deviations on each side, using the larger bandwidth on each axis. Grids used 161 points per axis, with finer spacing for narrow Poisson kernels. We inspected overlays of the leading candidates and checked the selected pairs on 501 × 501 grids. The selected overlap changed by less than 0.01 percentage points in each panel.
- Within each panel, both methods use the same five absolute density thresholds. These enclose 25%, 50%, 80%, 95% and 99% of the equal-weight mixture of the two KDEs. Both axes show the full draw range at equal units per length. No rescaling, thinning or conditioning on joint inclusion was applied. Coordinates are listed as (horizontal, vertical) in the table and omitted from the axis titles. All contour components are shown.

| Panel | Density thresholds, inner to outer |
|---|---|
| Gaussian | 7.581002, 5.104553, 1.974415, 0.4897533, 0.1004693 |
| Poisson | 76.02973, 40.42445, 14.57114, 0.6103695, 0.12813 |

## Sources

The formal archive is `unified_formal_3deb6d3e93b5e853`. Each RAT-Flow file is `runs/<setting>/seed_<seed>/rat/posterior.npz` (array `B`). Its matched `mcmc_beta_draws.csv.gz` is identified by `cases/<setting>/seed_<seed>.json`. Column `b0` corresponds to coefficient 1. The local score files are `data/ratflow/unified_formal/pair_scores.csv` and `feature_scores.csv`.

<details>
<summary>Selected source files, SHA-256</summary>

- baseline, 405, RAT-Flow `666f9b99eebf97ef13444aa88b9a3b722b33ef452da10d77a8bb4b956c851b89`
- baseline, 405, MCMC `005451af30b5d903c46467042a98dc76210d41d2528d9b07829b387495dd743a`
- poisson, 401, RAT-Flow `ca0e90505ec0cccaef13cb2a72e7f16583d2ad944c0d2ffc58343f871ee3058c`
- poisson, 401, MCMC `90ebb54ca9309989204fe5fea9ceecfadfd71006d093820326d6f8914a38f60d`

</details>

## Candidate ranking

Each setting is sorted independently by ascending Pairwise SKL. Overlap ranks use the full-range screening grids, with rank 1 denoting the largest overlap. Bold entries identify the plotted pairs.

<details>
<summary>All 100 Gaussian and 100 Poisson candidates</summary>

| SKL rank | Gaussian seed (j, k) | SKL | Overlap | Overlap rank | Poisson seed (j, k) | SKL | Overlap | Overlap rank |
|---:|---|---:|---:|---:|---|---:|---:|---:|
| 1 | 401 (34, 11) | 0.013787826 | 94.803% | 2 | 401 (34, 41) | 0.028863522 | 93.416% | 2 |
| 2 | 402 (50, 85) | 0.016481423 | 94.833% | 1 | 406 (48, 19) | 0.032739724 | 94.859% | 1 |
| 3 | 402 (50, 4) | 0.018155823 | 94.270% | 4 | 408 (56, 59) | 0.032829658 | 89.562% | 12 |
| 4 | 404 (62, 33) | 0.018235115 | 94.039% | 10 | 404 (62, 52) | 0.033613560 | 91.960% | 6 |
| 5 | 405 (66, 36) | 0.018864089 | 94.421% | 3 | **401 (34, 62)** | 0.035780821 | 92.549% | 4 |
| 6 | 403 (83, 87) | 0.018999580 | 94.170% | 6 | 408 (56, 65) | 0.039063880 | 88.077% | 23 |
| 7 | 401 (34, 30) | 0.021020888 | 93.716% | 12 | 401 (62, 45) | 0.039444799 | 93.123% | 3 |
| 8 | 408 (56, 65) | 0.021116568 | 94.089% | 7 | 405 (99, 13) | 0.041817727 | 89.826% | 11 |
| 9 | 400 (82, 13) | 0.022076069 | 94.185% | 5 | 409 (57, 88) | 0.042323283 | 92.064% | 5 |
| 10 | 407 (18, 89) | 0.022288119 | 93.784% | 11 | 409 (57, 66) | 0.046828359 | 91.186% | 7 |
| 11 | 402 (50, 73) | 0.022444270 | 93.024% | 23 | 407 (96, 95) | 0.049167806 | 89.232% | 15 |
| 12 | 400 (82, 32) | 0.022661092 | 94.071% | 8 | 405 (66, 71) | 0.051089878 | 90.861% | 8 |
| 13 | 408 (56, 4) | 0.022749920 | 93.574% | 16 | 409 (57, 95) | 0.054670960 | 90.056% | 10 |
| 14 | 402 (50, 58) | 0.023276841 | 93.604% | 15 | 407 (96, 16) | 0.059773468 | 89.433% | 14 |
| 15 | 404 (62, 54) | 0.023481620 | 92.895% | 24 | 408 (56, 57) | 0.060583148 | 88.780% | 20 |
| 16 | **405 (66, 50)** | 0.024128163 | 93.394% | 21 | 404 (62, 33) | 0.061964103 | 85.849% | 33 |
| 17 | 400 (82, 53) | 0.025054842 | 93.551% | 18 | 405 (66, 13) | 0.062222252 | 88.969% | 18 |
| 18 | 408 (56, 66) | 0.025110471 | 93.562% | 17 | 409 (57, 76) | 0.065068822 | 87.102% | 27 |
| 19 | 400 (39, 50) | 0.025855574 | 93.525% | 19 | 405 (66, 92) | 0.065289823 | 86.574% | 29 |
| 20 | 409 (57, 66) | 0.026166786 | 93.678% | 13 | 401 (34, 5) | 0.065536991 | 90.840% | 9 |
| 21 | 402 (50, 3) | 0.026181115 | 93.645% | 14 | 401 (34, 45) | 0.066759569 | 89.025% | 17 |
| 22 | 400 (82, 19) | 0.026306832 | 93.413% | 20 | 404 (62, 74) | 0.068147651 | 89.090% | 16 |
| 23 | 402 (58, 85) | 0.026697630 | 92.814% | 25 | 407 (96, 53) | 0.070986983 | 87.572% | 25 |
| 24 | 400 (82, 98) | 0.026961852 | 92.732% | 26 | 405 (66, 51) | 0.073445007 | 88.150% | 22 |
| 25 | 408 (56, 99) | 0.027493891 | 93.223% | 22 | 404 (62, 53) | 0.075113159 | 86.301% | 30 |
| 26 | 405 (99, 13) | 0.028113849 | 92.035% | 39 | 403 (37, 95) | 0.081676628 | 83.525% | 41 |
| 27 | 405 (66, 71) | 0.028941754 | 91.939% | 41 | 407 (96, 38) | 0.083129802 | 89.489% | 13 |
| 28 | 401 (34, 5) | 0.029045851 | 92.555% | 31 | 403 (37, 83) | 0.084026877 | 83.088% | 44 |
| 29 | 402 (50, 1) | 0.029260448 | 92.348% | 32 | 408 (56, 99) | 0.094314881 | 86.794% | 28 |
| 30 | 408 (56, 57) | 0.029393512 | 94.050% | 9 | 402 (50, 82) | 0.095433374 | 82.999% | 45 |
| 31 | 402 (50, 82) | 0.029985962 | 92.647% | 29 | 405 (66, 99) | 0.096496987 | 88.842% | 19 |
| 32 | 404 (62, 97) | 0.031121869 | 92.145% | 36 | 405 (66, 36) | 0.097799066 | 86.065% | 32 |
| 33 | 402 (50, 40) | 0.031235362 | 91.851% | 44 | 408 (56, 66) | 0.097830071 | 88.395% | 21 |
| 34 | 408 (56, 18) | 0.031407227 | 92.125% | 37 | 403 (83, 87) | 0.097938649 | 79.955% | 58 |
| 35 | 404 (62, 52) | 0.031410477 | 91.948% | 40 | 401 (34, 11) | 0.098028859 | 87.354% | 26 |
| 36 | 401 (34, 41) | 0.031807797 | 92.578% | 30 | 402 (50, 73) | 0.102496786 | 82.454% | 47 |
| 37 | 408 (99, 4) | 0.031998715 | 92.320% | 34 | 404 (62, 97) | 0.112550635 | 86.249% | 31 |
| 38 | 404 (62, 2) | 0.033046548 | 91.329% | 49 | 404 (62, 54) | 0.112973238 | 84.672% | 38 |
| 39 | 408 (56, 59) | 0.033637774 | 92.709% | 27 | 406 (69, 48) | 0.113144457 | 85.309% | 36 |
| 40 | 406 (69, 19) | 0.034077531 | 91.887% | 42 | 409 (57, 92) | 0.113661804 | 87.664% | 24 |
| 41 | 406 (69, 53) | 0.034822169 | 91.341% | 48 | 406 (69, 19) | 0.113853567 | 85.355% | 35 |
| 42 | 407 (96, 89) | 0.036075010 | 91.215% | 51 | 408 (56, 42) | 0.117066746 | 83.214% | 42 |
| 43 | 406 (48, 19) | 0.036332968 | 92.215% | 35 | 405 (66, 68) | 0.117437555 | 85.403% | 34 |
| 44 | 407 (96, 78) | 0.036621632 | 91.436% | 45 | 402 (50, 40) | 0.122379004 | 80.490% | 57 |
| 45 | 400 (82, 50) | 0.037026115 | 92.325% | 33 | 407 (96, 89) | 0.124587072 | 81.720% | 51 |
| 46 | 404 (62, 53) | 0.037369326 | 92.123% | 38 | 406 (69, 94) | 0.133417649 | 84.332% | 39 |
| 47 | 406 (69, 94) | 0.038096346 | 91.420% | 46 | 403 (37, 20) | 0.133849692 | 81.652% | 52 |
| 48 | 403 (37, 83) | 0.038307548 | 89.772% | 68 | 409 (57, 35) | 0.134726661 | 83.173% | 43 |
| 49 | 406 (69, 62) | 0.038778591 | 91.013% | 52 | 406 (69, 53) | 0.135168974 | 82.181% | 49 |
| 50 | 402 (50, 71) | 0.039669296 | 92.682% | 28 | 406 (69, 62) | 0.135465856 | 84.950% | 37 |
| 51 | 407 (96, 16) | 0.039960677 | 91.299% | 50 | 403 (37, 87) | 0.139907287 | 76.158% | 71 |
| 52 | 400 (82, 39) | 0.040104395 | 91.360% | 47 | 404 (62, 81) | 0.142025223 | 81.602% | 53 |
| 53 | 404 (62, 92) | 0.040500983 | 90.765% | 55 | 409 (57, 83) | 0.158616051 | 82.236% | 48 |
| 54 | 409 (57, 83) | 0.040787391 | 89.992% | 64 | 407 (96, 67) | 0.162231001 | 82.910% | 46 |
| 55 | 409 (57, 76) | 0.041002281 | 90.803% | 54 | 402 (50, 85) | 0.162731168 | 78.931% | 62 |
| 56 | 403 (37, 95) | 0.041821828 | 89.520% | 71 | 403 (37, 26) | 0.163739134 | 78.801% | 63 |
| 57 | 407 (96, 95) | 0.041880091 | 90.148% | 60 | 403 (37, 32) | 0.164764916 | 81.234% | 54 |
| 58 | 403 (37, 20) | 0.042168600 | 89.285% | 75 | 402 (50, 1) | 0.165755552 | 78.957% | 61 |
| 59 | 401 (34, 62) | 0.042791795 | 90.001% | 63 | 403 (37, 82) | 0.168130256 | 81.145% | 55 |
| 60 | 407 (96, 67) | 0.042791973 | 90.580% | 56 | 409 (83, 76) | 0.175860697 | 81.036% | 56 |
| 61 | 403 (37, 26) | 0.044796867 | 89.290% | 74 | 408 (56, 5) | 0.187722304 | 76.795% | 68 |
| 62 | 407 (96, 38) | 0.044803981 | 89.676% | 69 | 402 (50, 4) | 0.202732570 | 78.181% | 64 |
| 63 | 407 (96, 53) | 0.045231582 | 90.262% | 59 | 407 (96, 18) | 0.202772351 | 84.018% | 40 |
| 64 | 405 (66, 68) | 0.046127537 | 90.958% | 53 | 406 (69, 60) | 0.206971662 | 68.573% | 91 |
| 65 | 408 (56, 5) | 0.046161166 | 90.089% | 62 | 407 (96, 78) | 0.208326230 | 75.940% | 72 |
| 66 | 407 (96, 18) | 0.047336139 | 90.133% | 61 | 407 (96, 46) | 0.213671924 | 77.100% | 67 |
| 67 | 406 (69, 89) | 0.049757860 | 88.916% | 80 | 405 (66, 83) | 0.216599193 | 81.853% | 50 |
| 68 | 405 (66, 13) | 0.050507424 | 90.472% | 57 | 407 (18, 89) | 0.217251820 | 79.622% | 59 |
| 69 | 406 (69, 48) | 0.050997393 | 90.396% | 58 | 409 (57, 54) | 0.223942482 | 79.581% | 60 |
| 70 | 406 (69, 4) | 0.051226004 | 89.851% | 66 | 402 (50, 71) | 0.226219030 | 70.696% | 82 |
| 71 | 404 (62, 74) | 0.051667395 | 89.823% | 67 | 406 (69, 93) | 0.227106376 | 76.280% | 70 |
| 72 | 409 (57, 23) | 0.052287036 | 88.872% | 82 | 402 (50, 58) | 0.228148047 | 74.146% | 74 |
| 73 | 405 (66, 92) | 0.052511156 | 89.171% | 77 | 404 (62, 92) | 0.231844213 | 73.454% | 76 |
| 74 | 403 (37, 82) | 0.053324300 | 88.160% | 85 | 409 (57, 23) | 0.236181678 | 72.483% | 77 |
| 75 | 406 (69, 60) | 0.053703750 | 89.262% | 76 | 403 (37, 2) | 0.242864324 | 77.395% | 65 |
| 76 | 404 (33, 92) | 0.054148378 | 89.928% | 65 | 402 (58, 85) | 0.244781134 | 77.393% | 66 |
| 77 | 406 (69, 93) | 0.054317865 | 89.554% | 70 | 402 (50, 3) | 0.248660847 | 76.430% | 69 |
| 78 | 400 (82, 26) | 0.056093882 | 88.956% | 79 | 408 (99, 4) | 0.271180037 | 67.722% | 95 |
| 79 | 408 (56, 42) | 0.056703107 | 89.153% | 78 | 408 (56, 4) | 0.272686256 | 68.940% | 88 |
| 80 | 401 (34, 26) | 0.057516444 | 91.863% | 43 | 406 (69, 4) | 0.296002947 | 70.720% | 81 |
| 81 | 403 (37, 87) | 0.058197046 | 88.885% | 81 | 400 (82, 13) | 0.315894117 | 70.590% | 84 |
| 82 | 409 (83, 76) | 0.058349358 | 88.675% | 83 | 400 (82, 50) | 0.316268978 | 70.966% | 79 |
| 83 | 404 (62, 81) | 0.063776268 | 88.576% | 84 | 404 (33, 92) | 0.329088158 | 69.859% | 86 |
| 84 | 409 (57, 35) | 0.064496512 | 87.692% | 87 | 401 (34, 30) | 0.334458566 | 70.890% | 80 |
| 85 | 409 (57, 92) | 0.064541912 | 87.201% | 88 | 400 (82, 53) | 0.340226810 | 70.627% | 83 |
| 86 | 409 (57, 88) | 0.067750674 | 85.946% | 91 | 400 (82, 98) | 0.345979659 | 68.493% | 92 |
| 87 | 409 (57, 95) | 0.069963761 | 87.128% | 89 | 405 (66, 50) | 0.356271680 | 74.253% | 73 |
| 88 | 403 (37, 8) | 0.075181868 | 85.846% | 92 | 401 (34, 69) | 0.362392572 | 67.960% | 94 |
| 89 | 401 (34, 44) | 0.075192872 | 85.130% | 94 | 403 (37, 8) | 0.365283574 | 73.864% | 75 |
| 90 | 405 (66, 83) | 0.075633350 | 89.401% | 72 | 401 (34, 26) | 0.374349937 | 71.474% | 78 |
| 91 | 405 (66, 51) | 0.077495937 | 86.828% | 90 | 401 (34, 44) | 0.395951899 | 70.117% | 85 |
| 92 | 405 (66, 99) | 0.078534184 | 87.924% | 86 | 400 (82, 90) | 0.404302023 | 68.750% | 89 |
| 93 | 409 (57, 54) | 0.081574851 | 89.304% | 73 | 400 (82, 32) | 0.415567802 | 64.495% | 97 |
| 94 | 403 (37, 2) | 0.088078753 | 85.324% | 93 | 408 (56, 18) | 0.416428699 | 69.020% | 87 |
| 95 | 401 (34, 45) | 0.111839007 | 84.463% | 95 | 400 (82, 26) | 0.424815290 | 68.174% | 93 |
| 96 | 401 (62, 45) | 0.118223675 | 82.331% | 96 | 406 (69, 89) | 0.458525226 | 64.850% | 96 |
| 97 | 401 (34, 69) | 0.135113633 | 80.817% | 99 | 400 (82, 19) | 0.460314801 | 68.724% | 90 |
| 98 | 407 (96, 46) | 0.175266442 | 81.008% | 98 | 400 (39, 50) | 0.558199253 | 59.313% | 98 |
| 99 | 403 (37, 32) | 0.201828274 | 80.692% | 100 | 400 (82, 39) | 1.009492930 | 56.205% | 99 |
| 100 | 400 (82, 90) | 0.207809074 | 82.046% | 97 | 404 (62, 2) | 1.080726147 | 49.071% | 100 |

</details>
