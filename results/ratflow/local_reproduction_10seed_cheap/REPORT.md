# 本地十个 seed 的 RAT 与 MFVB 复现

## Part 1 — 核对冻结矩阵的 seed 400

以下均为单个 seed 的 Pairwise SKL。冻结值取自 [experiment_matrix.csv](../camera_ready_100C/experiment_matrix.csv) 的 `pairwise_SKL_seed400` 列。本次 12 个拟合保存的矩阵行及其训练配置文件的 SHA-256 均已逐项核对。

| 设定 | MFVB 矩阵 | MFVB 本地用 100C 输入 | RAT 矩阵 | RAT 本地用 100C 输入 | 正式 HPC（RAT / MFVB） | RAT epoch（矩阵 / 本地 / HPC） |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian baseline | 0.131753 | 0.131335 | 0.089801 | 0.160330 | 0.103149 / 0.131717 | 600 / 575 / 575 |
| ρ = .25 | 0.126481 | 0.126481 | 0.097765 | 0.097765 | 0.096688 / 0.126082 | 600 / 600 / 600 |
| ρ = .50 | 0.188730 | 0.188730 | 0.170850 | 0.170850 | 0.168605 / 0.188380 | 600 / 600 / 600 |
| ρ = .75 | 0.739072 | 0.739072 | 0.582956 | 0.582956 | 0.583190 / 0.739118 | 600 / 600 / 600 |
| Poisson | 0.992195 | 0.992195 | 0.467157 | 0.467157 | 1.764993 / 0.992195 | 200 / 200 / 600 |
| Synthetic logistic | 12.071167 | 12.071167 | 5.102533 | 5.102533 | 5.110040 / 12.071167 | 800 / 800 / 800 |

三个相关设计、Poisson 和 logistic 的两种方法都复现了矩阵保存的 5,000 份系数和入选状态抽样，逐元素相同。Gaussian baseline 的 MFVB 在 100C 输入上比矩阵低 0.000418，全部入选状态抽样相同，系数抽样最大绝对差为 0.000486。下文 0.1606 和 0.1988 分别是 baseline 和 ρ = .25 的 **十个 seed 的 MFVB 均值**。

**Poisson 的原结果得到复现。** 本次与冻结本地的 RAT checkpoint 分数在每个可选 epoch 都相同，两次都选了 200。正式 HPC 选了 600，RAT 与 MFVB 的排序随之反转。三个相关设计和 logistic 的本地 checkpoint 轨迹也都与冻结记录重合。

**Gaussian baseline 用矩阵原输入重跑后，两种方法都复现。** 上表的 100C 输入与矩阵的原始输入具有相同的 X、真系数和划分，160 个响应 y 中有 23 个存在末位舍入差（训练集 13 个、验证集 6 个、测试集 4 个），最大绝对差为 9.54 × 10⁻⁷。单独把这 23 个 y 恢复成原值，沿用同一训练入口、配置、随机种子和评分参考，两种方法都重新拟合。MFVB 的 Pairwise SKL 回到 **0.1317529417**，RAT 回到 **0.0898006229**，RAT 按原规则选中 epoch 600。两种方法的 5,000 份系数抽样、入选状态和 PIP 都与矩阵指向的原文件逐元素相同。这一对照解释了本机两次 baseline 拟合的差异。[原输入重跑结果](../../../data/ratflow/local_reproduction_10seed_cheap/frozen_input_seed400/comparison.csv)

六个设定的参考均由原始 R 代码的 `ESS.Gibbs` 在本机重新生成，系数按 β = V · max(W − W₀, 0) 解码。每组运行 6,000 次，丢弃前 1,000 次，RAT 和 MFVB 共用余下 5,000 次抽样。Poisson 与 logistic 沿用对应的冻结似然。使用冻结时保存的 seed-400 参考另算一遍，12 个拟合的 Pairwise SKL、Marginal SKL 和 SW2 均与本次重算值一致。两种 Wasserstein 距离在表中分别记为联合 SW2 和逐坐标 W1 的中位数。各方法的 PIP RMSE、选择数、checkpoint 和相对差值见 [seed-400 明细](seed400_reproduction.csv) 与 [训练轨迹对照](checkpoint_comparison.csv)。

## Part 2 — Seeds 400–409

每行包含同一组 10 个 seed。Δ 是同一数据与参考链下 RAT 减 MFVB 的 Pairwise SKL，负值表示 RAT 更接近参考后验。

| 设定 | RAT 均值 | MFVB 均值 | 平均 Δ | Δ 中位数 | RAT 领先 |
|---|---:|---:|---:|---:|---:|
| Gaussian baseline | 1.1302 | 0.1606 | +0.9695 | +0.0501 | 2/10 |
| ρ = .25 | 0.1932 | 0.1988 | −0.0056 | −0.0233 | 6/10 |
| ρ = .50 | 0.3067 | 0.3676 | −0.0608 | −0.0207 | 7/10 |
| ρ = .75 | 0.9488 | 1.7545 | −0.8057 | −0.0858 | 6/10 |
| Poisson | 2.4917 | 0.6351 | +1.8565 | +0.6020 | 2/10 |
| Synthetic logistic | 6.3222 | 9.9120 | −3.5898 | −3.6207 | 10/10 |

**RAT 的平均 Pairwise SKL 在 4/6 个设定更低，逐 seed 在 33/60 对领先。** Logistic 的优势覆盖全部十个 seed。ρ = .25 的平均差只有 0.0056。Gaussian baseline 的 seed 404 出现了 7.05 的 RAT 分数，Poisson 的 seed 403 达到 11.61，不过两组的配对差中位数也为正。沿用冻结的 KDE 规则，奇异变量对跳过，七个拟合使用了不足十对，六个来自 Poisson RAT。seed 403 的 11.61 是四个有效变量对的中位数。[逐 seed 结果](per_seed_results.csv)

正式 HPC 对相同十个 seed 也在这四个设定上给出更低的 RAT 均值，逐 seed 为 32/60。本地与 HPC 的方法排序在 55/60 对上一致。Poisson 在 seed 400 恢复了冻结时的领先，但十个 seed 合起来没有恢复这种优势。[两种环境的配对汇总](paired_comparison.csv) · [逐项本地与 HPC 对照](local_vs_hpc.csv)

全部 60 个本地输入文件与正式 100C 逐字节相同。seed 400 的六条新参考与冻结本地参考在 float64 下逐项相同，与正式 HPC 已存指纹在 float32 下逐项相同，参考 PIP 也完全一致。其余 54 条新参考沿用相同的输入、R 源码和随机数规则，缺少正式链的逐抽样数值指纹。另可直接核对 logistic 的 10 个 MFVB 后验，它们与正式 HPC 的后验数组相同，本地重算与正式 Pairwise SKL 最大绝对差为 6.22 × 10⁻¹⁵。本地使用 PyTorch 2.2.2 和 R 4.5.1，正式 HPC 当时使用 PyTorch 2.11.0+cpu 和 R 4.2.2。[本地运行环境](environment.json)

## Part 3 — Recommendation

**LOCAL FULL-SEED EXPANSION: RECOMMENDED**

三个相关设计与 logistic 都同时满足平均 Δ 为负、中位 Δ 为负、过半 seed 领先。扩大 seed 数最值得检验的是 ρ = .25 的微小优势，以及 ρ = .75 的平均改善能否在更多 seed 上保持。当前数据支持 MFVB 在 baseline 和 Poisson 上平均更接近参考后验。本轮止于 seed 409。
