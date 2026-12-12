# Gaussian baseline 的两个架构对照

seeds 400–409。两种架构均固定温度 0.8，从选中 checkpoint 抽取 5,000 个连续门控系数样本。初始变分基分布采用历史原生参数，均值 0、log SD −2.5，未使用 MFVB 初始化。

| Architecture | Pairwise SKL | Marginal SKL | Marginal W1 | PIP RMSE | Fit (s) | 5,000 draws (s) | Total (s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generic affine | 0.3583 [0.3211, 0.3938] | 0.1735 [0.1547, 0.1924] | 0.0549 [0.0501, 0.0596] | 0.1649 [0.1485, 0.1823] | 1790.6 [1637.1, 1826.0] | 2.48 [2.15, 2.75] | 1792.8 [1639.8, 1828.9] | 454.9 [454.6, 455.1] |
| Signal-partition / Semantic-Affine | 0.2799 [0.2099, 0.3595] | 0.1377 [0.1031, 0.1750] | 0.0559 [0.0470, 0.0642] | 0.1434 [0.1293, 0.1595] | 2574.6 [2496.9, 2623.2] | 2.90 [2.33, 3.66] | 2577.0 [2500.0, 2626.5] | 530.3 [529.1, 530.6] |

Semantic-Affine 在 8/10 个 seed 上的 Pairwise SKL 更低，两个架构的平均边际 W1 接近。作为同一批本地数据和参考链上的对照，已冻结 RAT-Flow 和 Traditional MFVB-DSS 的平均 Pairwise SKL 分别为 0.0371 和 0.1607。

每个 seed 先取十个预定活跃变量对的 SKL 中位数。Marginal SKL 和 W1 取十个活跃系数的边际中位数。有效 KDE 数合计Generic affine 为 100/100 对、100/100 个边际；Signal-partition / Semantic-Affine 为 100/100 对、100/100 个边际。恢复和选择指标取跨 seed 均值，耗时和内存取跨 seed 中位数。方括号为配对 seed bootstrap 的 95% 区间（5,000 次）。耗时为本地 CPU 并发运行时的单次 wall time，每个拟合使用一个计算线程；总时间为同一 seed 的拟合加抽样。

抽样单独计时，包含从选中模型生成 5,000 个连续系数样本并计算 PIP。Peak RSS 为原拟合及首次导出进程的实测峰值，涵盖导出时的临时数组。每次复抽的单独内存峰值记录在该次拟合的 `fit.json` 中。

[两种方法的完整汇总（含 Brier、TPR、FPR、AUROC、AUPRC、support size 和 test MSE）](summary.csv) · [20 次逐 seed 结果、checkpoint、数据与抽样文件位置](per_seed_scores.csv)

## 拟合与评分

两个架构分别恢复自 [affine/simple](../../../data/n160p100/n160p100_last_output/affine/simple/seed_400/model_config.json) 和 [semantic_affine_control/simple](../../../data/n160p100/n160p100_last_output/semantic_affine_control/simple/seed_400/model_config.json)。Git `157c693` 的模型将历史字段 `K_q=64, K_g=4` 实现为同一后验流的 68 个 cycles，生成端为恒等映射。Generic affine 每个 cycle 有 3 个奇偶掩码变换，共 204 个；Semantic-Affine 每个 cycle 依次更新 slab 的两半、gate 潜变量的两半和共享阈值，共 340 个。两者的 conditioner 均为两层、每层 64 单元的 ReLU MLP。

训练固定 T=0.8，使用 Adam，初始 LR=0.00005，阶段衰减 0.7、下限为初始值的 0.2。预热 200 epochs，随后五个阶段各 500–1,000 epochs，每次 ELBO 用 128 个样本。每阶段首个 epoch、每 25 个 epochs 和阶段上限计算 checkpoint 诊断。自 epoch 25 起选择 LASSO recovery score 最低者，平分时依次取较小的 loss 和较早的 epoch。逐 seed 表中的原始文件路径对应本地实验归档。[历史训练配置](../../../data/n160p100/n160p100_last_output/affine/simple/seed_400/training_config.json) · [拟合脚本](../../../data/ratflow/baseline_architecture_controls_10seed/fit_controls.py) · [评分脚本](../../../data/ratflow/baseline_architecture_controls_10seed/score_controls.py)

评分使用与已冻结本地 RAT/MFVB 完全相同的 Gaussian 数据、96/32/32 划分和逐 seed 的 R ReLU ESS 链（预热 1,000，保留 5,000）。系数后验为 `β = s × sigmoid((u − t)/0.8)`，全部后验距离和测试集 MSE 都由这些系数计算。变量选择用 `PIP = P(u > t)` 的抽样估计，选取 PIP 严格大于 0.5 的变量。[同一输入上的 RAT/MFVB 逐 seed 结果](../final_10seed/local/per_seed_scores.csv)

## 与原论文的边际恢复对照

从同一批拟合取前 4,000 个连续门控后验样本，按当年的评分函数对照各自原始 8,000-draw ESS 链。十个 seed 的平均 active marginal SKL，Generic affine 为 0.4079（原记录 0.4089），Signal-partition / Semantic-Affine 为 0.3668（原记录 0.3654）。原论文 100-seed 均值分别为 0.5624 和 0.3713。旧 ESS 的 96 个训练样本与 VI 共有 57 个，本次正式评分的 ESS 与 VI 使用相同的 96 个样本。[逐 seed 历史对照](../../../data/ratflow/baseline_architecture_controls_10seed/historical_sanity.csv)

沿用同一 checkpoint 规则，Generic affine 有 10/10 个 seed 选中与历史相同的 epoch，Signal-partition / Semantic-Affine 有 6/10 个 seed 选中与历史相同的 epoch。
