# Camera-ready 正式运行配置核对

**11/11 个设定执行了冻结的科学配置。5/11 个设定在 seed 400 的所有方法上都选回了冻结矩阵列出的 checkpoint。** 另有 6 个设定、8 个拟合选中不同的 epoch。逐项比较涵盖数据、模型、初始化、训练、选点规则、硬解码、参考和汇总。

本地 PyTorch 为 2.2.2，HPC 为 2.11.0+cpu；Python 分别为 3.11.14 和 3.11.15。矩阵未锁定软件版本。软件环境及训练轨迹均有差异，现有记录无法把轨迹分叉单独归因于 PyTorch。

| Setting | 冻结科学配置 | seed 400 选点 / 选择结果差异 | 正式结果的用途 |
| --- | --- | --- | --- |
| Gaussian baseline | MATCH | RAT-Flow 600→575 | 可报告正式多 seed 汇总。 |
| Correlated ρ=.25 | MATCH | 矩阵列出的选点一致 | 可报告正式多 seed 汇总。 |
| Correlated ρ=.50 | MATCH | 矩阵列出的选点一致 | 可报告正式多 seed 汇总。 |
| Correlated ρ=.75 | MATCH | 矩阵列出的选点一致 | 可报告正式多 seed 汇总。 |
| Weak signal | MATCH | RAT-Flow 1175→1200；Generic affine 1175→775 | 可报告正式多 seed 汇总。 |
| Low SNR | MATCH | 矩阵列出的选点一致 | 可报告正式多 seed 汇总。 |
| High-dimensional (p>n) | MATCH | Generic affine 5300→8826；Thinner / signal-partition 10100→9025；RAT 仍选 8475 步，MFVB 同 seed 的 slab SD 最大数值差 8.32×10⁻⁶ | 可报告正式多 seed 汇总。 |
| Synthetic binary / logistic | MATCH | 矩阵列出的选点一致 | 可报告正式多 seed 汇总。 |
| Synthetic Poisson | MATCH | RAT-Flow 200→600 | 可报告正式汇总；成对 SKL 使用 94 个有效配对 seed。旧单 seed 优势未复现。 |
| Boston Housing | MATCH | RAT-Flow 125→475 | 可报告正式 seed 400 观测。 |
| GSE32448 | MATCH | RAT-Flow 400→500；原始基因 5/40→40/40，负对照 0/30→30/30 | 可报告正式的 40/40、30/30；冻结的 5/40、0/30 仅可作为本地结果。 |

## Seed 400 与正式汇总

成对 SKL 按 RAT / Traditional MFVB-DSS 的顺序列出。最后一列给出 RAT 成对 SKL 较低的 seed 数。两个真实数据集各使用 seed 400。

| Setting | 冻结 seed 400 | HPC seed 400 | HPC 配对均值 | RAT 较低 / 有效 seed |
| --- | --- | --- | --- | --- |
| Gaussian baseline | 0.090 / 0.132 | 0.103 / 0.132 | 0.486 / 0.169 | 30 / 100 |
| Correlated ρ=.25 | 0.098 / 0.126 | 0.097 / 0.126 | 0.332 / 0.185 | 32 / 100 |
| Correlated ρ=.50 | 0.171 / 0.189 | 0.169 / 0.188 | 0.348 / 0.291 | 26 / 100 |
| Correlated ρ=.75 | 0.583 / 0.739 | 0.583 / 0.739 | 1.397 / 1.309 | 49 / 100 |
| Weak signal | 0.343 / 0.519 | 0.332 / 0.519 | 1.567 / 0.381 | 5 / 100 |
| Low SNR | 0.186 / 0.345 | 0.187 / 0.345 | 0.381 / 0.334 | 40 / 100 |
| High-dimensional (p>n) | 2.279 / 4.455 | 2.282 / 4.455 | 2.876 / 3.677 | 64 / 100 |
| Synthetic binary / logistic | 5.103 / 12.071 | 5.110 / 12.071 | 6.926 / 9.514 | 84 / 100 |
| Synthetic Poisson | 0.467 / 0.992 | 1.765 / 0.992 | 2.710 / 0.818 | 15 / 94 |
| Boston Housing | 0.857 / 0.919 | 0.729 / 0.919 | — | 1 / 1 |
| GSE32448 | 1.551 / 7.331 | 1.121 / 7.331 | — | 1 / 1 |

Baseline、三档相关性和 weak signal 在正式 seed 400 均保留了 RAT 成对 SKL 较低的方向。100-seed 均值的方向不同。Poisson 在同一个 seed 上已经反转：RAT 从 0.467 变为 1.765，MFVB 均为 0.992。本地在 epoch 200 和 600 的 LASSO 分数分别为 0.912361、1.170986，正式轨迹为 0.912129、0.760328。两次都按冻结规则取较低分。

正式汇总包含 900 个模拟设定–seed 组合及 2 组真实数据，共 2,404 个拟合。每行按 accepted attempt、方法、data/reference/posterior SHA 对回；按共同有效 seed 重算 summaries/main.csv 的全部点估计和计数。Poisson 有 6 个 RAT 成对 KDE 分数缺失（433、442、450、458、481、488），两个方法均用余下 94 个 seed。

## GSE32448

同 seed、同训练集的 MFVB PIP 只初始化 gate 和共享阈值，RAT 的 slab 使用原初始化。正式 donor SHA 与接收拟合绑定，其 PIP 对本地 donor 的最大绝对差为 2.78×10⁻¹⁷。两边均以 5,000 个硬解码样本计算 PIP，按严格大于 0.5 判定选择。

两条轨迹在第 1 步的 loss 均为 189.98141479。第 50 步的诊断支持数均为 65；第 200 步分别为本地 18、HPC 70，第 400 步为 5、70。正式第 400 步的 LASSO 分数为 −0.088758，最终选中的第 500 步为 −0.231200。取正式轨迹的第 400 步，诊断支持数仍为 70。这里的中途计数来自 checkpoint 诊断；最终计数另由保存的 5,000 个硬解码样本逐列核对。

本地冻结的五个 probes 为 204393_s_at、33767_at、AFFX-M27830_M_at、236121_at、210297_s_at。正式 RAT 选中全部 40 个原始 probes 和 30 个已知负对照，负对照 PIP 为 0.9048–0.9710。正式 MFVB 选中 1 个原始 probe、0 个负对照。

<details><summary>正式 RAT 选中的 40 个原始 probes</summary>

AFFX-hum_alu_at、229563_s_at、212284_x_at、212869_x_at、204393_s_at、1565483_at、213588_x_at、201429_s_at、201492_s_at、AFFX-HUMRGE/M10098_M_at、200095_x_at、33767_at、202018_s_at、202376_at、1559204_x_at、1565484_x_at、200717_x_at、1559502_s_at、201049_s_at、AFFX-M27830_M_at、200633_at、213941_x_at、207783_x_at、236121_at、206001_at、213080_x_at、214327_x_at、214143_x_at、211943_x_at、208695_s_at、200092_s_at、201427_s_at、210297_s_at、AFFX-r2-P1-cre-3_at、1553588_at、213084_x_at、200080_s_at、215111_s_at、1553538_s_at、208856_x_at

</details>

高维 RAT 按计划迁移同 seed 的 MFVB 支持与 slab，选中的 epoch 仍为 8475。与本地 donor 相比，PIP、活跃均值、活跃 SD 的最大绝对差分别为 1.07×10⁻⁷、7.55×10⁻⁸、8.32×10⁻⁶。

GSE 的输入、标签、患者划分以及 Poisson 的 seed 400 输入逐值相同。全部 11 个设定的 seed 400 划分索引一致；4 个 Gaussian 设定的响应存在最多 9.54×10⁻⁷ 的 float32 级差异。11 条 seed 400 参考链的全部系数在 float32 精度下完全一致，所有参考 PIP 逐坐标相同。

## 论文使用范围

五张表可用于报告这批正式配置的实测结果。GSE 的 5/40、0/30 和 Poisson 的旧单 seed 优势仅属于本地记录。若稿件要表述为 HPC 已复现这些结果，应先解决相应的同 seed 差异。

[逐参数 CSV](configuration_comparison.csv) · [逐参数说明](configuration_comparison.md) · [逐拟合 checkpoint](selected_checkpoints.csv) · [后验参考](reference_audit.md) · [MH 与 VI 计时](runtime_audit.md)
