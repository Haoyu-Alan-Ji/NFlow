# AAAI 定稿材料清理经过与待确认问题

2026 年 12 月 13 日 · 本地 NFlow 工作树，基于 `dc9ccb4`

**作者已于 2026 年 12 月 13 日确认以下事项均不影响定稿。** 保留原结果，无需补跑。下文保留清理时的核查记录。复现包目录和压缩包已移出仓库，包内路径以 `AAAI_reproducibility_package/` 为根目录。

**高维 seed 403 仍在正式结果中。** 该次拟合有两个 SKL 无法计算。按三个 Flow 共同可计算的项目核对后，高维组的平均 SKL 排名不变。定稿前更需要确认的是论文如何说明参考后验、checkpoint 的选择和 Boston 的标准化。

## 一、清理经过

1. **先按论文结果来源整理独立复现包。** 以结果来源表（`PACKAGE_MANIFEST.md`）为准，将数据、代码、五张表（`results/tables/`）、说明（`README.md`）和入门 notebook（`test/introduction.ipynb`）放在一起。包内 `papers/` 和 `figures/` 按约定留空，本地原稿和图件保留。
2. **补齐模拟输入。** Weak signal、Low SNR 和高维组各缺 seeds 401–409 的正式响应。取回 [27 份原始 y](../data/ratflow/unified_formal/appendix_y.bin)，与相应的 X、真实系数和拆分重新配对。90 份输入的 SHA-256 均与正式评分记录相符。
3. **再清理本地仓库。** 先隔离旧运行，确认正式来源后删除。两批共释放约 24.8 GiB，包括旧调参候选、早期复现实验、已被正式对照替代的 baseline 结果和相应测试脚本。随候选一起删除了试跑用的 ESS 输出。保留本地 `Python/`、`R/`、原始 ESS、加速 MCMC、[三份计时用 R 脚本](../data/ratflow/ess_timed/)和[温度诊断](../results/ratflow/temperature_diagnostic/)。BNN 和 `sv_stuff/` 未动。
4. **清掉失效引用。** 随 `local_tuning_*` 等目录一起删除了 `final_config_10seed.csv`、`search_sources.csv` 和 `local_artifact_index.csv`。最后一份索引原来在 `data/ratflow/final_10seed/`。`test/AAAI/` 下移除了依赖旧目录的准备与汇总入口，保留[评分函数](../test/AAAI/unified_camera_ready/score.py)。扫描仓库中的文本引用，未发现仍依赖已删候选目录的活动配置或脚本。历史封存包保持原样。

| 论文材料 | 实际保留的来源 |
|---|---|
| 三个 Flow | [统一正式运行](../results/ratflow/unified_formal/REPORT.md)，9 个设置 × 10 个 seed × 3 个方法，共 270 次拟合。旧 `final_10seed` 里的 RAT 行已移除。 |
| Traditional MFVB-DSS | [前八组 80 行](../results/ratflow/final_10seed/hpc/per_seed_scores.csv)和高维 10 行（`results/high_dimensional/mfvb_100C.csv`）。后者来自 [100C 正式记录](../data/ratflow/camera_ready_hpc_tables/summaries/)，只取 400–409。90 组数据与参考链哈希均和同 seed 的三个 Flow 一致。 |
| 慢 MH 计时 | [逐 seed 来源](../results/ratflow/unified_formal/mh_a2_per_seed.csv)中，baseline、weak signal、low SNR、高维沿用历史 40 次，三个 AR 设置、Poisson 和 logistic 用正式 50 次。 |
| Boston 与 GSE32448 | [冻结的 seed 400 结果](../results/ratflow/camera_ready_realworld/scores.csv)及四份各 5,000 次的后验抽样。两种方法在 Boston 均误选 0/12 个负对照，在 GSE 均为 0/30。GSE 的 RAT 峰值内存未记录，原表（`results/realworld/sources.csv`）留空。 |

## 二、高维 seed 403 到底出了什么问题

在 `n=100, p=500` 的模拟中，第 131 个变量是真活跃变量，真实系数为 −0.34056216。三个 Flow 都漏选了它。Generic affine 的 5,000 次抽样中，经验入选频率为零。正式评分记录将核密度估计奇异定位在该方法的拟合后验一侧，影响变量 131 和预定变量对 (332, 131)。编号从 1 开始。

| 方法 | 选用 epoch | x131 的 PIP | x131 的边际 SKL | (332, 131) 的 SKL | 该 seed 的 Pairwise / Marginal SKL |
|---|---:|---:|---:|---:|---:|
| RAT-Flow | 300 | 0.0058 | 1.2305 | 0.8866 | 0.7528 / 0.4233 |
| Generic affine | 1090 | 0 | 无法估计 | 无法估计 | 1.2147 / 0.6016 |
| Thinner partition | 1100 | 0.0010 | 1.7317 | 1.8730 | 1.3146 / 0.7332 |

[逐变量](../data/ratflow/unified_formal/feature_scores.csv) · [逐变量对](../data/ratflow/unified_formal/pair_scores.csv) · [逐次拟合与异常标记](../results/ratflow/unified_formal/vi_per_seed.csv) · [奇异性检查](../test/AAAI/unified_formal/score.py)

这两个空值没有填零。Generic affine 在这个 seed 上分别取 9 个有效值的中位数，其余 269 次拟合各有 10 个有效值。该变量的 W₁ 仍可计算，Generic affine 为 0.008619。十个 seed 全部参与汇总。

**这会影响高维结论吗？** 只用已存明细做了一次同口径核算。在 seed 403 上，三个 Flow 都去掉同一个变量和同一对变量，其余九个 seed 不变。下表是先按 seed 取中位数、再对十个 seed 求均值的结果。

| 方法 | Pairwise SKL 原表 | Pairwise SKL 同项核算 | Marginal SKL 原表 | Marginal SKL 同项核算 |
|---|---:|---:|---:|---:|
| RAT-Flow | 1.0461 | 1.0430 | 0.5527 | 0.5516 |
| Generic affine | 1.3778 | 1.3778 | 0.7865 | 0.7865 |
| Thinner partition | 1.4344 | 1.4301 | 0.8085 | 0.8064 |

**建议保留原表，在附录注明这一次的有效项数。** 两项排名都不变。共同项目的核算只用于判断缺失项的影响，未写回论文表。另一个值得注意的结果是，高维组每个 seed 上三个 Flow 入选的变量集合都相同。MFVB 的 TPR、FPR 和入选数也逐 seed 一致，汇总表不足以确认其变量名单。高维组可以讨论后验距离的改善，不能据此声称选对了更多变量。

## 三、定稿前需要判断的三件事

### 1. 论文怎样描述参考后验？

冻结 SKL 使用匹配的 [R ReLU-ESS](../test/AAAI/run.R)，系数映射为 `V × max(W − W₀, 0)`。公开包的 R 慢 MH 入口（`R/run_mh.R`）采用 `V × 1{W > W₀}`。当 W 超过阈值时，前者还会按超出量缩放 V。没有依据把两套参考后验视为完全等价。

原八链慢 MH 只保存了计时，未留存对应的系数抽样。新入口每链运行 50,000 次，去掉前 10,000 次，再每隔 64 次取一份，八链合计 5,000 份用于评分。这是新运行的导出方式。**建议在正文交代原评分使用 ReLU-ESS，在复现说明里区分从冻结记录重建表格与用 MH 独立重算。** 若希望声称更换参考后结论一致，还需要同一批拟合的直接对照。

### 2. 十个 seed 能支持多强的结论？

[选择记录](../test/AAAI/unified_revision/protocol.json)显示，前八组用 seed 400 的参考 Pairwise SKL 选 RAT 的读出时点。高维组用 400–409 选择配置及共同读出时点。[正式协议](../test/AAAI/unified_formal/protocol.json)中高维 RAT 固定 K=32、T=0.1、学习率 0.000005，训练 800 轮，统一取第 300 轮。调参与报告使用的 seed 有重叠，高维组完全重叠。

**建议将结果表述为这十个 seed 上的配对比较。** 三个 Flow 都使用同 seed 的 MFVB 初始化，但变换、checkpoint 规则和训练预算有差异，两个对照各训练 1,100 轮。Table 2 的差距不能全部归因于 coupling 结构。若正文要声称对全新 seed 的泛化优势，目前这组结果不足以单独支撑。

### 3. Boston 是否需要另做严格训练集标准化的对照？

冻结拆分（`data/real/boston/seed_400/preparation.csv`）为训练 303、验证 101、测试 102。预处理（`R/prepare_real.R`）对 506 的 60% 四舍五入得到 304，拟合时向下取整得到 303。第一个验证样本（原数据第 308 行）的预测变量和响应 `medv` 都参与了均值与标准差计算。测试样本未参与。

**建议在补充材料说明这一行验证信息的使用。** 原结果已保留。若要求标准化严格限于训练集，需要另做 303 行的对照。现有记录无法量化这一个样本对结果的影响。

## 四、后续查文件时容易混淆的地方

- **高维的同一 seed 有两套输入。** [本地调参记录](../data/ratflow/unified_revision/inputs/p_gt_n/case_index.csv)与正式输入（`data/simulation/p_gt_n/`）的 X、真实系数和拆分相同，但十个 seed 的 y 均有微小差异，最大绝对差为 9.54 × 10⁻⁷。数据、参考链和 MFVB 初始化参数的文件哈希均不同。不能按 seed 单独替换文件。正式表采用相互匹配的那一套。
- **原运行和清理后的协议哈希不同。** [原 HPC 归档](../data/ratflow/unified_formal/frozen.zip)中的协议哈希以 `1345461e` 开头，当前工作版以 `61f6caeb` 开头。逐项比较后，27 组方法配置完全一致，差异仅在初始化来源说明和源码哈希。核验历史权重时需配套使用原归档，当前评分器会拒绝不匹配的旧记录。
- **A2 的计时有明确边界。** [计时说明](../results/ratflow/unified_formal/APPENDIX_SUPPLEMENT.md)中 MH 时间为八条顺序链的时间折算到八路并行，峰值内存为单个 R 进程实测值。Flow 总时间不含单独拟合 MFVB 初始化的开销。建议在表注保留这两点。
- **本地留存与 Git 有区别。** 部分原始证据受 `.gitignore` 排除。独立包保存了模拟评分明细，未包含 270 份 Flow 原始抽样和权重。旧研究文档仍提到 `codex/PROJECT_MEMORY.md`，该文件早在提交 `3df70ae` 中移除，可在 `02f1b86` 查阅，本次没有改写历史文档。

复现包目录和压缩包中的 402 个文件逐一相同。离线检查通过了 360 次模拟拟合记录、4 次真实数据拟合记录、90 次 MH 计时和五张表。此次核查没有重新训练、运行 MCMC、修改冻结结果或提交到远程仓库。
