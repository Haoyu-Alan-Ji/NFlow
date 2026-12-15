# AAAI 补充材料核对

[完整 LaTeX](../papers/aaai/appendix.tex) · [编译版 PDF](../papers/aaai/appendix.pdf) · [正文区间差异](APPENDIX_CI_DIFFERENCES.csv)

2026-12-15 定稿核对。上方差异表已按当前两份 TeX 更新。正文表 1 有 12 个、表 2 有 23 个区间与补充材料 C.1–C.3 的印刷端点不同，点估计一致。下文记录旧稿处理过程，章节和行号仅适用于当时的版本。

**Appendix A: unchanged — NO DIFFERENCE.** 从 `\section{Additional Method Details}` 到下一节命令前，原稿和交付稿的 13,772 个字节完全相同，含注释与空白。SHA-256 为 `bb334aed99bbfcb60880ca1e1430389849e0e59bacd873b824da15bbbdfedf72`。

附录用 pdfLaTeX 连续编译三次，共 13 页。无错误、警告、未定义引用或引文、重复标签、缺图、空节或表格溢出。保留了原稿的模板指令和独立排版，移除未用宏包，补齐表格颜色定义。A 中唯一引文的书目随文嵌入。没有重跑模型或改动原始结果。

## B　实验协议

正式配置以 `data/ratflow/unified_formal/frozen.zip` 内的部署代码和 [protocol.json](../test/AAAI/unified_formal/protocol.json) 为准。九个设计、三种流、十个种子共 270 次拟合与结果相符。

| 小节 | 内容与主要来源 |
|---|---|
| B.1，表 B.1 | 九个 DGP、标准化、十个信号、Poisson 缩放、logistic 原始系数和固定划分。见 `Python/simfun.py`、`Python/ratflow/data.py`、`test/AAAI/camera_ready_hpc/data.py` 和 `unified_formal/cases.py`。 |
| B.2 | DSS-LVR 标准正态先验、硬指示映射、已知方差及可训练基分布。核对部署包内 `model.py` 和 `framework.py`。 |
| B.3 | MFVB-DSS、三种分块和参考后验。RAT 先更新幅度，再更新激活，最后更新阈值。Thinner 按连续前后半分组。 |
| B.4，表 B.2 | 逐设计列出初始化、深度、温度、学习率、衰减和恢复轮次。RAT 训练 800 轮，高维取第 300 轮。两种对照各 1,100 轮。每份后验 5,000 次抽样。见 `unified_formal/{freeze.py,vi.py,protocol.json}`、`unified_formal/flow_fit.py`、`final_10seed/fit_*.py` 和部署包内 `mfvb.py`。 |
| B.5 | [R 评分入口](../test/AAAI/run.R)与 [MH 计时入口](../test/AAAI/unified_formal/mh.py)的目标、更新、预热及停止方式。另核对 `R/mh_time_projection.R` 和 `test/AAAI/historical_mh/run_mh_hard_dss.R`。 |
| B.6 | CPU、线程、内存、软件版本和计时边界。来源为 `unified_formal/{job.sh,submit.py,resources.py}`、`test/AAAI/mh_array.sh`、`data/ratflow/config_audit_work/` 的环境与拟合记录。环境版本来自归档，未逐节点推断。 |

## C　结果与表格来源

下表中未加路径的正式文件均在 [unified_formal](../results/ratflow/unified_formal/)。C.1–C.3 共用 `vi_per_seed.csv` 和 [MFVB 逐种子结果](../results/ratflow/final_10seed/hpc/per_seed_scores.csv)。后者提供前八组的 80 份拟合。高维的十份 MFVB 来自正式初始化所用的同种子归档，使用 `data/ratflow/camera_ready_hpc_tables/summaries/` 下的 `per_seed_scores.csv`、`per_seed_timing.csv` 和 `per_phase_resources.csv`。

| 表 | 内容与核对 |
|---|---|
| C.1 | 36 行后验恢复。评分见 `test/AAAI/camera_ready_hpc/score.py`、`test/AAAI/unified_formal/posterior_metrics.py` 和 `Python/metric.py`。MFVB 的 W1 取自 `mfvb_marginal_w1_per_seed.csv`。高维 Generic affine 的 seed 403 有一个边际和一个变量对的核密度奇异，各用九项有效值，保留该种子。 |
| C.2 | 45 行时间与内存。MH 取 `mh_a2_per_seed.csv` 和 `mh_a2_supplement.csv`。四组历史计时和五组新计时分别注明。时间按八路理想并行折算，RSS 用实测单个 R 进程峰值，移除贴稿的八倍内存推算。MH 无独立抽样时间。 |
| C.3 | 36 行模拟选择结果。只列 TPR、FPR、AUROC、选择数和真值。logistic 沿用正式的 0.20 后验错误发现率规则，其余采用 PIP 严格大于 0.5。 |
| C.4 | 保留独立的 400–499 历史实验。133 组估计和区间与 `results/ratflow/submission/{posterior_support_summary,experiment_manifest}.csv` 及 `results/ratflow/runtime_summary.csv` 相符。标明历史抽样、缺失计时和运行数。 |
| C.5 | 三组 AR(1)、Poisson 和 logistic 的 400 条链来自 `mh_per_chain.csv`、`mh_per_seed.csv`。另外 320 条链来自 `data/n160p100/n160p100_mh8_output/{simple,weak_signal,low_snr}/` 和 `data/n100p500/n100p500_mh8_output/simple/` 各种子的 `mh_chain_summary.csv` 及 `mh_runtime_summary.csv`。列出逐种子平均接受率和每组单链范围。 |

**MISSING FROM CURRENT REPOSITORY**　慢 MH 共 720 条链都有 50,000 轮记录，含 10,000 轮预热。未归档逐次抽样、秩正态化分裂 R-hat、bulk/tail ESS、模型大小诊断或轨迹图。固定轮数运行没有收敛检查间隔或提前停止规则。接受率不能证明收敛。旧版快速 MH 的诊断不适用于这些链。

## 与贴稿和正文的差异

- **参考后验。** 评分用单链 R ReLU ESS 的 5,000 次抽样。慢 MH 用硬指示映射，仅作计时。两者的非零系数分布不同。正文第 723 行的 “same DSS prior” 也比实际 MFVB 与 flow 设置更强。第 725 行对内存优势的描述与 C.2 的进程峰值不符。第 686 行的 KL 积分未写完。
- **比较范围。** 三种流的初始化和训练预算有差异。RAT 前八组的读出轮次使用 seed 400 选择，高维使用 400–409 选择，和报告样本重叠。结果不能单独归因于分块，也不能当作独立留出验证。
- **置信区间。** 按[正式口径](../results/ratflow/unified_formal/APPENDIX_SUPPLEMENT.md)对种子 400–409 统一进行 5,000 次配对 bootstrap，随机种子 2027。复现已存 MFVB W1 和 MH 区间。贴稿中可对照的 420 个 VI 点估计全部一致，C.1、C.2、C.3 分别有 49、33、31 个区间变化。三表均补入高维 MFVB。AR(1) 0.75 的 MH 拟合时间下限按原值 374.7495 直接舍入为 374.7 秒。
- **正文。** 仅将第 532 行 B.7 更新为 B.6，第 734 行跨文件引用改为 Table C.3。正文表 1 有 10 个区间、表 2 有 22 个区间与附录不同，点估计一致，未改正文数字。单独试编正文时缺少 `aaai/references_rat.bib`。Method 的第 173、208、322、454、497 行仍有公式越界，未改动。
- **A 的原文提醒。** 贴稿第 181 行 Laplace 表达式的微分位置和极值符号需核对。第 223、279 行涉及平滑极限，sigmoid 在阈值处恒为 1/2，严格指示函数在该点为 0。以上仅作提示。
