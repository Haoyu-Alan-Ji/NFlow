# 当前工作树

2026-12-15 · AAAI-27 定稿整理。历史迁移见[核验报告](../RECONCILIATION_REPORT.md)，逐表来源见[结果索引](REPORT.md)。

## RAT-Flow

- [正文](../papers/aaai/main.pdf)、[独立补充材料](../papers/aaai/appendix.pdf)、[评审记录](../papers/aaai/aaai27_reviews.html)与原始 LaTeX 文件同放在 `papers/aaai/`。正文 PDF 是作者的第 11 版，嵌图仍写 row-aware。[编译用图](../papers/aaai/Figures/intro_joint.pdf)已更正为 role-based。第 10 版补充材料保留 A.1、A.2 和 C.4 的原结构。
- 模拟只读[正式协议](../test/AAAI/unified_formal/protocol.json)。从根目录用 `python -m test.AAAI.unified_formal.freeze --check` 检查。输入、拟合、评分与汇总依次为同目录的 `cases.py`、`vi.py`、`score.py`、`summarize.py`。拟合及评分实现为 `flow_fit.py` 与 `posterior_metrics.py`。历史配置已合并，勿以 seed 400 预实验覆盖正式设置。
- 九个设置各用 400–409。RAT 固定读出轮次，两种对照用训练诊断；三种 flow 都从同一数据的 MFVB-DSS 初始化。训练固定温度，后验用严格的 V > τ。逐例数据、初始化和配对评分参考来自原 HPC archive。原始部署哈希见 [frozen.zip](../data/ratflow/unified_formal/frozen.zip)。本机有评分明细及部分输入，不含整批链和权重。`local_inputs/p_gt_n` 保留本地数据核对依据，响应与正式归档有舍入差，不能直接替换。
- [MH 计时](../results/ratflow/unified_formal/mh_a2_per_seed.csv)、[收敛诊断](../data/ratflow/camera_ready_hpc_tables/summaries/mcmc.csv)和 posterior scoring 的配对参考分开。内部参考实现不进入公开仓库。Boston 和 GSE 只评价注入负对照。
- seed 400 的选定历史配置和计时输入保存在 `data/ratflow/camera_ready_preflight_seed400/selected/` 与 `data/ratflow/seed400_sampling_times/`。真实数据初始化及预实验辅助脚本并入 [camera_ready_hpc](../test/AAAI/camera_ready_hpc/)。原始 100C 快照保留当时路径和校验值。

## DSS-LVR BNN

[最终实验配置](../Python/bnn/final_mlp_config.py)按五份本地更新包与[历史汇总](../results/bnn/final_mlp_summary.csv)核对。v5 含固定三角函数 DGP 和 20 个 seeds，200-fit 代表中间规划，240-fit 版本包含两种 DGP、六个 regime、每个 20 个 seeds（561–580）、n=5000 和 80% 训练集。其中包含 p=50 与浅层 predictor。240 是原包包括对照的计划总数，当前 DSS-LVR 本身对应 120 项。历史混合方法表保留原有口径，当前运行入口仅拟合 DSS-LVR。

- 六个 regime 的模拟、拟合与汇总分别见 [simulator](../Python/bnn/final_mlp_simulator.py)、[单次入口](../Python/bnn/run_final_mlp_task.py)及[汇总](../Python/bnn/aggregate_final_mlp.py)。从根目录查看 `python -m Python.bnn.run_final_mlp_task --help`。新运行的逐次记录位于 `data/bnn/`。[模型](../Python/model2.py)、[训练](../Python/bnn_train.py)、[匹配 ESS](../Python/bnn_mcmc.py) 使用仓库中的核心实现。五包均未包含这三个核心文件，无法确认 HPC 当时使用的确切修订。
- 浅层使用 [v2 单次入口](../Python/bnn/run_shallow_mcmc_validation.py)和[v2 汇总与选图](../Python/bnn/aggregate_shallow_mcmc_validation.py)。v2 保存所有真活跃坐标，从每个 seed 中选择两个边际 SKL 最低且可估计的坐标，并检查 joint draws 数量。默认参考为四链 ESS，每链 6,000、burn-in 1,000。历史稿的八链 MH 描述及 20 次 posterior-fidelity 聚合仍缺逐链原件。[seed 569 成图](../figures/bnn/best_true_pair_joint_density.pdf)可直接核对。
- 本次一个短浅层 synthetic fit 验证训练、后验抽样及指标可用。正式浅层或 MLP 实验未重跑。早期 ablation 的[汇总](../results/bnn/ablation/)与[图](../figures/bnn/ablation/)分别保留。

## 开发与稿件资料

[学习 notebook](../test/learn.ipynb)、[独立探索](../test/tuning/)与 [BNN 稿件和笔记](../papers/bnn/)保留。BNN 笔记整套迁移，内容未改。
