# 当前工作树

2026-12-05，本地 `main` 与 `origin/main` 的跟踪引用均为 `c9c83b1`（before cleaning）。下列路径指此提交之上的未提交工作树。迁移时的证据与 Git 时间线见[迁移核验报告](../RECONCILIATION_REPORT.md)，逐表数值见[结果索引](REPORT.md)。

## RAT-Flow

[模型](../Python/model.py)和[训练入口](../Python/framework.py)使用 `K_flow` 指定连续 transport 的 cycle 数，所有变量共享一个潜阈值。Gaussian、Poisson、真实数据和对照由 [RAT runner](../Python/ratflow/runner.py) 调度。仓库根目录运行 `python -m Python.ratflow --help` 可查参数。保留的[历史批处理](../test/AAAI/)依赖当时的 Python 接口及路径，复查旧运行可对照 `c9c83b1`。当前 R bridge 仍调用其中的[原始 ESS](../test/AAAI/run.R)。

- 当前 `paper_full` 温度固定 0.8，warmup 200，五阶段各 500–1000 epochs，每步 128 个 ELBO 样本，最终 4,000 draws。`pilot` 默认固定 0.01，warmup 100，六阶段各 50–100 epochs，64 个 ELBO 样本，最终 600 draws。历史 depth 表使用自身的预算和降温设置。
- `data/n160p100/` 下的旧 seed-400 manifest 记载深度 64+4。K=16 single-flow 逐 seed 计时与 K=8 rebuttal 表各有独立配置。原稿的 posterior 指标、318.1 秒的中位计时和一次 30.26 秒的 pilot 应分别引用。
- [八张 seed-400 表及其他汇总](../results/ratflow/)和[恢复图](../figures/ratflow/)均为已有产物。[十四组 R ESS 参考](../data/ratflow/_mcmc_original_R/)各有 5,000 个保留样本，6,000 iterations、1,000 burn-in、thin 1、beta_eps 0.05、split seed 12345。当前 CLI 默认 10,000/2,000 和 beta_eps 0.5，复查旧表时需显式匹配协议。Boston/GSE 表的预测列仍为空。[真实数据](../data/real/)和历史 simulation 按数据集保留。新参考与逐次配置写入 `data/ratflow/runs/`，汇总写入 `results/ratflow/runs/`。
- 整理前后的短程数值对照使用相同 Gaussian 数据、seed 400、split 12345、深度 16、温度 0.8 和 225 个训练 epochs。4,000 组系数 draws 的 SHA-256 相同，选中 46 项，test MSE 5.03979。这项检查比较实现等价性。

## DSS-LVR BNN

[最终实验配置](../Python/bnn/final_mlp_config.py)按五份本地更新包与[历史汇总](../results/bnn/final_mlp_summary.csv)核对。v5 含固定三角函数 DGP 和 20 个 seeds，200-fit 代表中间规划，240-fit 版本包含两种 DGP、六个 regime、每个 20 个 seeds（561–580）、n=5000 和 80% 训练集。其中包含 p=50 与浅层 predictor。240 是原包包括对照的计划总数，当前 DSS-LVR 本身对应 120 项。历史混合方法表保留原有口径，当前运行入口仅拟合 DSS-LVR。

- 六个 regime 的模拟、拟合与汇总分别见 [simulator](../Python/bnn/final_mlp_simulator.py)、[单次入口](../Python/bnn/run_final_mlp_task.py)及[汇总](../Python/bnn/aggregate_final_mlp.py)。从根目录查看 `python -m Python.bnn.run_final_mlp_task --help`。新运行的逐次记录位于 `data/bnn/`。[模型](../Python/model2.py)、[训练](../Python/bnn_train.py)、[匹配 ESS](../Python/bnn_mcmc.py) 使用仓库中的核心实现。五包均未包含这三个核心文件，无法确认 HPC 当时使用的确切修订。
- 浅层使用 [v2 单次入口](../Python/bnn/run_shallow_mcmc_validation.py)和[v2 汇总与选图](../Python/bnn/aggregate_shallow_mcmc_validation.py)。v2 保存所有真活跃坐标，从每个 seed 中选择两个边际 SKL 最低且可估计的坐标，并检查 joint draws 数量。默认参考为四链 ESS，每链 6,000、burn-in 1,000。历史稿的八链 MH 描述及 20 次 posterior-fidelity 聚合仍缺逐链原件。[seed 569 成图](../figures/bnn/best_true_pair_joint_density.pdf)可直接核对。
- 本次一个短浅层 synthetic fit 验证训练、后验抽样及指标可用。正式浅层或 MLP 实验未重跑。早期 ablation 的[汇总](../results/bnn/ablation/)与[图](../figures/bnn/ablation/)分别保留。

## 开发与稿件资料

[学习 notebook](../test/learn.ipynb)依次保留 Gaussian/planar flow、soft gate、奇偶 coupling 和角色分块的学习过程。[tuning](../test/tuning/)与[AAAI](../test/AAAI/)保留历史实验。[评审汇编](../papers/aaai27_reviews.html)和[早期稿件](../papers/notes/)可用于追溯。最终 AAAI/ICLR 稿件、浅层 20 次诊断和部分 HPC 原始日志仍待定位。
