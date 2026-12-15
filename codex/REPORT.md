# 已有研究结果与证据索引

## AAAI-27 定稿

- 正文表 1、表 2 与补充材料 C.1–C.3 的点估计一致。[区间差异](APPENDIX_CI_DIFFERENCES.csv)按两份正式 TeX 的印刷精度逐项对照，分别有 12 和 23 个区间不同。公开版保留各表的原印刷范围。

- [C.1 与 C.3](../papers/aaai/appendix.pdf) 取 [270 个 flow 拟合](../results/ratflow/unified_formal/vi_per_seed.csv)、[前八组 80 个 MFVB 拟合](../results/ratflow/final_10seed/hpc/per_seed_scores.csv)、[高维 10 个 MFVB 拟合](../data/ratflow/camera_ready_hpc_tables/summaries/per_seed_scores.csv)和 [MFVB 边际 W1](../results/ratflow/unified_formal/mfvb_marginal_w1_per_seed.csv)。高维 Generic affine 的 seed 403 保留九个有效边际和九对有效 SKL。
- C.2 使用[逐 seed MH 计时](../results/ratflow/unified_formal/mh_a2_per_seed.csv)。C.4 的接受率来自固定 50,000 轮计时。独立的 [seed 400 收敛结果](../data/ratflow/camera_ready_hpc_tables/summaries/mcmc.csv)中，logistic 每链 150,000 轮，高维 350,000 轮，其他七组 50,000 轮。[图 C.1](../papers/aaai/Figures/mh_convergence_representative.pdf)用最终收敛轮次。
- [图 1 的选择记录](../results/ratflow/unified_formal/gaussian_poisson_joint_figure_selection.md)中的 Poisson 401、变量 34 和 62 对应 [joint.pdf](../figures/ratflow/joint.pdf) 右图。图的原始活跃列和逐对评分留在 `data/ratflow/unified_formal/`。
- [Boston / GSE](../results/ratflow/camera_ready_realworld/scores.csv) 对应 [负对照 PIP](../results/ratflow/camera_ready_realworld/negative_control_pips.csv)及[来源](../data/ratflow/camera_ready_realworld/sources.csv)。[Conditioner sensitivity](../results/ratflow/postprocess_tables/sensitivity_table.csv) 保留原 100 个 seed 的口径。
- [早期 100C 配置](../results/ratflow/camera_ready_100C/experiment_matrix.csv)用于定位 seed 400 预实验。正式模拟按 [unified_formal](../test/AAAI/unified_formal/protocol.json) 执行。

## RAT-Flow 原始基准

补充表确认了 Gaussian 五环境、400–499 和 60/20/20 split。Baseline 为 $n=160,p=100$、10 active、$\sigma^2=1$；low-SNR 为 $\sigma^2=10$，weak signal 幅度 0.1–0.5；大样本和高维分别为 1000×100 和 100×500。Supplement 的四个配置在五环境均有 $N=100$。原有 `postprocess_tables` 也保存 ablation、partition、sensitivity 和逐 seed metrics。来源为 [原始实验 manifest](../results/ratflow/submission/experiment_manifest.csv)、[补充结果](../results/ratflow/submission/posterior_support_summary.csv) 和 [旧结果目录](../results/ratflow/postprocess_tables/)。

| Gaussian baseline 旧指标，均为 N=100 | Active SKL | Inactive JS | PIP RMSE | AUROC | AUPRC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Latent mean-field | 28.5147 | 0.570405 | 0.81348 | 0.84968 | 0.46030 |
| Generic affine | 0.5624 | 0.000601 | 0.12355 | 0.99102 | 0.97596 |
| RAT-Flow | 0.3706 | 0.001964 | 0.11004 | 0.99632 | 0.98854 |
| Thinner / Semantic-Affine | 0.3713 | 0.002382 | 0.10848 | 0.99541 | 0.98801 |

这些汇总显示 RAT 在 active SKL 和总体选择指标上有优势，generic 在 inactive JS 上较低，thinner 的 PIP RMSE 略低。对应 [原 ablation](../results/ratflow/postprocess_tables/ablation_table.csv) 与 [partition control](../results/ratflow/postprocess_tables/partition_control_table.csv)。

另外一套 baseline timing 给 RAT 中位 318.1 s（100 个 K=16 runs）、generic 441.9 s（99）、Semantic-Affine 632.1 s（99）及 hard-DSS MH 八链顺序累计 2326.1 s（100）。代表性 baseline seed 400 MH 的每链 50,000 iterations、10,000 warmup、40,000 retained，独立初始化。原 `7.3×` 只对应八链累计/单 fit 比值。大样本和高维的 8328.3 s（100）与 28604.8 s（99）则是另一个表的环境均值，引用时须核对列、采样预算和机器。来源为 [timing 汇总](../results/ratflow/runtime_summary.csv)、[逐 seed timing 路径](../results/ratflow/runtime_raw.csv)、[MH 链记录](../results/ratflow/submission/mh_chain_summary.csv) 与 [两环境计时](../results/ratflow/mh_time_two_envs.csv)。

## DSS-LVR BNN

| 已有汇总中的 DSS-LVR | p | 成功数 | Signal MSE | $R^2$ | TPR | FPR | 路径密度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline sine interaction | 200 | 20/20 | 0.993 | 0.560 | 0.935 | 0.043 | 0.005442 |
| Paired product | 200 | 20/20 | 0.238 | 0.895 | 0.400 | 0.000 | 0.002260 |
| Low SNR | 200 | 20/20 | 2.240 | 0.006 | 0.190 | 0.198 | 约 0.000030 |
| High dimensional | 4000 | 20/20 | 2.232 | -0.001 | 0.300 | 0.276 | 约 0.000001 |

这些 $n=5000$ 的表与历史稿主结果相符。Baseline 的六个对照各有 20/20，LBBNN-LRT、LBBNN-FLOW 和 ISLaB-FLOW 等在此配置近全选，SS-GL/GHS 的 predictor-level TPR/FPR 留空。Baseline 的部分 FPR/accuracy 区间越界，interval 方法待核对。另有 $p=50$ moderate 历史行（20/20，$R^2=0.186$、FPR 0.878）及 shallow predictor 的预测/支持行（20/20，$R^2=0.452$），两项均列于 240-fit 包的运行计划，是否进入最终论文主表仍待稿件确认。历史 `main2_table_input.csv` 的 ReLU/trig 条件包含 7–10 行/方法的另一版本。对应 [最终汇总](../results/bnn/final_mlp_summary.csv) 与 [历史表输入](../results/bnn/main2_table_input.csv)。

[浅层 seed 569 联合密度 PDF](../figures/bnn/best_true_pair_joint_density.pdf) 有 DSS-LVR/MCMC 曲线及 $x_1,x_4$ 的 joint SKL 0.167、两个 marginal SKL 0.062/0.090，是选出的 best pair。该例能核对稿件选图，现有汇总中的 shallow predictor 行另有自身统计对象，20 次 posterior-fidelity 聚合及链样本仍待定位。

[BNN 历史归档](../results/bnn/ablation/legacy_ablation_summary.csv) 与[配套图](../figures/bnn/ablation/)保留 gate、attention conditioner、浅层 feature/unit 和 stacked induced/independent edges 证据。例如四链 $p=6$ 的 feature-group normalized-ReQU 对照中，spline/affine 的 joint SKL 为 0.5692/0.8984，signal MSE 为 0.1578/0.0896，体现该历史配置的保真与预测差异。历史筛选与最终 IAF 汇总各对应不同配置。
