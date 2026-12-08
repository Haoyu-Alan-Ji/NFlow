# 已有研究结果与证据索引

基线为 2026-12-03 的本地核验。这里的数值直接转录自现有表或图；每种结果沿用其运行协议和统计对象。代码、训练和 Git 位置见 [STATE](STATE.md)。

## RAT-Flow Camera Ready · seed 400

最终确认的 11 个设置共 28 个拟合，每个拟合抽取 5,000 个后验样本。这个 seed 上，RAT-Flow 的成对 SKL 在 11 个设置中均低于传统 MFVB-DSS，边际 SKL 在其中 10 个设置中较低。弱信号是唯一例外，RAT 与 MFVB 的边际 SKL 分别为 0.245 和 0.187。[配置与实测结果总表](../results/ratflow/camera_ready_100C/experiment_matrix.md) · [完整数值与参数 CSV](../results/ratflow/camera_ready_100C/experiment_matrix.csv)

本机的预实验、参考链和计时记录位于 `data/ratflow/camera_ready_preflight_seed400/`。调参和初始化对照的阶段性汇总位于 `data/ratflow/camera_ready_tuning_seed400/`。最终配置与对应的 seed 400 数值以总表为准。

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

RAT 的 [seed 429 联合密度图](../figures/ratflow/last_recovery/n160p100/fig1_true_active_joint_density.png) 展示选出的已知 active 对，候选选择、变量及 PIP 对照在 [selected figure specs](../results/ratflow/posterior_figure_candidates/n160p100_last/selected_figure_specs.csv)。另有 marginal、PIP、selection 与 local recovery check 成品。

## AAAI rebuttal 原稿的历史结果

下列比较表均为 seed 400。列中的 marginal/pairwise SKL 是相对于 R ESS 的跨目标描述；代码按 truth-active 变量或 pair 做 KDE，再取成功估计值的中位数，Zero JS 对应 truth-inactive PIP 的 Bernoulli JS。联合 SW2 对 active vector 做投影。Real-data 表改按已知特征来源报告（original-feature SKL 和注入噪声的 known-zero JS）。这些指标的 estimand 和参考协议见 [THEORY](THEORY.md)。

| 已有输出 | 已确认结果与限制 |
| --- | --- |
| [Gaussian baseline](../results/ratflow/mfvb_gaussian_baseline_seed400.csv) | RAT K8 与 conventional MFVB 的 active SKL 0.06785 / 0.07933、pairwise SKL 0.11832 / 0.14050、zero JS 0.02166 / 0.00979。RAT 30.26 s。 |
| [AR(1) correlation](../results/ratflow/correlation_seed400.csv) | $\rho=0.25,0.5,0.75$ 时 RAT/MFVB pairwise SKL 为 0.1042/0.1460、0.1773/0.1894、0.5590/0.6207。三组 RAT active SKL 更小，zero JS 各组较高。 |
| [Difficult regimes](../results/ratflow/difficult_4methods_custom_schedule_weak_signal_low_snr_p_gt_n_seed400.csv) | 弱信号 K16 的 pairwise SKL 以 thinner 0.5378 低于 RAT 0.5800，MFVB 0.5770；low-SNR K32 的 RAT/odd-even/thinner 是 0.2533/0.4089/0.2734；高维 K64 的 active SKL RAT/MFVB/odd-even/thinner 为 1.0556/2.4549/5.4736/10.2092。高维 RAT 6060.5 s，MFVB 的 AUROC/AUPRC 1.0/1.0，RAT 约 0.713/0.432。 |
| [Depth pilot](../results/ratflow/depth_seed400_pilot.csv) | K=4/8/16/32、700 epochs 每组。K=8 active SKL 0.1658、pairwise 0.3006、22.37 s，在该表四组的 SKL 最低。另一次 baseline pilot 的 K=8 为 30.26 s，ESS reference timing 也有区别。泛化的 K≥8 饱和结论及等条件的 depth-only speedup 仍缺证据。 |
| [Poisson](../results/ratflow/poisson_seed400.csv) | 已有 baseline 对照，RAT/MFVB pairwise 0.5566/0.9546，active SKL 0.2337/0.2014。weak/low-SNR/n>p/p>n 另存参考 draws，未见其 VI 比较行。 |
| [Boston](../results/ratflow/boston_seed400.csv) | Gaussian，13 original features + 12 noise。RAT/MFVB original-feature SKL 0.3999/0.2140、pairwise 0.6940/0.7855。 |
| [GSE32448](../results/ratflow/gse32448_tumor_seed400.csv) | Tumor/benign logistic，40 genes + 30 noise。RAT/MFVB original-feature SKL 0.5426/6.7651、pairwise 1.1276/8.0622。两张真实数据表的 test prediction/classification 及 noise FPR 列为空，真实 effect support 未知。 |
| [MH projection](../results/ratflow/mh_time_projected_seed400.csv) | 六个 setting 实测 1,000 sweeps，再乘 50 投影到 50,000 sweeps。原始 R ESS wall time 来自 [参考目录](../data/ratflow/_mcmc_original_R/) 或对应比较表。 |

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
