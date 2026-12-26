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

[初始化与多项式迁移回顾](../results/bnn/初始化与多项式迁移回顾.md)串起配对与门控起点、条件后验引导、平均函数预拟合、方案 6.2 和持续输入。相同十个种子、相同宽度、1,000 步时，持续输入相对方案 6.2 的总体 R² 均值差依次为正弦交互 +1.4357、混合 +0.2427、普通乘积 +0.9935、平方 +0.8628。原始输入网络曾在起点未能传入高阶形状，也曾在后续训练中失去已有预测。各轮比较口径及清理后的原始档案范围见回顾。

### 2026 年 12 月自适应多项式、初始化与 CP

[中文研究说明和复跑](../results/bnn/poly_transfer/研究说明.md) · [主图](../figures/bnn/poly_transfer/primary.png) · [各环境汇总](../results/bnn/poly_transfer/summary.csv) · [配对区间](../results/bnn/poly_transfer/contrasts.csv) · [选阶](../results/bnn/poly_transfer/choice_counts.csv) · [Oracle](../results/bnn/poly_transfer/oracle_summary.csv) · [成本](../results/bnn/poly_transfer/cost_summary.csv)

新种子 31001–31010 等权汇总。100 行的 P1/P2/P3 平均总体 R² 为 0.351/0.625/0.568，2,000 行为 0.811/0.981/0.979。P3−P2 均值 −0.029，按种子区间 [−0.046, −0.007]。100 行正弦交互 P3−P2 平均 +0.187 但只赢 5 次，P2 在 31004、31005 有大负分。大样本正弦交互 P2、P3 总体中位数 0.916、0.908，真配对四加六阶净贡献 0.897、0.899。Mixed 第八分量按其方差归一，P2 为 0.911，N2 仅 0.002。

正式 B2 初始化后，N2−N0 和 N6−N0 平均 −0.1125、−0.1245，N2−P2 和 N6−P3 平均 −0.480、−0.463。大样本平方 N2 有四次超过 0.73，六次近零。前三种子等时延长 N0 后 N2、N6 平均差仍为 −0.068、−0.079。开发 B3 使用真投影时，100 行乘积初始检查 0.907，末轮 −0.007，正弦交互初始只有 0.070。已估到、已传入和训练后保留必须分开。

相同初始化下 N5−N3 和 N9−N7 平均 +0.067、+0.058。完整方法相对直接教师仍低 0.345、0.324。N4 是本轮平均分最高的网络（0.479），P2 为 0.803。N4 在 2,000 行正弦交互只有约 −0.001 的中位数。附加引导缓和部分失败，未显示稳定高阶恢复。这里只比较固定预算下的完整估计器。

### 2026 年 12 月方向、幅度和正交分阶恢复

[研究说明与复跑命令](../results/bnn/recovery/研究说明.md) · [450 条末轮](../results/bnn/recovery/final.csv) · [配对差](../results/bnn/recovery/paired_summary.csv) · [同状态退出](../results/bnn/recovery/exit.csv) · [真值](../results/bnn/recovery/projection_truth.csv) · [积分评分](../results/bnn/recovery/projection_scores.csv) · [动态分阶图](../figures/bnn/recovery/dynamic.png)

100 行训练时 M50 相对 D 的线性和正弦测试信号 R² 配对差中位数分别为 +0.672、+0.553。D + CP 挽回四次失败，但 M50 再加 CP 仅为 +0.019、−0.019，正弦三次全选。线性 812 第 40–45 步幅度从 0.912 降到 0.123，方向余弦仍为 0.859，断路率仅 0.006。期望似然和负 KL 同时改善。

M50 的 100 行加性正弦总体 R² 中位数 0.600，三次及以上净贡献仅 0.0013。乘积 812 的 D + CP、M50 + CP 测试为 0.186、0.162，总体却为 −0.244、−0.358。2,000 行下默认平方与乘积总体分数中位数 0.830、0.893。正弦交互四阶真值占 0.6807，M50 + CP 三次零断路且全选，四阶真配对净贡献中位数仅 0.0263，总体分数 −0.625。每格只有三个配对种子。101 项 BNN 测试、全部联合抽样重载和本机 AAAI 冻结检查通过。

### 2026 年 12 月隐藏层关闭与函数恢复

[研究说明](../results/bnn/hidden_layers/研究说明.md) · [225 条末轮记录](../results/bnn/hidden_layers/final.csv) · [配对差](../results/bnn/hidden_layers/paired_summary.csv) · [节点贡献](../results/bnn/hidden_layers/node_effects.csv) · [干预解除前后](../figures/bnn/hidden_layers/release.png)

默认线性 812、813 在大面积断路前已学到信号。M50 和短时限制权重尺度均挽回了线性及加性正弦的四个失败案例，变量选择仍常全选。100 行训练时，平方和两类交互的末轮测试信号 R² 全为负。增加到 2,000 行后平方与乘积三次都恢复，正弦交互仍未恢复。

### 2026 年 12 月小样本与输入门起点

[中文研究说明](../results/bnn/small_n/研究说明.md) · [60 次无引导拟合](../results/bnn/small_n/A_fits.csv) · [噪声列配对](../results/bnn/small_n/A_paired.csv) · [45 次起点比较](../results/bnn/small_n/B_fits.csv) · [选集变化](../results/bnn/small_n/B_changes.csv) · [等时核对](../results/bnn/small_n/B_time.csv)

训练 100 行，测试 25 行。单变量正弦三次高分但遗漏峰谷回落。乘积和余弦加性在五个新种子下，三种起点的曲面或预测均几乎平坦。线性 MFVB 的初步排序五次完美，正式训练仍能丢失真输入。非参数起点的线性配对信号 R² 增益中位数为 0.0048，个别种子改善明显。

### 2026 年 12 月非线性、初始化与结构先验

[研究说明与复跑命令](../results/bnn/nonlinear/研究说明.md) · [同等乘积比例](../results/bnn/nonlinear/A_paired.csv) · [启动和固定支持](../figures/bnn/nonlinear/B.png) · [共享与关闭概率](../figures/bnn/nonlinear/C.png) · [独立数据与新形状](../figures/bnn/nonlinear/confirm.png)

同强度的 half、tanh 两个家族中，递增支相对转向支的平均差方向相反。固定真输入后，配对起点能在五对正弦上重复找到好解；只给初始配对而保留全部输入时仍很困难。分箱知道应取五对，固定筛选列的收益含降维，不计为未知支持下的门控选择。

### 2026 年 12 月同质交互与门控诊断

[上轮预测的联合投影](../results/bnn/homogeneous/previous.csv) · [15 个拟合](../results/bnn/homogeneous/main.csv) · [分时点读出](../results/bnn/homogeneous/main_gates.csv) · [逐 seed 配对差](../data/bnn/homogeneous/main_by_seed.csv)

**上轮 105 个拟合。** 沿用旧全样本缩放，按原测试行将无噪声信号和预测分别投影到截距及五对乘积 $L_k$ 和各自的正交剩余形状 $D_k$。Original 前两对的乘积系数真值为 1.003、0.952，预测为 1.011、0.934。剩余形状系数真值为 0.299、0.326，预测为 0.195、0.215。对应约 65% 和 66% 的系数幅度。Balanced 前两对的剩余形状系数从真值 0.192、0.217 缩小到 0.097、0.114，后三对预测系数的均值绝对值均小于 0.0023。Reverse 第 3、4 对真值为 1.041、1.001，预测系数均值近零。

**本轮每种环境五个配对 seed。** 固定总体标准化，五对均为奇函数交互。[学习与选择](../figures/bnn/homogeneous/main_learning.png)中 product 和 product_sine 各 5 次都只选中前十列，五对联合开启概率均为 1。平均测试信号 $R^2$ 为 0.9282、0.9212，已知五个乘积的含截距 OLS 为 0.9992、0.9204。纯 sine 五次均未精确恢复，561 和 563 近常数，末轮空路径占 100% 和 99.8%。562、564、565 选中全部 200 列，末轮没有空路径，测试 $R^2$ 仍分别为 −0.297、−0.167、−0.537。均保留在汇总中。

**[五对系数](../figures/bnn/homogeneous/main_components.png)。** product_sine 的 $L$ 系数均值为 0.6210（真值 0.6429），$D$ 为 0.0806（真值 0.1916）。五对的 $D$ 均值在 0.0713–0.0876 之间。纯 product 也有 0.0457 的 $D$ 投影，五个 seed 的配对增量均为正，平均为 0.0349。这表明预测会响应新增的非线性形状，但原始投影幅度不能全归给该项。纯 sine 的 $D$ 预测均值仅 0.0048（真值 0.6613），测试 $R^2$ 平均 −0.2002。纯 sine 仍有 2.822% 的乘积成分，严格 $\alpha=0$ 尚未训练。

**[第 300 轮切换](../figures/bnn/homogeneous/main_gates.png)。** 同一批抽样下三环境的测试预测方差从 0.810、0.950、0.867 降至约 0.0002。product 和 product_sine 在第 350 轮已经恢复到测试 $R^2$ 0.747、0.766。纯 sine 全开时训练信号 $R^2$ 为 0.460，测试为 −0.371，泛化问题早于门控切换。第 350 轮测试为 −0.023，末轮仍未恢复。优先用 sine 的五个检查点比较持续全开和仅真输入全开。该分支与比例曲线仅做过数据、配置及读出核对，均未训练。

### 2026 年 12 月方差归因

[配对汇总](../results/bnn/summary.csv) · [函数恢复与选择](../figures/bnn/recovery.png) · [输入 PIP 与联合开启](../figures/bnn/inclusion.png)

主要对比为 $t=1$ 减 $t=0$ 的后六个真变量平均召回率变化和完整预测的测试集信号 $R^2$ 变化。按数据 seed 整组重采样构造 95% 区间。反向对照只与相同 seed 的 $t=1$ 比较。完整预测与两种掩膜共用后验抽样。两种掩膜分别仅保留 PIP 超过 0.5 的输入或前四个输入，保留者沿用原门值，无需重训。前两对 oracle 将其余分量替换为总体均值，沿用完整真值的中心和尺度。

用 96 阶二维 Gauss–Legendre 积分得到五个分量的总体方差 $(5.24503829,4.84847933,0.12909410,0.12909410,0.44030652)$，前两对占 93.5277%。表中 `pop_share` 为设计份额，`component_var` 是全样本缩放后各分量的实测方差，`cov_term` 为两倍的非重复协方差之和。后两项合计为 2.25。对照旧版两个脚本，20 个末档数据集的 X、划分、真值、f、y 逐样本相同。

**复现。** 小网络 float32 和 float64 的新旧解码、似然、固定抽样 ELBO、梯度和 Adam 更新最大绝对差均为零。非平凡 IAF 的正逆误差分别是 $7.15\times10^{-7}$ 和 $8.88\times10^{-16}$，正逆 log determinant 之和的最大绝对值分别为 $1.12\times10^{-7}$ 和 $4.44\times10^{-16}$。各 50 万次先验抽样得到共享阈值时双开概率 0.334036（MCSE 0.000667），独立时 0.249876（0.000612），与 1/3 和 1/4 相符。

对固定 Git 版和本版各训练 2,000 轮。sine 561 及 paired 561、562 的逐点预测、输入 PIP、选集、MSE、TPR、FPR 与路径密度均相同，$R^2$ 最大差 $1.11\times10^{-16}$。sine 561 的 MSE 为 0.9322，$R^2$ 为 0.5726，TPR/FPR 为 0.70/0，路径密度 0.003233。它只代表一次拟合。paired 的两个末档 $R^2$ 分别为 0.8805、0.9025，已计入主实验。

**100 个主拟合。** 五档均值用同一批 20 个数据 seed，成组 bootstrap 10,000 次，取百分位区间。末档减等方差的后六变量平均召回率为 −0.100（95% 区间 −0.208 至 −0.017），完整信号 $R^2$ 差为 +0.600（0.543 至 0.674）。恰好选中 X1–4 的次数依次为 6、11、17、19、20。末档 20 次的平均 MSE 0.2555、$R^2$ 0.8876、TPR 0.400、FPR 0、路径密度 0.001973。旧汇总对应 0.238、0.895、0.400、0、0.002260。选择率吻合，旧 HPC 逐次权重与确切源码缺失，不能据此认定逐次复现。

等方差时前四个输入召回率已达 93.75%。后六个输入的命中只出现在 569、573、574、580，四次 FDP 均至少 0.80。第 3、4、5 对完整选中分别为 1、0、2 次。573 选中 140 个输入，$R^2=-0.217$。580 有 98.4% 的抽样无完整路径，预测标准差约 0.00027，虽高于预设的近常数标记界值 $10^{-4}$，函数已接近常数。所有有限拟合均保留。

等方差时只保留前四个输入，平均 $R^2$ 从 0.2881 升到 0.3150。末档完整、PIP 掩膜、前四个输入掩膜和前两对 oracle 分别为 0.88762、0.88758、0.88758、0.93554。低 PIP 输入仍会改变预测，但末档平均 $R^2$ 只改善 0.000037。掩膜比较描述同一已训练网络，不能外推到只用四个变量重新训练的结果。

**反向对照与判断。** 在 561–565 内把 93.53% 的总体信号方差移至第 3、4 对后，X5–8 的平均 PIP 为 0.4704，X1–4 为 0.4691。第 3、4 对分别仅有 0/5、1/5 次两项 PIP 均超过 0.5。平均 99.56% 的抽样没有完整路径，五个预测的标准差均小于 $10^{-4}$。同批 seed 的平均 $R^2$ 从 0.8843 降至 −0.0017，配对差 −0.8860（95% 区间 −0.8971 至 −0.8728）。表中反向对照的 oracle 仍只保留第 1、2 对。联合开启不代表学到了交互。

方差集中到原先容易恢复的两对时，少量变量足以解释大部分信号，误选也减少。等方差下已有明显的前两对偏好，后六个输入的召回差异由少数大范围误选或函数塌缩的拟合贡献。反向对照没有显示选择随强信号稳定转移。这批数据支持方差份额对高 $R^2$ 的解释，无法单独分离函数形状、模型表达和训练困难的作用。

### 2026 年 9–10 月历史汇总

旧 MLP 数值来自 Git `79070b35:results/bnn/final_mlp_summary.csv`。表中 TPR 和 FPR 无法确定具体选中了哪些输入。

| 历史 DSS-LVR | p | 成功数 | Signal MSE | $R^2$ | TPR | FPR | 路径密度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline sine interaction | 200 | 20/20 | 0.993 | 0.560 | 0.935 | 0.043 | 0.005442 |
| Paired product | 200 | 20/20 | 0.238 | 0.895 | 0.400 | 0.000 | 0.002260 |
| Low SNR | 200 | 20/20 | 2.240 | 0.006 | 0.190 | 0.198 | 约 0.000030 |
| High dimensional | 4000 | 20/20 | 2.232 | -0.001 | 0.300 | 0.276 | 约 0.000001 |

这些 $n=5000$ 的表与历史稿主结果相符。Baseline 的六个对照各有 20/20，LBBNN-LRT、LBBNN-FLOW 和 ISLaB-FLOW 等在此配置近全选，SS-GL/GHS 的 predictor-level TPR/FPR 留空。Baseline 的部分 FPR/accuracy 区间越界，interval 方法待核对。另有 $p=50$ moderate 历史行（20/20，$R^2=0.186$、FPR 0.878）及 shallow predictor 的预测/支持行（20/20，$R^2=0.452$），两项均列于 240-fit 包的运行计划，是否进入最终论文主表仍待稿件确认。Git `79070b35:results/bnn/main2_table_input.csv` 的 ReLU/trig 条件是每种方法含 7–10 行的另一版本。

浅层 seed 569 联合密度图（Git `79070b35:figures/bnn/best_true_pair_joint_density.pdf`）有 DSS-LVR/MCMC 曲线及 $x_1,x_4$ 的 joint SKL 0.167、两个 marginal SKL 0.062/0.090，是选出的 best pair。该例能核对稿件选图，历史汇总中的 shallow predictor 行另有自身统计对象，20 次 posterior-fidelity 聚合及链样本仍待定位。

早期消融表与图（Git `79070b35:results/bnn/ablation/legacy_ablation_summary.csv` 和 `79070b35:figures/bnn/ablation/`）记录 gate、attention conditioner、浅层 feature/unit 和 stacked induced/independent edges 证据。例如四链 $p=6$ 的 feature-group normalized-ReQU 对照中，spline/affine 的 joint SKL 为 0.5692/0.8984，signal MSE 为 0.1578/0.0896，体现该历史配置的保真与预测差异。历史筛选与最终 IAF 汇总各对应不同配置。

## 固定多项式分量的结构学习、保留与纠错（方案 6.2）

[中文报告](../results/bnn/component_transfer/研究说明.md) · [总体恢复](../figures/bnn/component_transfer/recovery.png) · [分阶与混合分量](../figures/bnn/component_transfer/components.png) · [宽度对照](../figures/bnn/component_transfer/width.png) · [制表代码](../experiments/bnn/component_transfer/tables.py)

10 个新种子，12 环境内配对。直接 MFVB 平均总体 R² 为 0.826。结构起点、固定分量监督、先保护在 20/64 节点下为 0.414/0.297，普通 M50 网络为 0.440/0.359。相对普通网络的差 −0.0258 [−0.0434, −0.0098] 和 −0.0617 [−0.0697, −0.0546]。同样先保护时固定分量减总函数 +0.0063 [−0.0066, 0.0200]、+0.0010 [−0.0190, 0.0172]。固定分量下保护增量 +0.0014、+0.0028，区间均跨零。20 节点完整方案较旧平均函数起点 +0.0925，较旧引导条件后验 −0.0782。直接教师及两档完整方案独立拟合均值 6.15、9.56、14.37 秒。

2,000 行平方、乘积上，20 节点完整方案 0.792、0.882，旧平均函数初始化 0.141、−0.001。64 节点平方 0.132，较同宽普通网络 −0.6245 [−0.7282, −0.5017]。扩宽在 2,000 行对普通网络 +0.0854，对完整方案 −0.0142，差中差 −0.0996 [−0.1321, −0.0708]。100 行两者均退化。大样本正弦交互的直接教师、20 节点合并起点和先保护末轮四阶贡献为 0.678、0.009、0.109，六阶为 0.220、0.0003、0.0145，末轮未覆盖贡献 −0.616，总体 −0.526。64 节点末轮总体 −0.032。混合第八分量按自身方差归一，直接教师和两宽完整方案为 0.912、0.058、0.0003。去除误选时需检查是否连真分量一同失去。

## 持续多项式辅助学习与隐藏节点稀疏性

[中文报告](../results/bnn/poly_input/研究说明.md) · [恢复](../figures/bnn/poly_input/recovery.png) · [节点与恢复](../figures/bnn/poly_input/sparsity.png) · [分量与直连](../figures/bnn/poly_input/components.png) · [逐种子](../results/bnn/poly_input/fits.csv) · [汇总](../results/bnn/poly_input/summary.csv) · [配对差](../results/bnn/poly_input/paired.csv) · [配对区间](../results/bnn/poly_input/contrasts.csv) · [成本](../results/bnn/poly_input/costs.csv)

总体 R² 按十个种子平均。斜线依次为 1,000 / 2,000 步，开启数为两层之和。

| 环境（训练行数，每层宽度） | MFVB | 普通 R² | 辅助 R² | 普通开启数 | 辅助开启数 | 辅助 2,000 步稀疏率 |
|---|---:|---:|---:|---:|---:|---:|
| 正弦交互（2,000，20） | 0.9132 | −0.4629 / −0.4778 | 0.9099 / 0.9090 | 34.508 / 34.503 | 0.089 / 0.087 | 99.78% |
| 混合函数（2,000，20） | 0.9850 | 0.7434 / 0.7529 | 0.9842 / 0.9839 | 36.986 / 11.869 | 0.069 / 0.064 | 99.84% |
| 普通乘积（100，20） | 0.9385 | −0.0148 / −0.0131 | 0.9348 / 0.9329 | 0.442 / 0.525 | 0.235 / 0.254 | 99.37% |
| 平方函数（2,000，64） | 0.9960 | 0.7563 / 0.8237 | 0.9946 / 0.9950 | 22.871 / 22.527 | 0.024 / 0.046 | 99.96% |

同预算相对普通网络，两个时点各 40/40 提高 R²，其中 40/40 和 39/40 未增加开启总数。辅助模型延长训练的平均差依次为 −0.0009、−0.0003、−0.0019、+0.0005。第 2,000 步辅助减教师为 −0.0042、−0.0012、−0.0056、−0.0009，只有 7/40 超过教师。辅助独立拟合为普通训练成本的 9.8 至 16.3 倍。四环境复用十个种子，计数不代表四十个独立种子。

辅助第 2,000 步正弦交互四次、六次净贡献 0.6771、0.2203，混合第八项按自身方差归一为 0.9126。关闭输出直连后四环境平均分依次为 −0.00111、−0.00044、−0.00151、−0.00057。平方种子 32009 第 1,000 步的 500 抽中无隐藏节点开启，完整分仍为 0.9957。小样本乘积种子 32019 的教师为 0.7564，辅助末轮为 0.7619。保留高质量多项式及很少开启隐藏节点可以并存，未显示稳定的总体纠错或隐藏层独立恢复。

## 原始输入与全程条件变换

[研究说明](../results/bnn/persistent_cp/研究说明.md) · [开发复核](../results/bnn/persistent_cp/review.csv) · [主表](../results/bnn/persistent_cp/summary.csv) · [逐种子](../results/bnn/persistent_cp/fits.csv) · [配对区间](../results/bnn/persistent_cp/contrasts.csv) · [变量与配对](../results/bnn/persistent_cp/selection.csv) · [选集分解](../results/bnn/persistent_cp/decomposition.csv)。

确认 412 次拟合全部完成，无数值失败。正弦和式组 41001–41004 筛选后，41101–41108 上只有普通输出、输入和两层隐藏门基底平均位置均为零通过选择门槛，复核 R² −0.1619、TPR 1、FP 182.25。正式 561–580 是历史种子的配对复核，四种输出每种 20 次。锁定普通输出平均 R² −0.2573、平均误选 176.05，17/20 全选、19/20 负分。单位尺度 −0.0009、TPR 0.070，18 次近常数，无路径抽样 99.86%。短程和全程条件变换分别为 −0.2579 和 −0.3941，均 20/20 全选。全程的训练信号 R² 0.5684，拟合与留出恢复分离。

每项 20 对，按种子重抽 10,000 次。单位尺度减普通输出的 R² 差 +0.2564 [0.1694, 0.3335]，伴随漏选和路径关闭。短程减单位尺度 −0.2570 [−0.3155, −0.2016]。全程减短程 −0.1363 [−0.1897, −0.0798]，平均少开 8.97 个隐藏节点，多用 4.98 秒。全程减单位尺度 −0.3932 [−0.4279, −0.3604]。锁定配置与参照重合，门起点差和总差为同一次拟合相减。

乘积混合只迁移锁定配置 20 次，R² 均值 0.7806、中位数 0.8682。18 次恰选前四列，均值 0.8674。564、569 预测近常数，误选 113 和 178 列，贡献全部弱变量入选，后六列总体召回 8.33%。该组前四列解释 93.53% 的信号，正弦组仅 59.03%。锁定正弦组每次选集覆盖率为 1，但掩膜总体分均值 −0.24862。乘积组掩膜总体分 0.78096，18 次四列集合已达到同规模上限。初算三项均非正，[加密核算](../results/bnn/persistent_cp/precision.csv)保留了常数附近的积分波动。没有证据说明高召回等于学对交互，也不能从总体覆盖差推断重训收益。

## 原门复现与 Smooth Step 宽度趋势

[中文报告](../results/bnn/gate_reproduction/README.md) · [原稿与固定版对照](../results/bnn/gate_reproduction/requ_comparison.csv) · [分组汇总](../results/bnn/gate_reproduction/summary.csv) · [配对区间](../results/bnn/gate_reproduction/contrasts.csv) · [趋势图](../figures/bnn/gate_reproduction/width_trend.png) · [宽度汇总](../results/bnn/gate_reproduction/trend_summary.csv) · [宽度差值](../results/bnn/gate_reproduction/trend_changes.csv)

正弦 561–580 原稿 R² 0.5598、TPR 0.935、FP 8.10、路径密度 0.00544。固定 Git 版在按附录还原的 CPU 环境为 0.5008、0.930、24.45、0.01808，572 和 574 全选。配对 CUDA 原门为 0.3093、0.935、56.90、0.02359。原门与固定版在同一 CUDA 的 20 个终点吻合，历史集群原件不全。

开发 42101–42108 没有宽度同时满足三项均值条件，按预先写入的规则取半开位置相同的 δ=2。正式 δ=1、2 的测试 R² 分别为 −0.1956、0.3160，FP 154.20、54.85，FN 0.35、1.75。与 CUDA 原门的配对 R² 差分别为 −0.505 [−0.741, −0.269]、+0.007 [−0.183, +0.197]。乘积组两门 R² 为 0.8876、0.8677，恰选前四列 20、19 次。δ=2 在 579 上仅选前两列。后六列两门召回均为 0。

正弦另补 140 次，复用原门和 δ=1、2 的 60 次，按宽度比较相同的 20 个种子。δ=2.25、2.5、2.75、3 的平均 R² 为 0.421、0.412、0.393、0.418。3 减 2.25 为 −0.003 [−0.166, +0.160]，FP 少 21.05、FN 多 0.55。3 减 2 平均少误选 41.85 个 [−78.29, −5.41]，平均多漏选 1 个 [−0.42, +2.42]。δ=3.5、4、5 分别有 6、12、16 次近常数，均值降到 0.368、0.212、0.088。区间以数据种子为单位，按 Student-t 计算，未设非劣界。

## 2026-12-22 · MSI 实现和短作业实测

- [门尺度积分](../experiments/bnn/msi_bnn/common.py)复核原门 A=0.14756380933，B=0.09045409299，数值积分估计绝对误差分别约 7×10⁻¹⁴、6×10⁻¹⁵。单项匹配宽度 2.56466946 和 2.96113186，折中 2.78642173 的相对偏差分别为 −12.6393% 与 +12.6393%。
- 本机 33 项 MSI 测试通过。MSI 环境 24 项流程和分析测试通过。短作业 `10852915` 在 aga23 正常结束，Slurm 用时 81 秒，驱动 580.196.11。7 个短配置覆盖四种网络、两门、预热与重置、恢复、500 抽读出和统计，另有 9 项计算节点测试通过。锚点与 NADE 256 抽的稳定步时第 90 百分位分别为 0.03981 秒与 0.17420 秒，最大保留显存 7,058/40,440 MiB。原始记录在本批 `pilot/test-mvz_natx/pilot.json`，详见[交接说明](../experiments/bnn/msi_bnn/README.md)。短作业未进入科学评分。
- 清理后核实本地旧 BNN 2,774 个文件、152,036,250,894 字节，旧 RAT-Flow 5,443 个文件、15,614,063,929 字节已移除。MSI 旧档案移除 13,913 个文件，BNN 3,974,523,201 字节，RAT-Flow 41,569,633,634 字节。清理前后 90 组正式输入和参考依赖的路径、文件号、修改时间及大小一致。本地 `python -m test.AAAI.unified_formal.freeze --check` 复核 9 个设置、3 个方法、10 个种子及 55 个源码文件通过。

## 2026-12-22 · MSI 正弦独立确认与乘积迁移

[中文报告及图](../results/bnn/msi_bnn/README.md) · [分组结果](../results/bnn/msi_bnn/summary.csv) · [配对区间](../results/bnn/msi_bnn/bootstrap.csv) · [开发排名](../results/bnn/msi_bnn/ranking.csv) · [未成功原因](../results/bnn/msi_bnn/failures.csv)

1,440 个计划单元复用 96 次，实际完成 1,344 次拟合。自然门读出成功 833 次，511 次未通过 A。未见计算故障或 B 评分异常。开发锁定单通道边界 MADE、全开 200 步继承 Adam、MC=256、c=3、G=5、Smooth Step δ=2.25。开发成功 14/16，成功条件 R² 为 0.604。

独立正弦主对比中，原训练 ReQU 成功 36/40，条件平均 R² 为 0.577。锁定 Smooth Step 成功 33/40，均值 0.595。各自成功集均值差 +0.018 [−0.010, 0.044]，共同成功 30 对差 +0.014 [−0.016, 0.044]。两项 95% 区间均跨零。FP 由 5.78 降至 0.33，FN 由 0.86 升至 2.18，后六列召回由 85.6% 降到 63.6%。两层开启数从 7.95 / 3.20 增至 9.46 / 4.33。固定 Smooth Step 时，更换整套训练配方的次要差值为 +0.031 [0.004, 0.057]，共同 29 对差 +0.037 [0.010, 0.065]。

乘积迁移中原训练 ReQU 为 40/40、0.886，锁定 Smooth Step 为 39/40、0.869。主差 −0.017 [−0.066, 0.008]，共同 39 对差 −0.018 [−0.067, 0.008]。新方案成功集中 67 个误选和两次后六列命中均来自 730301 重复 1，A 判定通过，B 信号 R² 为 −0.01294，断路占比 98.4%。按预先规定保留此行。

## 2026-12-22 · 上批归档清理与新一轮依据

上批 `bnn_20261222_28f932d_a` 的 [README](../results/bnn/msi_bnn/README.md)、[报告](../results/bnn/msi_bnn/report.md)、[配置汇总](../results/bnn/msi_bnn/summary.csv)、[逐次标量](../results/bnn/msi_bnn/runs.csv)、[选优记录](../results/bnn/msi_bnn/selection_record.json)、配对区间、排名、图及复现信息已保留。以上轻量结果已在 GitHub main 的 `79dd0ab10ed986f4dd0e23a0107912ab997e92ac`，前文“尚未提交”仅描述当时的回传状态。

共 1,344 次独立拟合。正弦确认的原配方 ReQU、原配方 SmoothStep、边界配方 ReQU、边界配方 SmoothStep 分别为 36/40 与 0.577、32/40 与 0.564、35/40 与 0.578、33/40 与 0.595，均值只计成功训练。主比较区间跨零。最后一组 G=5 的 40 次训练均全程触发梯度裁剪，按次统计的范数中位数与 90% 分位数再取中位数约为 36,949 与 97,600。由此安排裁剪搜索，尚不能断言放宽裁剪能改善恢复。

确认原批次 finish 作业 10853825 已结束且无活跃依赖后，只清理该批次已确认归属的原始数据、模型、训练中间状态、回传包及冗余明细。以下为文件内容字节数，非配额估算。

| 位置 | 清理前 | 清理后 | 释放 |
|---|---:|---:|---:|
| Windows 本批本地归档 | 1,732,598,683 | 6,274,581 | 1,726,324,102 |
| MSI 旧批 home，含保留的 GPU 环境 | 7,082,347,777 | 5,125,202,292 | 1,957,145,485 |
| MSI 项目内该批专用存储 | 194,463,899,556 | 0 | 194,463,899,556 |

Windows 删除 5,410 个文件，MSI 删除 16,915 个文件。检查的 scratch 和临时位置没有额外确认属于本批的大文件。原批 MSI 保留轻量 compact、代码和激活环境，不再依赖原始存档或旧监控来读取结论。清理记录见本地 `data/bnn/finetune/finetune_20261222_79dd0ab_a/local-cleanup.json`、`clean_old.output` 和 MSI 旧批 `cleanup/old-20261222-retired.json`。新一轮结果待托管结束后复核。

## 2026-12-22 · 正弦交互三阶段精调

[主要比较](../results/bnn/finetune/README.md) · [报告](../results/bnn/finetune/report.md) · [逐次查看](../results/bnn/finetune/runs.md) · [按种子选中的重复](../results/bnn/finetune/best_of_4.csv)

104 个配置、2,080 次训练。974 次通过 A，1,106 次未通过，B 评分异常 0 次。五份数据共选出 449 个配置与数据组合的最佳启动，其中三次 B 信号 R² 为负，均按规则保留。综合首名为 MLP 20×20、MADE 64×64、G=5、预热 200、学习率 0.00005，成功 6/20、覆盖 4/5、成功均值 0.6011、择优均值 0.731520。相同网络 G=40,000、预热 225、学习率 0.0003 成功 19/20、覆盖 5/5、成功均值 0.6137、择优均值 0.731428。后者比前者在共同四份数据上平均高 0.0096，比本批复跑的上批锁定配置在五份数据上平均高 0.0715。三层首名 G=5、预热 225、学习率 0.00002 成功 4/20，覆盖 3/5，择优均值 0.6831。上述均为开发结果。

<!-- iaf_a_20261224_7bc6ed9_a -->
## 2026-12-24 · 联合 IAF 方案 A

[联合 IAF 方案 A 结果](../results/bnn/iaf_group_a/iaf_a_20261224_7bc6ed9_a/report.md) · 批次 `iaf_a_20261224_7bc6ed9_a` · 正弦数据种子 842206。55 次训练中 15 次通过 A，5/11 个配置可选出一次启动，B 评分异常 0 次。拟合计时共 82.7 分钟。本批05 组成功 5/5，择优 R² 0.7567。同序末层改动的择优 R² 差分别为 02−01 无法比较、04−03 无法比较、06−05 无法比较、08−07 无法比较。09 与 11 同时改变了排列和结构层位置。各自减同序普通对照后的 R² 差中差为 —，不能单独归因于更新位置。同一份数据上的五次启动只刻画优化随机性。B 用于本批探索，跨数据集表现须另行验证。成功次数只说明本批启动的稳定性。

[本地报告](../results/bnn/iaf_group_a/iaf_a_20261224_7bc6ed9_a/report.md) · [五选一](../results/bnn/iaf_group_a/iaf_a_20261224_7bc6ed9_a/best_of_5.csv) · [16 项对比](../results/bnn/iaf_group_a/iaf_a_20261224_7bc6ed9_a/contrasts.csv)。历史 0.731428 来自五份开发数据上的 Best-of-4，未纳入本批对比。
<!-- /iaf_a_20261224_7bc6ed9_a -->

### 2026-12-24 · 联合 IAF 方案 A 结果发布

[总览与逐次验证结果](../results/bnn/iaf_group_a/README.md)已随原报告和四张结果表上传至 GitHub main（`5e9b8c6`）。普通 IAF 通过 15/25 次，结构调整组通过 0/30 次。后者每次均选中 200 个输入，其中 22 次有通路但未改善误差，8 次预测近乎常数。末轮 50 个分层修正量均非零。结构调整组没有 B 分数。

## 2026-12-26 · 四行消融的历史参照

按 `DSS_LVR_Ablation_MSI_Codex.md` 核对 `main@5e9b8c6` 与本地既有表。以下只记录此前证据，未为本批设定结果门槛。

- [总体投影](../results/bnn/persistent_cp/difficulty.csv)表明加性函数解释 Smooth 信号方差的 15.5%。前四个变量可解释 59.0%，乘积主导设计对应 93.5%。[完整多项式空间](../results/bnn/persistent_cp/degrees.csv)在一次、二次、三次和五次时累计解释 13.5%、27.7%、89.5%、99.7%。这些比例描述真函数难度。
- [精调汇总](../results/bnn/finetune/summary.csv)中，研究者选定 `MLP20x20_MADE64_G40000_W225_lr0.0003`。842201–842205 每份数据各四次启动，19/20 通过 A，覆盖 5/5，每份四选一的 B 信号 R² 等权均值为 0.731428。
- [本地 55 次训练](../results/bnn/iaf_group_a/iaf_a_20261224_7bc6ed9_a/runs.csv)都用 842206。[同一数据五选一](../results/bnn/iaf_group_a/iaf_a_20261224_7bc6ed9_a/best_of_5.csv)中，05 原循环普通对照 5/5 通过 A，入选 R² 为 0.7567，FP 和 FN 均为 0。07 全排列交替普通对照 2/5 通过，入选 R² 为 0.6933。结构重参数化分支 0/30 通过，按当时规则没有 B 分数。单份数据无法证明排序或掩码的普遍效果。

本次[四行消融](DECISIONS.md#2026-12-26--smooth-四行消融)跨五份独立数据择优，并对全部可评分记录计算 B。运行和回传状态见 [STATE](STATE.md)，本批实测值及报告入口仅在复算通过后补录。

<!-- ab4_20261226_5e9b8c6_a-verified -->
## 2026-12-26 · Smooth 四行消融回传

[四行消融报告](../results/bnn/ablation4/ab4_20261226_5e9b8c6_a/report.md) · [逐次表](../results/bnn/ablation4/ab4_20261226_5e9b8c6_a/runs.csv) · [配对差](../results/bnn/ablation4/ab4_20261226_5e9b8c6_a/paired.csv)

Smooth 正弦交互四行消融，400 条拟合，80 个跨数据选择，40 个十份组。每份数据各方法一次训练。按 A 锁定后评分全部可评 B。

下列 R² 依次为跨数据五选一均值、原始十份组均值、按正分及有效结构保留后的十份组均值。Dense 仅按正分筛选。隐藏路径稀疏率不含输入。

第 1 行 Dense BNN，R² 为 -0.31342、-0.36332、—，可评 100/100，保留 0，胜者有分 20/20。

第 2 行 DSS-LVR，R² 为 0.60848、-0.04586、0.62120，可评 100/100，保留 32，胜者有分 20/20。

第 3 行 DSS-LVR + Role-aware IAF，R² 为 0.69374、0.48787、0.61015，可评 100/100，保留 86，胜者有分 20/20。

第 4 行 DSS-LVR + Role-aware IAF + Single-channel role-boundary MADE，R² 为 0.69436、0.43581、0.61418，可评 100/100，保留 80，胜者有分 20/20。

双方可评时，同一 seed 上的平均 R² 差与对数为 2-1 +0.31746（100 对），3-2 +0.53373（100 对），4-3 -0.05206（100 对），4-1 +0.79913（100 对）。五选一包含数据难度的选择，方法可能选中不同数据。
<!-- /ab4_20261226_5e9b8c6_a-verified -->

### 2026-12-26 · 四行消融结果发布

[结果总览](../results/bnn/ablation4/README.md)已在 GitHub main 发布（4a97d6b）。第 3 行角色循环相对第 2 行普通排列，100 份配对的信号 R² 平均差为 +0.53373，95% 重抽区间 [0.41726, 0.64525]。在双方均保留的 26 份上差为 −0.01193。第 4 行相对第 3 行，100 份的平均差为 −0.05206，区间 [−0.12144, 0.01223]。两行仅 9/20 个五份组选中相同数据，五选一均值接近，尚无边界掩码明确改善恢复的证据。
