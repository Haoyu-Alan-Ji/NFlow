# NFlow 研究总览

[BNN 实验代码与测试](../experiments/bnn/README.md) · [最新状态](STATE.md) · [理论](THEORY.md) · [研究决策](DECISIONS.md) · [待讨论问题](ONGOING.md) · [结果索引](REPORT.md)

项目起于明尼苏达大学生物统计方向的 Bayesian variable selection 和 sparse learning 合作。目标是在离散 spike-and-slab（DSS）模型中同时保留后验零点质量、非零效应的不确定性与参数间依赖，并通过连续潜空间中的 normalizing flow 实现可计算的变分推断。神经网络主线把同一思想推广到 predictor、hidden unit 和由节点诱导的 edge/path。

| 主线 | 科学问题 | 当前出版状态 |
| --- | --- | --- |
| RAT-Flow / Role-Aware Threshold Flow | 在回归等模型中分离 slab、activation 与共享阈值，用三角色 affine coupling 近似连续潜后验，再解码系数及 inclusion。 | AAAI-27 Main Technical Track 已接收。[正文与独立补充材料](../papers/aaai/)已归档，提交状态由作者确认。 |
| DSS-LVR Flow / 稀疏 BNN | 用可共享的结构门控表达节点选择、非线性函数和联合后验，检验弱信号与高维下的失效。 | 迁移记忆记录已投 ICLR 2027 并取得实质评审意见。最终决定与后续投稿安排待确认。 |

## 历史演进

1. **连续潜表示。** 从 normalizing flows 与 Real NVP 出发，把可逆变换放在连续 augmented space，通过非双射阈值映射恢复系数的离散零点。早期 `LaST`、`LAST`、`semantic flow` 等名称随表示和 transport 一起演变。
2. **后验恢复与选择。** 2026 年 5–6 月从只看 PIP 转向用 MCMC 检查边际和联合后验。早期探索过两段 transport、recovery/selection checkpoints 和阈值附近的敏感性。历史保存的运行中确有 double-flow，当前 RAT 实现用单一 flow，仍有 stagewise checkpoint 规则。两类证据均应保留。
3. **RAT-Flow 稳定成线。** 6–7 月形成角色分块 affine coupling、Gaussian 五环境和 conditioner/partition controls。10–12 月补 conventional MFVB-DSS、pairwise SKL、相关设计、Poisson、Boston 和 GSE32448，并修订快慢比较的口径。原始性能表、K=16 timing 和 rebuttal pilot 各有独立 provenance。
4. **从标量到节点。** 6–9 月从浅层 ReLU/残差表示走向 feature、unit、诱导连通性与 stacked MLP。硬门控化简为一个 primitive state，再选连续映射。早期独立 edge 与 attention/spline 消融见 Git `79070b35:results/bnn/ablation/`。
5. **BNN IAF 与投稿。** 9–10 月的 IAF 主线以 MADE 的坐标级三角依赖和角色轮换近似联合后验。[历史 20 次汇总](REPORT.md#dss-lvr-bnn)显示 baseline 有较好的支持恢复和压缩，paired product 的函数表现与 PIP 选集有明显落差，low-SNR 和高维有显著塌缩。
6. **结构先验修订。** 11 月记录将问题推进到可交叠 groups、任意阈值分配、joint slab 与 outgoing 参数语义。相关 slab、attention projection、context edge 和纵向结构仍属科研讨论。
7. **2026 年 12 月配对实验。** [BNN 方法](../Python/bnn/)统一输入与隐藏节点，支持重叠参数组和任意阈值共享。[五档设计](../experiments/bnn/design.py)只改变五对变量的信号方差份额，检验方差集中能否解释高函数恢复与低变量召回并存。

8. **方向、幅度和分阶恢复。** 从[小样本输入门](../results/bnn/small_n/研究说明.md)和[隐藏层断路](../results/bnn/hidden_layers/研究说明.md)继续到[条件引导与总体投影](../results/bnn/recovery/研究说明.md)。现在分别检查平均预测方向、幅度、跨网络分歧和结构连通。用总体正交投影检查高分是否来自目标非线性，再比较预测、稀疏性和早期干预撤销后的保持情况。

9. **从诊断转向训练数据估计。** 以 `6dfe4aa` 为起点，先检验带噪训练数据能否估计稀疏 Legendre 函数，再检验只用其初始化、撤掉教师后原输入网络能否保留或改善估计。条件引导为附加对照。[开发、Oracle 和新种子正式结果](../results/bnn/poly_transfer/研究说明.md)已完成。直接 MFVB 多项式在本设计下平均分最高，单靠函数初始化无法稳定保留已有非线性。

接手时先读 [STATE](STATE.md) 确认代码和证据位置，再查 [THEORY](THEORY.md)、[ONGOING](ONGOING.md)、[DECISIONS](DECISIONS.md) 及 [REPORT](REPORT.md)。[原稿补充材料](../results/ratflow/submission/README.md) 保留原有算法和表格说明。历史细节及材料清单见 项目记忆 (Git `02f1b86:codex/PROJECT_MEMORY.md`)。

## 固定多项式分量与网络内保留 · 开发前记录

用户已确认推进方案 6.2。研究目标是让原输入 DSS-LVR 网络先学固定多项式分量，在同一网络内保护已学通道，再全部放开纠错。直接 MFVB 作为精度与成本参照。

## 固定分量监督和联合纠错 · 方案 6.2

[方案 6.2](../results/bnn/component_transfer/研究说明.md)从上轮标量预拟合推进到分列监督、同一网络内部保护及完整联合更新。20 节点大样本平方和乘积明显胜过上轮平均函数初始化，接近普通网络。大样本正弦交互的真配对全部进入第一层，四阶和六阶的净贡献仍有限。混合第八分量不能随其余七项稳定恢复。总体精度与成本仍支持保留直接 MFVB 作为参照，尚未确认新的论文主张。

## 持续多项式输入与隐藏节点稀疏性

研究主线仍为 DSS-LVR BNN。正交多项式先用于诊断可估计性，再用于平均函数初始化和方案 6.2 的短期分量监督。本轮把同一组固定分量持续送入两层隐藏层和输出层，全程保留原始路径，由网络共同学习。[四环境实验](../results/bnn/poly_input/研究说明.md)中，辅助网络在两个预算下均逐种子胜过普通网络，接近直接 MFVB。隐藏节点极少开启，去掉输出直连的同抽样读出接近零分。已有证据支持完整预测保留复杂信号，尚不能把收益归给隐藏表征或稳定的教师纠错。

## 回到 200 维原始输入的稀疏 BNN

持续多项式输入在 2,000 步时四环境平均信号 R² 约 0.955，关闭输出直连后各环境均接近零。高分可以靠辅助输出路径维持，无法据此判断隐藏层是否学到非线性。研究者决定回到原始 X 与带噪 y，单独检验输入和两层隐藏门的位置初始化，以及高斯线性输出的条件后验坐标能否同时改善函数恢复、漏选和误选。隐藏节点开启数与断路率和预测一起读。

[原稿两组模拟](../experiments/bnn/persistent_cp/)先在正弦和式交互组开发和配对复核，再用同一配置一次迁移到乘积混合组。后者信号高度集中，可用来区分前四个强变量的预测与后六个弱变量的选择。正交多项式仅描述真函数形状，不再参与训练和预测。

## 原协议下的结构门比较

[上轮结果](../results/bnn/persistent_cp/summary.csv)同时改变门函数、全开阶段、总步数与初始位置，正弦组普通输出平均 R² −0.257，无法把退化单独归到 Smooth Step。用户决定先复现原稿 Normalized ReQU，再在同一预算和同一第 300 步状态下只换结构门。主问题是恢复、误选与结构稀疏能否兼顾。正弦和式负责选宽度与正式比较，乘积混合只检查锁定宽度的迁移和弱变量选择。见[本轮实现](../experiments/bnn/gate_reproduction/)和[历史依据](../results/bnn/gate_reproduction/history.csv)。

看到两档正式结果后，用户决定追加正弦组宽度趋势。沿用 20 个种子和相同训练分支，比较误选减少、漏选增加及隐藏层断路的共同变化。见[补充趋势](../results/bnn/gate_reproduction/trend_summary.csv)与[研究说明](../results/bnn/gate_reproduction/README.md)。

## 2026-12-22 · MSI 上的原始 DSS-LVR BNN 对照

回到 200→20→20→1、两个共享阈值、独立标准正态先验及完整高斯 ELBO。目标是在训练成功率近似时提高成功训练后的样本外信号 R²，同时考察误选、漏选及隐藏节点稀疏性。开发只看正弦和式交互，冻结配方后才评估独立正弦和乘积迁移。多项式仅作历史难度参照。入口见 [MSI 实验代码](../experiments/bnn/msi_bnn/) 和 [前轮门宽结果](../results/bnn/gate_reproduction/README.md)。

## 2026-12-22 · 原始 DSS-LVR BNN 的结构与优化精调

在[上一批 MSI 研究](../results/bnn/msi_bnn/README.md)之后，回到原始 Gaussian ELBO 和节点出边分组，考察模型容量与优化尺度能否同时改善正弦交互恢复和结构稀疏性。当前[精调程序](../experiments/bnn/finetune/)以同一数据四次启动中由含噪 A 选出的预测为主，比较无噪 B 上的等数据权重恢复。另列单次成功表现、成功率、覆盖、误选漏选与结构。B 在这一轮属于开发数据。独立确认、乘积迁移、正式消融和外部比较留待后续。

<!-- iaf_a_20261224_7bc6ed9_a -->
## 2026-12-24 · 联合 IAF 方案 A

沿用原始 200 维输入、原 DSS-LVR 先验与高斯 ELBO，多项式只作难度参照。
本批在联合 Role-Aware IAF 的部分层中使用出边组和阈值归属，考察同序条件下的信号恢复、变量选择、隐藏稀疏性与计算成本。
[模型与配置矩阵](../experiments/bnn/iaf_group_a/flow.py)独立于旧入口。
<!-- /iaf_a_20261224_7bc6ed9_a -->

## 2026-12-26 · 原始输入稀疏 BNN 与四行消融

依据用户确认的 `DSS_LVR_Ablation_MSI_Codex.md` 第 1 节，讨论基点为 `main@5e9b8c6`。论文要同时回答四个问题。能恢复多少非线性信号，能找回哪些输入，能压缩多少隐藏路径，推断需要多少时间。以往有的设计能选出变量却难以恢复函数，也有少量强变量主导得分、其余真变量被漏掉的情形。[持续多项式输入](../results/bnn/poly_input/研究说明.md)的高分又依赖输出直连。现保留原始 X、原高斯似然、原先验与完整 KL，多项式只衡量模拟函数的难度。

**方法章节的讨论稿。** 2.1 从一般参数组和连续增广表示写起，以 SmoothStep 和共享阈值下的联合纳入说明精确零与先验依赖。Normalized ReQU 和门宽校准简述即可，组稀疏命题和模型大小分布不单列。2.2 直接用多层感知机的连接定义输入与隐藏节点组，区分结构开启和函数依赖。2.3 从 RAT-Flow 的角色感知仿射耦合过渡到联合 IAF，分别讨论角色排序与 MADE 掩码，并说明增广空间中的变分推断和映射得到的稀疏后验。合并变换的计算动机是减少用时。旧模型的加速幅度不能外推到本轮。

**实验章节的讨论稿。** 3.1 通用设置，3.2 模拟设计、方法比较与消融，3.3 真实数据应用。比较拟分为函数恢复与输入选择、函数恢复与网络压缩两条线。已确定执行的范围只有 [Smooth 四行消融](DECISIONS.md#2026-12-26--smooth-四行消融)。[运行状态](STATE.md)与[待讨论问题](ONGOING.md)分别记录实际进度和后续选择。本轮未改论文。部署时仅同步至 MSI，后续按用户要求分批发布结果、代码和研究记录。

## 2026-12-26 · 固定同一份数据比较多次启动

[旧 Smooth 消融](../results/bnn/ablation4/README.md)跨五份数据择优，混合了数据难度和训练随机性。[新实验](../experiments/bnn/multistart550/)固定数据，比较单次训练与按含噪验证误差五选一的函数恢复、输入选择、隐藏路径压缩和总成本。Smooth 沿用四行对照，Full 另分别改变交互频率、列相关或无关变量数。所有行和误差独立，列相关只发生在同一行内。尚未评价同一受试者重复测量的依赖，结论不外推至纵向数据。

## 2026-12-27 · 高维与高频交互中的深度和稳定性

[上批五启动](../results/bnn/multistart550/README.md)中，p=1,000 和频率翻倍的 Full 分别有 3/10 和 6/10 份数据五次均失败。新一轮固定同一数据五次启动，考察两层和三层网络怎样产生更好的候选。用原配方比较 20×40 与 20×20×20，再让各深度独立选择架构、学习率和切换设置。独立确认时一起看成功概率、函数恢复、后六个真变量的召回、误选、路径和训练成本。[实验入口](../experiments/bnn/depth_tuning/) · [选择依据](DECISIONS.md) · [运行进度](STATE.md)。

## 2026-12-28 · 首层 U 初始化与十次启动

复核[上批逐次结果](../results/bnn/depth_tuning/depth_20261227_dd50bfa_a/runs.csv)、[五选一](../results/bnn/depth_tuning/depth_20261227_dd50bfa_a/best5.csv)和[逐列 PIP](../results/bnn/depth_tuning/depth_20261227_dd50bfa_a/inclusion.csv.gz)后，高频调优两层的 7 个成功胜者均只选中前四列中的一对或两对，后六列命中 0/42，误选合计 0。原表后六召回 15% 全来自另外 3 个失败胜者。高频所有配置中，开发 90 次和确认 36 次达到原成功标准，均未完整选中任何一对后六变量。这些启动共享数据。

[本轮实现](../experiments/bnn/u_init/)在高频场景检验训练样本能否发现变量对，以及把配对信息写入首层连续权重位置后能否恢复正弦交互。高维场景分别减慢首层权重对应的尺度或位置更新，并比较五次和十次启动带来的恢复与成本变化。[执行选择](DECISIONS.md) · [待检验问题](ONGOING.md) · [实际进度](STATE.md)。

同一设计在 MSI 上分 CPU 和 A100 两批独立训练。关注固定十次启动预算下，各环境中相对基准的成功覆盖、验证集实际选中率和交互恢复改善。两批使用同一组确认数据。

[GPU 实验报告与 16 组确认结果](../results/bnn/u_init/README.md)已回传。高频筛选在前十候选中找到后六真对 30/30，但 100 个十选一胜者均未完整选入任何一对。高维三层减慢位置更新在十次启动下提高预测 R²。CPU 待独立复算，暂不作跨设备结论。

## 2026-12-29 · 首层权重分解与分层门控

上一批高频中，训练评分可以找到真实配对，预测提高却未伴随后六交互恢复。本轮[固定 24 个配置](../experiments/bnn/rwf_gating/README.md)，用随机 U0 与原始输入，直接检查全开期间有没有形成交互、恢复选择后还剩多少。高维沿用两种深度的 H2，考察输入与隐藏门的恢复顺序和温度对失败、预测和变量选择的共同影响。区分同一启动的学习轨迹与按 A 十选一后的可用性。上轮 CPU 对照已按决定中止，跨设备问题未解决。用户随后将本轮正式训练改为 MSI CPU，GPU 预检与接续在开跑前取消，部署与回传见[当前状态](STATE.md)。

2026-12-30 已完成[本批 CPU 报告与 24 组对照](../results/bnn/rwf_gating/README.md)。GH 在高维与高频下表现相反。高频在共同预热末步尚无明确的首层分解收益。完整结果、运行版本及本地留存范围见[结果索引](REPORT.md)和[当前状态](STATE.md)。
