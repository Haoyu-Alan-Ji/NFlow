# NFlow 研究总览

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
