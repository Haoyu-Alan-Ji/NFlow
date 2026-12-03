# NFlow 研究总览

项目起于明尼苏达大学生物统计方向的 Bayesian variable selection 和 sparse learning 合作。目标是在离散 spike-and-slab（DSS）模型中同时保留后验零点质量、非零效应的不确定性与参数间依赖，并通过连续潜空间中的 normalizing flow 实现可计算的变分推断。神经网络主线把同一思想推广到 predictor、hidden unit 和由节点诱导的 edge/path。

| 主线 | 科学问题 | 当前出版状态 |
| --- | --- | --- |
| RAT-Flow / Role-Aware Threshold Flow | 在回归等模型中分离 slab、activation 与共享阈值，用三角色 affine coupling 近似连续潜后验，再解码系数及 inclusion。 | 迁移记忆记录 AAAI-27 Main Technical Track 已接收。待对照 accepted manuscript、最终 author responses 和 camera-ready 源文件。 |
| DSS-LVR Flow / 稀疏 BNN | 用可共享的结构门控表达节点选择、非线性函数和联合后验，检验弱信号与高维下的失效。 | 迁移记忆记录已投 ICLR 2027 并取得实质评审意见。最终决定与后续投稿安排待确认。 |

## 历史演进

1. **连续潜表示。** 从 normalizing flows 与 Real NVP 出发，把可逆变换放在连续 augmented space，通过非双射阈值映射恢复系数的离散零点。早期 `LaST`、`LAST`、`semantic flow` 等名称随表示和 transport 一起演变。
2. **后验恢复与选择。** 2026 年 5–6 月从只看 PIP 转向用 MCMC 检查边际和联合后验。早期探索过两段 transport、recovery/selection checkpoints 和阈值附近的敏感性。历史保存的运行中确有 double-flow，当前 RAT 实现用单一 flow，仍有 stagewise checkpoint 规则。两类证据均应保留。
3. **RAT-Flow 稳定成线。** 6–7 月形成角色分块 affine coupling、Gaussian 五环境和 conditioner/partition controls。10–12 月补 conventional MFVB-DSS、pairwise SKL、相关设计、Poisson、Boston 和 GSE32448，并修订快慢比较的口径。原始性能表、K=16 timing 和 rebuttal pilot 各有独立 provenance。
4. **从标量到节点。** 6–9 月从浅层 ReLU/残差表示走向 feature、unit、诱导连通性与 stacked MLP。硬门控化简为一个 primitive state，再选连续映射。历史 embedding、独立 edge 和 attention/spline ablations 留有归档。
5. **BNN IAF 与投稿。** 9–10 月的 IAF 主线以 MADE 的坐标级三角依赖和角色轮换近似联合后验。20-replicate 汇总显示 baseline 有较好的支持恢复和压缩，paired product 的函数表现与 PIP 选集有明显落差，low-SNR 和高维有显著塌缩。
6. **结构先验修订。** 11 月记录将问题推进到可交叠 groups、任意阈值分配、joint slab 与 outgoing 参数语义。已见代码覆盖若干特例。长期目标还包括 attention projection、context edge 和纵向结构，仍属科研讨论。

接手时先读 [STATE](STATE.md) 确认代码和证据位置，再查 [THEORY](THEORY.md)、[ONGOING](ONGOING.md)、[DECISIONS](DECISIONS.md) 及 [REPORT](REPORT.md)。AAAI 包原有 [README](../AAAI27_rebuttal_verified/README.md) 保留为历史操作说明，[原稿补充材料](../RAT_Flow_CodeSupplement/code_data_supplement/README.md) 保留原有算法和表格说明。历史细节及材料清单见 [项目记忆](../codex/PROJECT_MEMORY.md)。
