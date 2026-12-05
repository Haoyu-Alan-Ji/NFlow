# 尚未解决的研究问题

本页记录原项目讨论的停留点与当前证据缺口，具体实验和论文决策在 Chat 中讨论并由用户确认。更早的讨论和材料名称留在 [PROJECT_MEMORY.md §5、§9](../codex/PROJECT_MEMORY.md)。

## NF28-experiment1 · 浅层后验及结构 estimand

已从 [BNN 成图](../figures/bnn/best_true_pair_joint_density.pdf) 找到 seed 569 的 selected best pair，joint SKL 0.167，边际 0.062/0.090。原记忆的 20 replicates、Active SKL 均值/中位 0.203/0.200、Zero JS 均值 0.0298 及八条 50,000/10,000 MH 协议仍需原始材料支持。浅层 v2 包给出 matched ESS 和成图规则。默认四链 6,000/1,000，正式输出实际使用的采样器与预算仍待逐链记录确认。

科学问题是 predictor 和 unit 的 slab-only strength、effective strength 与 inclusion 如何在 label switching、ReLU 重参数化及参考误差下稳定估计。原讨论考虑按同一 likelihood/prior 比较 matched reference、限定 conditional-active 样本、报告 split-R-hat/ESS 与函数一致性，并用联合事件验证依赖。早期 attention、spline 和 unit ablation 已有归档，需与最终浅层 IAF 协议分别看。下一次讨论可从定位 seed manifest、合适的 group functional 与选图规则开始。

## NF29-experiment2 · 深 MLP 与弱信息塌缩

已确认汇总的 low SNR 和 $p=4000$ 的函数恢复接近空模型，baseline/paired product 有更好的函数恢复，paired product 的 TPR 仍低。训练样本约 4000 的 high-dimensional 实验中 $p$ 约等于训练样本数。历史 fan-in pilot 的具体日志与改善幅度尚缺来源，HEAD 的 q0 初始化实现可供解释和对照。240-fit 包确认了包括 $p=50$ 和 shallow predictor 的六种配置，每种有 20 个 seeds。论文实际呈现的场景仍待最终稿确认。

讨论中的候选机制包括较宽初始 slab、dead ReLU、门控从 all-on 切换时的预测尺度、负 margin 平坦区、结构 prior 和变分/优化误差。保留原始 DGP、split、seed、counterfactual 和真值效应定义后，才可比较 dense、latent mean-field 与 IAF、q0 initialization 与真正 dimension-aware prior。此前提出按层记录 margins、activation variance、dead-unit/gradient 比例和 ELBO 项。Paired-product 的函数/PIP 差异仍需检查 joint draws、硬选后预测及 $f_{\rm raw}$ 各分量。Baseline 在 200 个特征仅 10 active，应再看 precision、FDP、选中数量和 exact support。

## NF30-ICLR · 主张、证据与稿件

10 月稿报告 20-replicate baseline，11 月历史评审指出 appendix 缺失、baseline estimand 与 tuning 可比性、两类 DGP 覆盖、弱信号/高维失败、role ordering 与 smooth gate 消融、预测 NLL/calibration 和真实数据缺口。已见汇总支持 baseline 的六个 comparator 各 20 成功，SS-GL/GHS 的 predictor 指标缺失。论文运行环境、最终原始结果、各对照的公平计时和最终会议决定仍待原件。备选 DART、sparse SBART、Bayesian-TPNN、以及更多 nonlinear DGP 是历史讨论提议。

继续点是确认最新版作者稿、评审原件和 venue 决定，再逐一把核心主张连到定义、证明、匹配结果与失败边界。已有 `papers/notes/methid.tex` 的 longitudinal/attention-spline 段落是历史草案。两篇主线的稿件与实验由各自主张对应。

## NF31-NN revise · 通用先验、门控和计数

讨论推进到任意 group index set 和 threshold assignment $\{r_k\}$；候选比较含全局、feature/unit、逐层与指定子集阈值，按 prior expected model size、edge/path availability 与先验预测校准解释规模与深度。joint slab 可研究共享尺度、heavy-tailed 或层间依赖，两阈值和 $N(0,I)$ 是当前代码特例。若 slab block 与 gate block 先验独立，有记忆中的分解 $\operatorname{Cov}(B_jG_j,B_lG_l)=\operatorname{Cov}(B_j,B_l)\mathbb E[G_jG_l]+\mathbb E[B_j]\mathbb E[B_l]\operatorname{Cov}(G_j,G_l)$。中心化独立 slab 可能使线性协方差为零，squared magnitudes 和 nonzero events 仍有依赖。推荐以推导假设约束讨论，后验下的 block independence 需另证。

最终 incoming/outgoing 或一般 overlap 的稿件约定待确认。当前 forward 的 outgoing 函数表达、unit metadata 和 induced topology 各有独立含义。讨论曾停在用可手算小网络核对单次门控、bias、每 draw 的 PIP 与计数。需同时决定 smooth exact-zero gate 是统计模型的一部分还是 hard target 的 surrogate。Normalized-ReQU 在 $\rho\downarrow0$ 趋近 indicator；旧 bounded ReLU 型 $m_+^{1+\delta}/(1+m_+^{1+\delta})$ 在 $\delta\downarrow0$ 趋向 $m_+/(1+m_+)$，稿件的极限表述需据此核对。

通用 pushforward 可继续讨论到 Transformer 的 projections、heads、context edges 与纵向时间 groups。这些是长期数学方向。任意 overlap decoder、joint slab、dimension-aware hierarchy、Transformer/context 及纵向应用尚无对应验证证据。

## NF24 / NF32-AAAI · Camera-ready 数学与实证

已有五环境原稿证据和 seed-400 rebuttal 增补。优先恢复最终提交的回复、accepted/CRC 源、实际表格口径，逐项对照传统 MFVB、联合恢复、相关设计、GLM/真实数据和时间。需确认旧 double-flow 设置、K=16 timing、K=8 pilot 的论文位置。真实特征以 unknown support 作解释，注入噪声可作 known-zero negative controls。

Smoothing 的既有候选推理在于若 $L_\delta\to L_H$、具可积支配且 $Z_H>0$，可经 $L^1(\Pi_0)$ 与归一化常数收敛得到 latent posterior TV 收敛，固定 hard pushforward 不增大 TV。紧支撑过渡带在 margin density 有界时有 $O(\delta)$ 的单 gate 概率，多 gate union bound 依赖维数。sigmoid 需另处理非紧尾部。有限优化/变分误差、成立条件、原文是否已有严格证明均待核对。KDE 对混合原子的处理及成功对的选择需在最终统计表中说明。

## NF33-AAAI Montréal · 交付状态

历史快照记录接收、camera-ready、现场展示及 student scholar/volunteer 事项。当前 repository 没有足以确认 CRC 上传、poster/oral 指派、注册、资助、参会人或志愿者安排的记录。具体时间线及来源线索保留在 [原记忆 §5.6、§9](../codex/PROJECT_MEMORY.md)。接手先核对正式通知及实际稿件，研究与参会决定由用户处理。
