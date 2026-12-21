# 尚未解决的研究问题

本页记录原项目讨论的停留点与当前证据缺口，具体实验和论文决策在 Chat 中讨论并由用户确认。更早的讨论和材料名称留在 PROJECT_MEMORY.md §5、§9 (Git `02f1b86:codex/PROJECT_MEMORY.md`)。

## NF28-experiment1 · 浅层后验及结构 estimand

历史成图（Git `79070b35:figures/bnn/best_true_pair_joint_density.pdf`）记录 seed 569 的 selected best pair，joint SKL 0.167，边际 0.062/0.090。原记忆的 20 replicates、Active SKL 均值/中位 0.203/0.200、Zero JS 均值 0.0298 及八条 50,000/10,000 MH 协议仍需原始材料支持。浅层 v2 包给出 matched ESS 和成图规则。默认四链 6,000/1,000，正式输出实际使用的采样器与预算仍待逐链记录确认。

科学问题是 predictor 和 unit 的 slab-only strength、effective strength 与 inclusion 如何在 label switching、ReLU 重参数化及参考误差下稳定估计。原讨论考虑按同一 likelihood/prior 比较 matched reference、限定 conditional-active 样本、报告 split-R-hat/ESS 与函数一致性，并用联合事件验证依赖。早期 attention、spline 和 unit ablation 见 Git `79070b35:results/bnn/ablation/`，需与最终浅层 IAF 协议分别看。下一次讨论可从定位 seed manifest、合适的 group functional 与选图规则开始。

## NF29-experiment2 · 深 MLP 与弱信息塌缩

[历史汇总](REPORT.md#dss-lvr-bnn)中的 low SNR 和 $p=4000$ 的函数恢复接近空模型，baseline/paired product 有更好的函数恢复，paired product 的 TPR 仍低。训练样本约 4000 的 high-dimensional 实验中 $p$ 约等于训练样本数。历史 fan-in pilot 的具体日志与改善幅度尚缺来源，历史初始化见 Git `79070b35:Python/model2.py`。240-fit 包确认了包括 $p=50$ 和 shallow predictor 的六种配置，每种有 20 个 seeds。论文实际呈现的场景仍待最终稿确认。

讨论中的候选机制包括较宽初始 slab、dead ReLU、门控从 all-on 切换时的预测尺度、负 margin 平坦区、结构 prior 和变分/优化误差。保留原始 DGP、split、seed、counterfactual 和真值效应定义后，才可比较 dense、latent mean-field 与 IAF、q0 initialization 与真正 dimension-aware prior。此前提出按层记录 margins、activation variance、dead-unit/gradient 比例和 ELBO 项。Baseline 在 200 个特征仅 10 active，应再看 precision、FDP、选中数量和 exact support。

[五档配对结果](REPORT.md#dss-lvr-bnn)显示原前两对份额越高，模型越常只保留 X1–4，信号恢复越好。等方差时已经偏好这四个输入。交换份额后的五次拟合均接近常数。现有证据不能区分第 3、4 对函数形状本身的拟合难度、门控学习和整体优化塌缩的作用。

[非线性诊断](../results/bnn/nonlinear/研究说明.md)已从各自第 300 轮续训。纯正弦持续全开仍失败，改用真输入能部分改善。从头约束支持并按配对初始化可进一步改善。怎样在无需给出对数和候选列、保留全维可训练输入时找到相近函数仍未解决。多启动的函数差异不能单独证明后验多模态。

[本轮方向与分阶诊断](../results/bnn/recovery/研究说明.md)已完成。线性及加性正弦的部分失败轨迹早期确有总体恢复，先损失幅度，随后方向与连通性下降。均值变差时，抽样方差和 KL 下降都能改善目标。局部放慢基底后 IAF 后的尺度变化很小，目前不能区分主动补偿和基底变化本来就小。条件引导可使早期输出匹配训练响应，但在 M50 上未显示稳定叠加优势。保留原输出、Unit 与 CP 三方对照，避免把输出初始化的损失算成条件变换的净收益。

正弦交互在大样本中出现另一条失败路径，接近全连通且训练拟合增长，四阶真配对贡献却小，总体误差反而变大。未覆盖净损失还不能定位到错误配对、高元项或十阶以上。未知多项式系数在相同样本下是否易估仍未检验。后续多项式推断、结构迁移、方差代价退火或自适应退出均需另行确认，当前没有待续训练。

上述待确认状态已由用户本轮授权更新。[自适应多项式、初始化、CP 与独立 Oracle](../results/bnn/poly_transfer/研究说明.md)已完成，无待续实验。大样本的高阶项可以从带噪训练数据估出。剩下的主要问题是怎样把估计传进原输入网络并保留。B2 对平方和乘积初始可部分逼近，末轮经常失去可用路径。正弦交互即使给真六阶投影，开发 B3 起点仍只恢复约 7%。仅在小样本的未知结构正弦交互上，辨识和估计本身仍是突出问题。尚不能区分表示能力、门控抽样方差和优化的因果作用。

正式直接 P2 值得保留为基线，普通起点配 P2 引导的 N4 作为网络候选对照。是否继续研究均值与逐抽误差的差距，或改动目标、先验和退出规则，留待讨论。当前证据限于独立均匀输入、最多二元且真实组互不重叠的六个 DGP。未验证更高元或相关设计，没有据此更改默认模型。

## NF30-ICLR · 主张、证据与稿件

10 月稿报告 20-replicate baseline，11 月历史评审指出 appendix 缺失、baseline estimand 与 tuning 可比性、两类 DGP 覆盖、弱信号/高维失败、role ordering 与 smooth gate 消融、预测 NLL/calibration 和真实数据缺口。已见汇总支持 baseline 的六个 comparator 各 20 成功，SS-GL/GHS 的 predictor 指标缺失。论文运行环境、最终原始结果、各对照的公平计时和最终会议决定仍待原件。备选 DART、sparse SBART、Bayesian-TPNN、以及更多 nonlinear DGP 是历史讨论提议。

继续点是确认最新版作者稿、评审原件和 venue 决定，再逐一把核心主张连到定义、证明、匹配结果与失败边界。已有 `papers/bnn/methid.tex` 的 longitudinal/attention-spline 段落是历史草案。两篇主线的稿件与实验由各自主张对应。

## NF31-NN revise · 通用先验、门控和计数

[当前实现](THEORY.md#dss-lvr-bnn-的参数与结构)已支持重叠参数组与任意阈值分配。如何通过先验模型规模、边与路径可用性及先验预测校准不同共享方案，仍待研究。joint slab 可研究共享尺度、heavy-tailed 或层间依赖，两阈值和 $N(0,I)$ 是当前代码特例。若 slab block 与 gate block 先验独立，有记忆中的分解 $\operatorname{Cov}(B_jG_j,B_lG_l)=\operatorname{Cov}(B_j,B_l)\mathbb E[G_jG_l]+\mathbb E[B_j]\mathbb E[B_l]\operatorname{Cov}(G_j,G_l)$。中心化独立 slab 可能使线性协方差为零，squared magnitudes 和 nonzero events 仍有依赖。推荐以推导假设约束讨论，后验下的 block independence 需另证。

当前节点组采用出边权重，正式稿如何表述一般重叠组与连续门控的统计含义仍待作者确认。Normalized-ReQU 在 $\rho\downarrow0$ 趋近 indicator；旧 bounded ReLU 型 $m_+^{1+\delta}/(1+m_+^{1+\delta})$ 在 $\delta\downarrow0$ 趋向 $m_+/(1+m_+)$，稿件的极限表述需据此核对。

通用 pushforward 可继续讨论到 Transformer 的 projections、heads、context edges 与纵向时间 groups。这些是长期数学方向。本轮配对实验不评价相关 slab、维度自适应层次先验或这些应用。

## NF24 / NF32-AAAI · Camera-ready 数学与实证

正式稿及九组模拟已归档，见 [STATE](STATE.md)。正文外部补充材料的链接和交叉引用由作者在 Overleaf 更新。独立 MH 计时和诊断不能替代评分样本。

Smoothing 的既有候选推理在于若 $L_\delta\to L_H$、具可积支配且 $Z_H>0$，可经 $L^1(\Pi_0)$ 与归一化常数收敛得到 latent posterior TV 收敛，固定 hard pushforward 不增大 TV。紧支撑过渡带在 margin density 有界时有 $O(\delta)$ 的单 gate 概率，多 gate union bound 依赖维数。sigmoid 需另处理非紧尾部。有限优化/变分误差、成立条件、原文是否已有严格证明均待核对。KDE 对混合原子的处理及成功对的选择需在最终统计表中说明。

## NF33-AAAI Montréal · 交付状态

历史快照记录接收、camera-ready、现场展示及 student scholar/volunteer 事项。当前 repository 没有足以确认 CRC 上传、poster/oral 指派、注册、资助、参会人或志愿者安排的记录。具体时间线及来源线索保留在 原记忆 §5.6、§9 (Git `02f1b86:codex/PROJECT_MEMORY.md`)。接手先核对正式通知及实际稿件，研究与参会决定由用户处理。

## 固定多项式分量与网络内保留 · 开发前记录

方案 6.2 待执行。上一轮的正弦交互主要在起点就没有传入，平方和乘积还可能在训练中丢失。分量监督能否带来稳定增益、短期保护能否持续至末轮、增加宽度能否改善四阶和六阶传递均为假设。

## 方案 6.2 的研究停留点

本轮开发和正式实验都已完成，替代开发前的待执行状态。尚未解决的是正确变量对已分配到第一层时，随机特征为何只能传入很小的高阶幅度，以及联合训练为何在一部分真配对贡献上升的同时引入更大的未覆盖误差。20 节点的大样本正弦交互平均断路率为零，末轮总体分数仍为负。64 节点小样本和大样本平方则有大量路径关闭。单一断路、方差或容量解释不足。短期严格冻结已验证，不能据此推断长期保留。没有授权新增深度、永久教师分支、KL 或先验调整、节点恢复和额外时程搜索。

## 持续多项式辅助学习后的问题

本轮授权的持续输入已完成，取代上一节关于该分支尚未授权的状态。在指定四个环境中，完整网络的确可以保留困难非线性并极少开启隐藏节点。辅助网络 2,000 步时第二层全关比例为 94.18% 至 99.06%，仅在读出中关闭直连，四环境平均 R² 均近零。预测严重依赖输出层直连。不能据此判断训练时隐藏通路没有作用，或删除直连后重训会有相同结果。开启少也没有带来训练成本降低。

总体平均 R² 尚未稳定超过直接教师。复杂分量的局部微小改进能否跨设计重复，教师较弱时能否通过原始输入纠错，以及隐藏表征在这种情况下能否保持有意义的稀疏性，仍待讨论。数据依赖教师的不确定性、输入与多项式支持是否共享门控、如何评价全模型变量选择均未解决。未开展新门控、其他预算或额外机制实验，后续由研究者和 Chat 决定。
