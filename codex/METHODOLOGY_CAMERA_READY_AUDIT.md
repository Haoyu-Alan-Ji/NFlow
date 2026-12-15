# AAAI camera-ready · Method 理论承诺核对

作者已确认**幅度 U → 激活 V → 阈值 τ**，引言、贡献列表、图 1 和正式实验一致。Method 中式 (4) 仍先更新激活，式后文字先写阈值。另一处在负 ELBO 下方，平滑系数公式把幅度和激活都写成了 V。

核对对象为[清理稿](../papers/aaai/main.tex)及附件 `camera_ready.html` 中的评审、rebuttal 和最终承诺。附件标题为《AAAI-27 — Consolidated Review Concerns》，本地未见另一份 `camera_ready(1).html`。下文 L 指清理稿行号，H 指 HTML 小节。Method 的原贴稿行号等于清理稿行号加 79。

~~~text
Methodology modified: NO
Methodology diff: EMPTY
Protected Methodology occurrence: LVR-DSS
~~~

从 `\section{Method}` 到 `\section{Experiments}` 前一个字节全部受保护，含表 1、颜色、脚注、旧注释和空行。原稿 L211–594，清理稿 L132–515。前后均为 23,676 字节，SHA-256 均为 `10a9b2472e5baab5bd8234a91f32dfb5db04ed8ff0427be86998cc5d13991ea6`。三处旧称在 L267、304、482，原稿 L346、383、561。

## 19 项核对

**Complete 2 · Partial 10 · Missing 5 · Not verifiable 2**。Missing 指当前主稿缺少相应内容。H1.3 明确把逐步推导和伪代码放在 Supplement，这两项因未提供本版 Supplement 单列为 Not verifiable。仓库的[附表 A1、A2](../results/ratflow/unified_formal/APPENDIX_SUPPLEMENT.md)只有实验表格。

| Commitment | Status | Evidence | Comment |
|---|---|---|---|
| 1. DSS prior representation | Partial | H1.1，njUM、AI Review。L144–162，式 (1)–(2) | 已给出混合先验、连续潜变量和共享随机阈值对平均稀疏度的作用。未说明什么条件保证非零分量具有连续、非退化的分布。连续 U 经任意 slab 映射未必仍连续。 |
| 2. Exact-zero condition | Complete | H1.1。L160 红字，L172、183 | 每个 τ 下激活零集都有正概率。这里只核对零点质量存在。该条件本身不能保证活跃概率为正，或所有零都只来自激活。 |
| 3. Conditional inclusion probability | Partial | H1.1，AI Review。L148、174、187、220、507–513 | 例子给出 Φ(−τ) 或 1−Φ(τ)，未明确写成给定随机 τ 的纳入概率。一般定义未说明何时非零事件等价于 Vⱼ > τ，末尾 PIP 直接使用这一判据。 |
| 4. Example 1 | Complete | H1.1，给 njUM 的回复。L144–148、168–174 | 指示激活、λU、标准正态潜变量、正态 slab 方差 λ² 和 W₀ 的均匀先验均已给出。条件记号见第 3 项。 |
| 5. Example 2 induced slab | Partial | H1.1，njUM。L177–187，含脚注和 Appendix A.2 指引 | 主句已限于 k=1 的 Laplace 型尾部，允许次指数因子。正文主指数项为 $-\lvert\beta\rvert/\lambda$，脚注旧式及回复用 $-\lambda\lvert\beta\rvert$。缺少 A.2，无法核对推导及参数换算。 |
| 6. Example 3 group slab | Partial | H1.1，UEzF、njUM。L189–220 | 已补共享组激活的 max。文字说近似，正比式仍描述整条 group-LASSO 密度，未限定为径向尾部，未交代组维度因子。λℓ、λⱼ、λ 混用。 |
| 7. Posterior pushforward | Partial | H1.1，AI Review。L236–254、488–495、507–513 | L248 有系数集合的原像积分，L250 区分潜后验。L236 仍称 change-of-variables。L245、247 的积分域写作系数集合及 ℝᵖ，潜变量却有 2p+1 维。零点质量如何聚集未明说，近似抽样与真实后验也有混写。 |
| 8. Smooth vs exact activation | Partial | H1.2，njUM、AI Review。L257–267、469–495 | 已说明训练用平滑函数，L495 抽样用精确 A。L484 仍用带波浪号的激活和未加帽的 Z_U。未说明有限平滑水平下的优化目标和最终精确后验之间的差异。 |
| 9. Prior-CDF comparison | Missing | H1.2，给 njUM 的回复。L257–267、475–485 | 主稿没有 λ=1、δ=10⁻ʲ、j=1,…,4 的先验 CDF 的 L² 距离比较。回复给出的两例近似值分别是 $2.0\times10^{-(j+1)}$ 和 $6.8\times10^{-(j+2)}$。 |
| 10. Smoothing error bound | Missing | H1.2。L267、475–485 | 未给出回复中的 Dδ ≤ Cδ 及两例常数 0.202、0.068。该界针对先验 CDF 距离，不能直接当作后验或 VI 误差界。 |
| 11. Smoothing convergence derivation | Missing | H1.2。L262–267、475–485 | 正文只要求激活收敛并列出优化日程，未见推导或适用条件。L263 的 sigmoid 在 v=τ 时恒为 1/2，严格指示门在此为 0，须区分逐点与几乎处处。补充证明未核实。 |
| 12. Negative ELBO notation | Partial | H1.3，UEzF Q1。L272–284、435–472 | 期望和 MC 式已有基分布、负 log-Jacobian、变换后似然与先验。L469 却用 Sλ(V) 代替式 (2) 及 L495 的 Sλ(U)。L484 的变量、逐元素乘积符号也不统一。 |
| 13. Step-by-step ELBO derivation | Not verifiable | H1.3，UEzF。L252–254、276–284、435–465 | 主稿给出 KL、流密度、最终目标及 MC 和式。回复称 Supplement 已补齐中间步骤，本次没有对应文件可核。 |
| 14. RAT-Flow pseudocode | Not verifiable | H1.3，UEzF。L477–495 | 主稿有分阶段优化描述和抽样公式。无法从这些段落确认 Supplement 是否包含完整算法及伪代码。 |
| 15. Coupling order | Partial | H1.3，AI Review、t9vG。L91–93、123、290–304，[图 1](../papers/aaai/Figures/intro_joint.pdf) | 引言、贡献列表和图 1 符合正式实现。式 (4) 保留了回复的次序，L304 又从阈值开始。详见下文。 |
| 16. Why flow / Gaussian motivation | Partial | H1.4、2.4，t9vG。L74–80、307–330、519–526、723，[图 2](../figures/ratflow/joint.pdf) | 已讨论因子化限制，图 2 已用 Gaussian 和 Poisson 二维等高线比较 RAT-Flow 和 MCMC。缺少单个全协方差 Gaussian 的局限。图注只有字符 1。L326 的潜变量因子化与 L723 的 Bernoulli MFVB-DSS 也应分清。 |
| 17. Fallah–Rozell (2022) | Missing | H1.5，AI Review 及回复。全文姓名、引文键和 L78–93、287、784–794 | 主稿未找到可识别引用，也未比较已有连续阈值构造。不能据此断言外部文献库没有该条目。 |
| 18. Davies et al. (2025) | Missing | H1.5，AI Review 及回复。全文同上 | 未找到可识别引用，也未比较跨维变分推断及其变量选择应用。 |
| 19. Novelty positioning | Partial | H1.5，njUM、作者声明。L87–93、119–123、304、784–794 | 共享阈值层级和角色耦合两点均已出现。尚未分别与先前的阈值化、跨维 flow 方法划清贡献边界。 |

## 耦合次序与正式实现

- **幅度 U → 激活 V → 阈值 τ**。引言 L91–93、贡献列表 L123、图 1 三个更新框与正式模拟的前向变换一致。图注 L99–104 没有指定次序。
- **激活 V → 幅度 U → 阈值 τ**。H1.3 给 t9vG 的回复和式 (4) L297–302 一致。复合式从右向左读，L299 和 L301 最右侧都是激活变换。
- **先阈值，后 V 和 U**。式 (4) 后的 L304 这样描述，未明确 V、U 两者之间的顺序。

沿[正式入口](../test/AAAI/unified_formal/vi.py#L111)核对[拟合代码](../test/AAAI/unified_formal/flow_fit.py#L23)和[冻结协议](../test/AAAI/unified_formal/protocol.json#L744)。入口、拟合代码和归档模型的 SHA-256 均与协议一致。协议 L744 对应的归档 `AAAI27_rebuttal_verified/Python/model.py` 在 L197–207、255–258、316–321 按 `s, u, t` 依次更新。L382–389 的 `s * I(u > t)` 确认 s 是文中 U，u 是文中 V，t 是阈值。

训练描述也有差异。L477–485 写递减平滑日程，正式九组模拟的 [fit.py](../test/AAAI/unified_formal/flow_fit.py#L66) L66、137–145 在各设置内使用固定训练温度，L109、213 使用精确指示解码。代码中温度参数对应文中 δ，文中 τ 是共享潜阈值。

## 其他原文问题，仅记录

- **式号**。L282 的 `eq:semantic_flow_density` 位于 `equation*`。编译所得 `.aux` 将其记为 2，L437 实际印成 (2)，与潜变量表示式重号。编译器没有发出 undefined reference 警告。
- **符号**。H3.8 承诺用 W₀ 和 w₀ 区分随机变量与取值。L148、174、187、195、220 混用 W₀ 和希腊字母 ω₀。L161 仍是 Sτ。L292 阈值缩放用 h_V，L294 列出 h_τ 却重复 θ_A。L314–320 的协方差式用 V，L323 的解释换成 U。
- **组扩展与推导**。H3.7 要求先介绍基本算法。现有组扩展 L189–220 在变分方法 L234 之前。H1.1 回复的组尾式分母使用 τ，而稿中 τ 为可取负值的随机阈值。回复与正文的尺度需结合原始推导核实。
- **可见的修改痕迹**。L165 有 `detailed detailed`，L186 有 `For a This`，L187 的 `Original statement` 是可见脚注。L288 有 `Each each` 和 `impute vector`，L484 有 `with where`。这些内容、所有颜色和注释均保留。
