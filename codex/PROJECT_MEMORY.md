# Project Memory

**Project:** Normalizing Flow — Bayesian Variable Selection and Structural Sparsity  
**迁移快照日期：** 2026-12-02  
**用途：** 供个人 ChatGPT Pro Workspace 的科研讨论和 Codex 的 Repository reconciliation 使用。不是论文、完整聊天备份、最新代码的替代品或可直接发表的最终结论。  
**项目合作背景：** University of Minnesota Biostatistics，Steffen Ventz 方向的 Bayesian methodology / sparse learning 研究。  
**最重要的近期状态：** RAT-Flow 已获 AAAI-27 Main Technical Track 接收，进入 camera-ready 和参会准备；DSS-LVR Flow 已投稿 ICLR 2027，已取得实质性审稿意见，正在发展更一般的结构先验及神经网络表达。不能将 ICLR 投稿或审稿状态写为已接收。

### 阅读和证据约定

- **[确认]** 用户明确陈述、明确决策，或有接收通知等直接文档支持。
- **[稿件]** 论文或方法草稿中已有的公式、描述和报告结果；不自动意味着最终发表版本、理论证明完成或代码一致。
- **[实验]** 已有数值或结果报告；本次迁移不重新运行实验，原始 CSV/draws、统计估计和硬件需由 Codex 核验。
- **[历史]** 有影响的旧方法、代码或实验版本；可能已被更新。
- **[建议/开放]** 之前 AI 提出的解释、可继续的数学思想、或本文件为延续研究提出的待检验推导；不得误读为用户已决定或已有验证。
- **[待核验]** 资料不完整、版本冲突、未见最后执行状态、或仅从摘要恢复。具体出处见 §9。文件引用采用原文件名、日期和章节，而非旧 Workspace 内不可迁移的检索编号。

在新 Workspace 中：Chat 用于开放性数学探索、统计学推理和实验解释；Codex 用于代码修改、运行、测试；Git 保存经过核验的当前事实。不得因为本文件中有某个历史配置便重跑全部实验、覆盖旧输出或认定它等于 HEAD。

## 1. Project Overview

### 1.1 研究背景与问题

起点是离散 spike-and-slab（DSS）先验下的 Bayesian variable selection。DSS 的零点原子具有明确的统计解释，能够表达一个效应真实不进入模型的后验概率；非零 slab 保留参数的不确定性。标准 MCMC 在组合模型空间中探索成本较高，而简单 VB/mean-field 往往无法充分表达多参数依赖、连续 slab 的形状及结构后验不确定性。传统连续稀疏先验或将门控与收缩耦合得过强的做法，容易出现过度收缩和丢失真实信号的问题。用户最初不是为了构造更复杂的神经网络，而是为了寻找一种能兼顾可靠稀疏、MCMC 级别的后验表达力和计算效率的统计表示及推断方式。

核心数学问题是：如何将含离散原子的目标分布表示为连续潜变量上的概率模型，并利用可微、可逆、可计算密度的 transport 学习潜变量的联合后验，同时在推回原参数空间时保留 exact zeros？进一步，能否把同一构造推广到具有不同结构语义的参数集合，而不是每一种稀疏任务都重新设计先验、后验和推断算法？

### 1.2 当前两条论文主线

| 主线 | 研究对象 | 主要贡献 | 截至快照 |
|---|---|---|---|
| RAT-Flow: Role-Aware Threshold Flow: Flow-Based Variational Inference for Bayesian Variable Selection | 回归及一般预测模型的参数选择 | LVR-DSS、局部 slab/activation 与共享阈值、三角色 affine coupling、后验恢复与变量选择 | AAAI-27 接收；rebuttal 扩展实验和 CRC 尚需整理、核验 |
| DSS-LVR Flow: A Unified Method for Structural Sparsity in Bayesian Neural Networks | 非线性 BNN，predictor/unit/induced edge/path | group-structured LVR、exact-zero activation、role-aware IAF、结构与函数联合推断 | ICLR 2027 投稿版本及审稿意见已恢复；11 月方法、代码有进一步修订，最终投稿/修订状态待核验 |

名称在历史聊天中有 LaST-Flow、LAST、semantic flow、RAT-Flow、DSS-LVR、LVR-DSS 等。不要将所有名称视为同一个最终架构：AAAI 的 role-specific coupling 和 BNN 的 role-aware IAF 有共同思想但不是相同 transport。AAAI 论文称 latent representation 为 LVR-DSS，BNN 论文常用 DSS-LVR。早期 `s,u,t` 与论文 `U,V,τ` 的角色需映射，而非按字母机械对应。

### 1.3 长期研究定位

[确认/项目记忆] 从标量 variable selection 发展到模型结构的 selection。将统计学的 spike-and-slab semantics 抽象为任意可定义的结构组，研究结构后验、依赖关系及复杂模型中的不确定性，而非仅为部署压缩参数。用户曾探索 Transformer 的 attention projection、Q/K/V、context edge 及时间 context；纵向数据可视为带时间结构的 context，但这些是长期研究方向，不是已经由本文实验验证的贡献。当前仍应以可解释的数学构造、后验保真性、实际稀疏学习为中心。

## 2. Research Evolution

### 阶段 A：Normalizing flow 基础与 DSS 的连续化

[历史] 项目基础文献为 Rezende & Mohamed (2015), *Variational Inference with Normalizing Flows*，以及 Dinh et al. (2017), *Density Estimation Using Real NVP*。前者给出从简单 base 经一系列双射构造灵活变分后验和 ELBO 的一般形式；后者的 affine coupling 通过三角 Jacobian 保证可计算密度和可逆性。直接将普通连续 NF 用于含零点原子的 β 存在测度问题：一个在连续空间上非退化的可逆流不产生正概率的点质量。因此，应把 NF 放在连续 augmented latent space，而不是要求流直接生成离散–连续混合系数分布。

[历史] 早期采用分离 slab 与 activation 的形式，例如 $\beta_j=H_\lambda(V_j)G_t(U_j)$，之后强调语义表示 $\beta_j=s_j\mathbb I(u_j>t)$。共同思想是区分“是否存在”和“存在时多大”，并用共享阈值允许数据学习总体稀疏率。字母在旧稿中互换过，不应按字母判断语义。早期 latent ε、double layer 与 semantic 结构是用户特别希望突出的方法创新。随着推导成熟，形成正式 LVR-DSS 的参数化和在 augmented posterior 上做 VI 的表述。

### 阶段 B：LaST/semantic transport、后验恢复与选择的不同训练目标（约 2026 年 5–6 月）

[历史] 从只考察 PIP/选择正确性转向以 MCMC 为参照的 posterior recovery。用户明确要求使用 KL 散度等真正分布指标，不满足于把多项误差拼成主观 score。曾比较同一训练路径上 recovery checkpoint 与 selection checkpoint，以及先学连续表示、再处理结构边界的 double-flow/semantic transport 设计。历史 AI 草案曾写 $(s,h)=T_Q(\epsilon_Q)$、$(u,t)=T_G(\epsilon_G;h)$，$\beta_\delta=s\odot\operatorname{sigmoid}((u-t)/\delta)$；另有 $z_0\to\epsilon\to(s,u,t)\to\beta$ 的表达。不要把这一具体双层分解或双 checkpoint 宣称为最终 AAAI 算法；保留其思想来源：posterior expressiveness、角色依赖、阈值功能量与全局密度拟合并非同一目标。

[历史/解释] checkpoint 差异曾被解释为 transport 训练路径、ELBO 对全局密度的目标和对 $u_j=t$ 边界处 inclusion functional 的敏感性不同；log-Jacobian 与尺度变形也可能改变局部质量。该解释是研究假设，未见普适定理。最终 AAAI 叙述转向 role-aware transport 与 continuation 的明确统计目标；不应将早期 checkpoint heuristic 当成必需步骤重新引入。

### 阶段 C：正式 RAT-Flow 与 AAAI 实验（2026 年 6–7 月，NF20–NF24 等）

[稿件] 最终形成三角色局部 activation $V$、slab $U$、global threshold $\tau$。按角色分块循环 affine coupling，而非固定奇偶/索引 mask；同时比较 MFVB、generic affine coupling、thinner partition，控制其他条件，分辨角色结构与 conditioner capacity 的贡献。使用硬 DSS 的 MCMC 对照，主要评价 active posterior SKL、inactive JS、PIP recovery、AUROC/AUPRC 和时间；真实 active/inactive 由 DGP 定义。

[确认] 2026 年 7 月完成主要 AAAI 写作及代码/数据补充材料的准备。原始设计在五种 Gaussian 线性模拟环境中各 100 replicates。历史稿件结果显示 RAT-Flow 在总体 accuracy–runtime tradeoff 上有优势，但并非所有单项指标均最佳。该阶段奠定后来分组与神经网络的统计基础。完整基准与 rebuttal 修正见 §5.5；不要引用后来已被 reviewer 指出的原始 7.3 倍速度比较而不附说明。

### 阶段 D：从标量到 group-structured BNN/Transformer（2026 年 6–9 月）

[确认/历史] 标量 DSS 的 gate 不必一对一对应参数，可共享给一个 predictor 的入模相关权重、一个 hidden unit 或其他结构对象；通过组的交叠可以表达多种结构同时存在时的有效连接。早期 shallow residual block/一维 ReLU 解析表达把网络当作 piecewise-linear basis 的组合，说明 unit sparsity 可解释为 nonlinear component availability；预测变量与 unit 是不同层次的对象。讨论曾将 $z_0(x)=Ex+e$、$h_j(x)=\operatorname{ReLU}(W_{1,j:}Ex+W_{1,j:}e+b_{1j})$、$f(x)=W_{\rm out}[z_0(x)+W_2h(x)+b_2]+b_{\rm out}$ 展开为线性部分和 ReLU hinge 的和。此推导是历史结构探索，不等于当前 MLP 实现。

[历史] unit gate 施加于输入端、输出端并使用 ReLU 正齐次性时，hard indicator 的平方等于其自身。由此得出一个 unit 对应一个 primitive state；应先处理硬模型等价表达，再选择单次连续 relaxation，不要在每个位置各自套 ReQU 造成不必要的多次收缩。曾完成 `mlp_group_selection` 比较，用户报告 embedding induced 有明显优势；shallow 的 MCMC function recovery 可作为参照，深 MLP 的 MCMC 形状/混合可能不可靠。当前设计更强调 primitive predictor/unit gates 与诱导 edge/path，而非为每条 edge 引入独立状态。长远拓展方向包含 Transformer projections 与 context，但没有在已恢复的最新实验中得到证实。

### 阶段 E：IAF、MLP 优化与 ICLR 投稿（2026 年 9 月，NF27–NF30）

[稿件] 改用 masked autoregressive affine flow（IAF）以高效处理大的神经网络潜空间。在一个 IAF 层中，从已知输入一次 masked network evaluation 得到所有坐标的 affine 参数，forward sampling 可并行；用角色循环排序恢复三类变量之间多方向的信息传递。与原始三块 sequential coupling 不同，IAF 每层用 coordinate-level triangular dependency。exact-zero bounded gates 用于梯度优化，并由 $V>\tau$ 定义 inclusion。遇到深 MLP 突然塌缩后，将潜变量初始化、forward scaling、warmup 与门控先验分别诊断，不再把失败简单归因于 flow 容量。

[确认/稿件] 9 月 26 日前后完成 ICLR 主实验稿及投稿，最后采用 20 replicates 的 nonlinear experiments。Baseline 具有较好 selection/compression，但 low-SNR 与 p=4000 出现严重退化。投稿稿中存在大量未填写的 appendix；11 月 reviewer 明确指出这一缺陷。此后不应将 draft 中的空 Appendix 当作已有理论或实验文档。

### 阶段 F：十至十一月的两条独立修订线

[确认/稿件] AAAI 收到五份官方评审及 AI review。重要改变包括真正的传统 MFVB-DSS 基线、joint posterior pairwise SKL、相关设计、非 Gaussian/真实数据、depth 与训练预算、runtime 公平比较等。10 月 31 日草稿有明确新增结果；12 月 1–2 日已确认 AAAI 接收。详见 §5.5–5.6。

[稿件] ICLR 方向在 10 月稿之后继续修订：11 月 3–6 日方法稿讨论可重叠分组、多个共享 threshold、joint slab prior、outgoing gate 等，11 月 5 日代码快照也包含 predictor/unit 两阈值、fan-in scale initialization、normalized-ReQU/smooth step。11 月取得三份评分均为 1 的 ICLR 评审，问题包括未完成 appendix、弱信号和高维 collapse、基线可比性、smoothing target 与缺少消融及真实数据。此后仍需研究与论文修订，不能将 AAAI 的成功直接外推为 BNN 已解决。

## 3. Established Research Foundation

### 3.1 LVR-DSS：离散–连续概率模型的连续潜表示

[稿件/数学结构] 对标量参数 $\beta_j$，设 $U_j$ 为连续 slab 坐标，$V_j$ 为 activation 坐标，$\tau$ 为随机共享阈值：

$$\beta_j=S_\lambda(U_j)A_\tau(V_j),\qquad A_\tau(V_j)=\mathbb I(V_j>\tau).$$

$U,V,\tau$ 具有连续先验。常用示例为相互独立的标准 Gaussian，$S_\lambda(u)=\lambda u$。当 slab 在 0 无原子且与 activation/threshold 独立时，给定 $\tau=t$，

$$\mathcal L(\beta_j\mid\tau=t)=F_V(t)\delta_0+[1-F_V(t)]\Pi_S,\qquad \omega(t)=1-F_V(t).$$

若 $V_j$ iid 且独立于阈值，则结构 states 在给定阈值时独立 Bernoulli；积分掉阈值可得到非独立的结构先验。对于 continuous strictly monotone CDF，若 $\tau\sim F_V$，则 $1-F_V(\tau)\sim\mathrm{Uniform}(0,1)$；更一般可选 $\tau=F_V^{-1}(1-\omega)$ 使 inclusion rate 服从目标 hyperprior。这是概率积分变换的数学结论，**不等于** 当前代码已实现所有 hyperprior；若 $U,V,\tau$ 不独立或 activation 不是 hard indicator，必须重新说明 slab conditional distribution 和等价条件。

[数学结构] 任意可接受的 likelihood $L(\beta;\mathcal D)$ 下，令 $\xi=(U,V,\tau)$、$g(\xi)=\beta$。Augmented posterior

$$\pi(\xi\mid\mathcal D)\propto L(g(\xi);\mathcal D)\,\pi_0(\xi),\qquad P(\beta\in B\mid\mathcal D)=\int_{g^{-1}(B)}\pi(d\xi\mid\mathcal D).$$

使用 pushforward measure（一般不是在 β 上的可逆密度换元）。从拟合的连续 latent posterior 采样，再通过非双射 $g$ 得到含 exact zeros 的系数后验。一般模型预测 $p(y\mid x,\mathcal D)=\int p(y\mid x,g(\xi))\pi(d\xi\mid\mathcal D)$。PIP 是 $P(V_j>\tau\mid\mathcal D)$，Monte Carlo estimate 为 $R^{-1}\sum_r\mathbb I(V_j^{(r)}>\tau^{(r)})$。若有重叠 groups，primitive group PIP 与某参数非零事件需要区别。

[稿件/开放] AAAI 也讨论 $A_\tau(v)=(v-\tau)_+$ 和 $S_\lambda(u)=\lambda\operatorname{sign}(u)|u|^k$ 等 slab/activation 组合，试图更灵活地控制非零尾部。该 active distribution 是随机正 margin 与 slab 变换的乘积，并非自动等于某个标准 Laplace/group Lasso 分布；稿件曾用近似语句，rebuttal/CRC 应严格说明 tail、条件分布及尺度参数。特别不能把给定 $\tau$ 的 inclusion probability 写成已积分掉随机阈值的无条件概率。详见 §5.5。

### 3.2 RAT-Flow 的 transport 与 ELBO

[稿件] 记 $Z=(Z_V,Z_U,Z_\tau)\in\mathbb R^{2p+1}$，base 为可训练 diagonal Gaussian $q_0=N(\mu,\operatorname{diag}\sigma^2)$。三角色更新（下式使用 generic log-scale $a$ 与 shift $b$，避免同原论文参数名混淆）：

$$T^A(Z)=(Z_V\odot e^{a_V(Z_U,Z_\tau)}+b_V(Z_U,Z_\tau),Z_U,Z_\tau),$$
$$T^S(Z)=(Z_V,Z_U\odot e^{a_U(Z_V,Z_\tau)}+b_U(Z_V,Z_\tau),Z_\tau),$$
$$T^\tau(Z)=(Z_V,Z_U,Z_\tau e^{a_\tau(Z_V,Z_U)}+b_\tau(Z_V,Z_U)).$$

$$T_\psi=(T_K^\tau\circ T_K^S\circ T_K^A)\circ\cdots\circ(T_1^\tau\circ T_1^S\circ T_1^A).$$

每个 block 保持 conditioner 不变，故 Jacobian 三角，log determinant 是变换坐标的 log scale 之和。训练空间 $\xi=T_\psi(Z_0)$，$\log q_\psi(\xi)=\log q_0(Z_0)-\log|\det J_{T_\psi}(Z_0)|$。ELBO

$$\mathcal L(\psi)=E_{q_\psi}\big[\log L(g(\xi);\mathcal D)+\log\pi_0(\xi)-\log q_\psi(\xi)\big].$$

[稿件] 原 AAAI 用平滑 gate $\widetilde A_\tau^{(\delta)}$ 在训练中替代 hard indicator 或 ReLU，优化由大至小的 $\delta_1>\cdots>\delta_L>0$，各阶段以上一阶段估计初始化；最终用原门控解码以保留 DSS 解释。对 hard indicator 的历史 surrogate 是 $\sigma((v-\tau)/\delta)$；对 ReLU 曾用 $(v-\tau)_+^{1+\delta}$。注意训练目标有限 $\delta$ 时确实是 surrogate likelihood，不能仅因最后做 hard mapping 就宣称是 exact posterior。此点是审稿重要问题，见 §5.5。

[数学结构] 令 margin $M_j=V_j-\tau$，对于 $j\ne k$，

$$\operatorname{Cov}(M_j,M_k)=\operatorname{Cov}(V_j,V_k)-\operatorname{Cov}(V_j,\tau)-\operatorname{Cov}(V_k,\tau)+\operatorname{Var}(\tau).$$

传统 latent-space mean-field 若把所有坐标独立，则上式只剩 $\operatorname{Var}(\tau)$。共享阈值在 mean-field 中并非完全没有结构依赖，但依赖形式受限制；flow 学习其他交叉项。margin covariance 不直接等于 inclusion covariance，也不证明任何特定架构必然恢复真实依赖。理论价值在于允许而非强制这些依赖。真正 conventional MFVB-DSS 是另一基线，不等于去掉 flow 的 latent Gaussian（见 rebuttal）。

### 3.3 分组及多阈值的统一表达（11 月更新）

[稿件，2026-11-03/05/06] 对 $J$ 个标量参数、$G$ 个可交叠结构组 $\mathcal G_k\subseteq\{1,\ldots,J\}$、$R_\tau$ 个阈值，设 $r_k\in\{1,\ldots,R_\tau\}$ 指定组 $k$ 共享的阈值：

$$\Theta_j=S_{\lambda_j}(U_j)\prod_{k:\,j\in\mathcal G_k}A(V_k-\tau_{r_k}),\quad \xi=(U,V,\tau)\in\mathbb R^{J+G+R_\tau},$$

$$\Pi_0=\Pi_U\otimes\Pi_V\otimes\Pi_\tau.$$

不属于任何组的参数使用空积 1，可作为 ungated slab。若同一组涵盖多维 slab，增加 slab 维数并不增加该组的 primitive structural decision。单例 group 恢复 elementwise selection，重叠组用于组合多个结构条件。$Z_k=\mathbb I(V_k>\tau_{r_k})$。当有交叠时，$Z_k=1$ 并不保证 $\boldsymbol\Theta_{\mathcal G_k}\ne\mathbf 0$，因为其他组也可能关闭全部成员；group prior 的非零混合质量 $p_k=P(\boldsymbol\Theta_{\mathcal G_k}\ne\mathbf 0)$ 不应机械等同 $P(Z_k=1)$。

[数学结构] 在 $V_k$ 彼此独立且与阈值独立的先验假设下，$q_k(t)=1-F_k(t)$，

$$Z_k\mid\tau=\mathbf t\sim\operatorname{Bernoulli}\{q_k(t_{r_k})\},$$
$$\operatorname{Cov}(Z_k,Z_\ell)=\operatorname{Cov}_{\Pi_\tau}\{q_k(\tau_{r_k}),q_\ell(\tau_{r_\ell})\},\quad k\ne\ell.$$

同阈值的 $q_k,q_\ell$ 同为非增函数，因此非负 prior dependence；独立阈值且无其它 dependence 时，相应 primitive states 独立。注意：这是 prior 结论，后验受 likelihood 作用不保证非负。若 $\Pi_V$ 本身相关，条件独立公式也要重新推导。

[稿件/开放] 最新草稿允许 $\Pi_U$ 在坐标内相关，例如 Bayesian group Lasso slab 的连续尺度混合：

$$B_{\mathcal B}\mid s\sim N(0,sI_d),\quad s\sim\operatorname{Gamma}((d+1)/2,\lambda_{\mathcal B}^2/2)$$

（shape-rate），边际密度正比 $\exp(-\lambda_{\mathcal B}\|B_{\mathcal B}\|_2)$。共享尺度可以诱导幅度依赖而不一定具有非零线性协方差。该连续先验本身无点质量，应与 DSS gate 的 exact exclusion 区分。这是 11 月理论稿的灵活 slab 示例，不是已证实采用或已验证的当前代码。11 月代码快照的 `log_prior` 仍为全部 augmented coordinates 的 $N(0,I)$。

### 3.4 结构激活函数：硬模型、exact-zero smooth maps 与 surrogate

[稿件] 11 月草稿的理想 exact-zero map 条件为 $A(m)=0$ 对 $m\le0$、$0<A(m)\le1$ 对 $m>0$、$A\in C^1$，优先单调。定义 margin $m=V_k-\tau_{r_k}$。两种核心构造：

$$A_\delta^S(m)=\begin{cases}0&m\le0,\\\frac{e^{-\delta/m}}{e^{-\delta/m}+e^{-\delta/(\delta-m)}}&0<m<\delta,\\1&m\ge\delta.\end{cases}$$

$$A_\rho^{NR}(m)=\frac{(m_+)^2}{\rho^2+(m_+)^2},\quad m_+=\max(m,0),\quad\rho>0.$$

Smooth step 有严格 zero/one 区间，过渡宽度 $\delta$ 可控；normalized-ReQU 为 bounded、$C^1$ 且正 margin 上严格正，但任意有限 margin 小于 1。二者避免无限放大 slab；激活后仍可能衰减幅度。与原 sigmoid 不同，这些 map 在优化时就可产生 exact zeros。二者具有相同的 hard support event $m>0$，但不同的非零幅度分布和 likelihood，**不等价于同一个 posterior**。如果把 smooth gate 作为 prior 构造本身，应定义 $\pi_A$；如果作为 hard target 的 surrogate，应分别定义 $\pi_\delta$ 和 $\pi_H$ 并控制偏差。11 月稿中这两种解释仍并存，未见最终统一结论。

[确认/历史] 用户早先澄清 ReLU 正齐次性的用法：同一个 hard unit state $I_j$ 若同时乘在 incoming/bias 和 outgoing 位置，$I_j W_{2j}\operatorname{ReLU}(I_j(W_{1,j:}x+b_j))=I_j^2 W_{2j}\operatorname{ReLU}(W_{1,j:}x+b_j)=I_j W_{2j}\operatorname{ReLU}(W_{1,j:}x+b_j)$。先将硬模型化简为一个 $I_j$，再对这一个门控进行 relaxation。绝不能把两个已经分别连续化的门控继续用 $A^2=A$，因为 soft activation 不具幂等性。历史上曾讨论 ReLU、ReQU、normalized-ReQU 与 warmup/epoch 的交叉比较，是否完整执行及最新结果待查。

### 3.5 BNN：primitive node state、参数表示和诱导拓扑

[稿件/代码] 最新的 outgoing convention 见 §5.4。给定 M hidden layers，$d_0=p,d_1,\ldots,d_M,d_{M+1}$，slab-only weights/bias 为 $W^{(m)},b^{(m)}$。为输入与隐藏节点定义 $a_{m,i}=A(V_{k(m,i)}-\tau_{r_{k(m,i)}})$，不参与 selection 的节点 gate 为 1，$D_m=\operatorname{diag}(a_{m,i})$：

$$h^{(0)}(x)=D_0 x,\qquad h^{(m)}(x)=D_m\phi(W^{(m)}h^{(m-1)}(x)+b^{(m)}),\quad m=1,\ldots,M,$$
$$f_\xi(x)=W^{(M+1)}h^{(M)}(x)+b^{(M+1)}.$$

Outgoing effective-weight representation 取 $\widetilde W^{(m)}=W^{(m)}D_{m-1}$、$\widetilde b^{(m)}=b^{(m)}$。定义未门控隐藏量 $L^{(m)}=\phi(\widetilde W^{(m)}L^{(m-1)}+b^{(m)})$，$L^{(0)}=x$，逐层有 $h^{(m)}=D_mL^{(m)}$，所以两种表达对每个 latent draw 的网络函数完全等价，不需要 ReLU 齐次性即可得到该 outgoing 等价。若改成 incoming gating（row 和 bias），ReLU 正齐次性对非负 gate 使 $\phi(D_m z)=D_m\phi(z)$，也可在相应条件下实现函数等价；但具体参数分布、非零权重的位置、bias 和 group semantics 不相同，且对非正齐次 activation 不自动成立。

[稿件] 结构拓扑用 primitive state $Z_{m,i}$（节点不参与 selection 则为 1）定义。Edge availability 和 complete path activity 为

$$Z_{\ell i}^{(m)}=Z_{m-1,i}Z_{m,\ell}\quad(1\le m\le M),\qquad Z_{o i}^{(M+1)}=Z_{M,i},\qquad Z_\pi=\prod_{m=0}^{M}Z_{m,i_m}.$$

这些事件无需额外 edge/path-specific latent variables；$P(Z_aZ_b=1\mid\mathcal D)$ 应在 joint draws 中计算，而不是简单相乘 marginal PIP。结构可用性不等同某具体 weight 非零：例如 outgoing convention 关闭 destination 的状态并不使 incoming effective weight 为零，却使该节点无法向后传播。不要混淆参数 sparsity、可用 edge sparsity 和 functionally reachable path sparsity。在全连接 MLP、所有 primitive 节点可独立计数的单个 hard draw 中，active path count 可由每层 active node count 的乘积得到（含相应输出数），无需显式枚举指数多的 paths；对于任意 edge mask、skip connection、attention 结构需要图上的 reachability/counting，而非照搬乘积式。

### 3.6 DSS-LVR Flow：role-aware IAF

[稿件] $z^{(0)}\sim q_0=N(\mu_0,\operatorname{diag}\sigma_0^2)$。每层按 permutation $g_\ell$ 自回归排序，

$$z_{g_{\ell j}}^{(\ell)}=z_{g_{\ell j}}^{(\ell-1)}\exp\{a_{\ell j}(z_{g_{\ell,1:j-1}}^{(\ell-1)})\}+b_{\ell j}(z_{g_{\ell,1:j-1}}^{(\ell-1)}).$$

MADE 一次前向计算全部 shift/log-scale；每层 Jacobian 三角，logdet 为 $\sum_j a_{\ell j}$。三个 role orders：$(U,V,\tau),(V,\tau,U),(\tau,U,V)$。在一个完整 cycle 中，每个 block 有机会排在最后，接收其他两类角色的信息；并不意味着每个坐标/每一层都与所有其他坐标双向依赖。与随机 permutation、reverse order、固定 order、identity latent mean-field 的比较是仍待充分验证的消融。

[数学结构] $\log q_\psi(\xi)=\log q_0(z^{(0)})-\sum_\ell\log|\det J_{T_\ell}|$，max ELBO with augmented prior。采样并行是 forward IAF 相对于逐个更新角色 coupling 的结构优势；inverse evaluation 可能 sequential，实际训练/内存复杂度还由 MADE 的输入输出大小、隐藏宽度和层数决定。不能只凭 logdet 线性复杂度就声称整个 IAF 计算量与维数线性。

### 3.7 后验和实验评价规范

[确认/稿件] MCMC 是在相同 likelihood/prior 下的外部 reference approximation，而非无条件精确真值。主要验证三类目标：

- Posterior fidelity：$d_{SKL}(P,Q)=\frac12[KL(P\|Q)+KL(Q\|P)]$；active marginals 的 SKL、inactive spike 的 JS（$M=(P+Q)/2$），pairwise joint SKL 和其他明确的依赖指标。若评价分布为 discrete–continuous mixture，需用与 atom 一致的测度/估计方法；不能将含原子的密度直接用普通 KDE 当作连续密度。若比较 conditional-active slab、Bernoulli JS 或 continuous slab norm，必须标明对象，与 full marginal 区分。原 AAAI 和 BNN 指标的对象及实现版本有差异（见 §5 和 §8）。
- Structural selection：PIP RMSE 相对于 MCMC；AUROC/AUPRC 相对于 truth；TPR/FPR、selected support、precision/FDP/F1、stability 等。PIP > 0.5 是一个选择规则，不是所有损失或结构目标的 Bayes 最优规则；在极不平衡问题中不要只报告 accuracy。BNN unit 不可唯一标号时，不宜直接按 label 比较 raw weights。
- Function recovery：用 posterior predictive/mean function 在 held-out X 上估计 noiseless signal 的 MSE 与 $R^2$（不同于有噪声 prediction error）；后续真实数据需增加 NLL、predictive uncertainty/coverage 与合适的外部预测指标。结构压缩与函数/支持恢复分别评价，$D_{param},D_{edge},D_\pi$ 分母为同一 dense architecture 的对应数量，需注明按 posterior draws 还是固定 selection mask 计算。
- Runtime：单链 vs 单次 VI、并行 vs 累计、wall time 与 core-hours 分开，注明设备、链数、threads、training 和 posterior sampling 时间；检查重复实验是否有公平一致的采样/优化预算与 diagnostics。不得把 MCMC 多链总时间与单个 VI 的 wall time 作为没有限定的加速比。

## 4. Current Research State

### 4.1 AAAI 主线（确定接收、出版工作尚未完成）

[确认] 用户在 2026-12-01 报告 AAAI 2027 接收，12 月 2 日存档接收信明确确认论文 *Role-Aware Threshold Flow: Flow-Based Variational Inference for Bayesian Variable Selection* 已被 AAAI-27 Main Technical Track 接收。不能再写仅 submitted；同时尚未确认已提交 CRC、最终出版或已现场展示。原稿基准和最新 rebuttal 的新增结果均有文件支持，但不是同一个实验协议。优先兑现 review response 中实际承诺并处理文稿的理论、实验、公平比较、引用及补充材料问题。CRC deadline 2026-12-14 AoE。

### 4.2 BNN 主线（科学工作仍在推进）

[稿件/实验] 已实现和报告 predictor-group、unit-group、feature+unit induced-edge 多种结构。9 月/10 月稿件报告浅层后验保真、MLP baseline/paired-product 函数与压缩结果，同时暴露 low-SNR、高维弱信息下几乎全关的失败。11 月审稿意见三位 reviewer 均给 clear rejection（评分 1），均指出 appendix 缺失，其中两份还具体讨论方法证据和 collapse。**未见最终 ICLR decision、正式 rebuttal 全文、withdrawal 或后续 venue 决策**；此状态不得由 reviewer rating 推定。

[稿件/代码] 11 月 3–6 日的新方法稿推进了 multi-threshold 与 overlapping groups、joint slab、node outgoing 统一语义。11 月 5 日代码版本是目前恢复的最晚可确认快照，支持两种 exact-zero gates、role-aware IAF、两类阈值、fan-in variational init；并非理论稿任意 $r_k$ 和 joint slab 的完整实现。Oct 25 PDF 和 Nov 5–6 draft 有 incoming/outgoing 定义分歧；保留而不是直接融合。

### 4.3 近期科学重点与风险

- 解决深层 MLP 对初始尺度、门控及 weak-information regime 的脆弱性，区分局部 optimization failure、真实 posterior 强收缩、先验不适配、variational bias 与 DGP 难度。
- 形成严格的 grouped DSS prior 与 posterior 推导；区分 hard indicator target、smooth-exact-zero model、surrogate ELBO 三个层次；证明或数值检验 smoothing sensitivity。
- 补齐 ICLR 稿缺失的 appendix、模型与 baseline 定义、ablation、不同 DGP、低 SNR/高维 baseline、真实数据与 calibration/NLL；不要以空网结果作为成功稀疏。
- AAAI 新实验的准确数字、样本数、raw draws、最终 rebuttal 和 camera-ready 整理需回 Repository 核验。

## 5. Ongoing Research Directions

本节按用户指定的 ongoing chats 组织科学问题。由于当前环境未能逐一打开这些完整聊天全文，标题与附件的对应关系为按内容/日期的合理映射，不表示已完整逐条读取。NF24-AAAI 的已固定成果贯穿 §2、§3、§5.5。

### 5.1 NF28-experiment1 — shallow BNN、posterior fidelity 与结构语义

#### Research Question

如何在 BNN 中先证明同一 grouped DSS latent representation 能进行 predictor-level selection、hidden-unit selection、正确的连续后验恢复，并与同一模型的 MCMC 对照？尤其是不能以 function fit 的良好单独替代 posterior fidelity。

#### Motivation

标量 RAT-Flow 的恢复已建立基准，但 BNN 参数对称性、hidden node 不可唯一标号、ReLU 伸缩等会影响 MCMC 与 VI 的比较。先以可诊断的 shallow 网络验证再逐步扩展更稳妥。用户 7 月就指出深 MLP 的 MCMC 不一定是适合的主实验 benchmark，而 shallow 可以保留。

#### Current Understanding

- [确认] `hidden_dims=(20,)` 时 predictor group 控制第一层一个输入的 20 个权重；即使深 MLP，predictor group 首先仍对应第一层 column，而不是给每个深层权重分别添加 predictor latent。
- [稿件] predictor magnitude 可以通过 incoming first-layer slab norm 或合适 effective-strength functional 描述；hidden units 可以用 incoming/outgoing contribution 等相对稳定的 functional，避免直接按任意 unit label 匹配。结构组应明确与 slab-only strength、effective strength、active indicator 的区别。
- [历史] 有对 `embedding induced` group design 的比较和 MCMC function shape 的分析，用户认为 induced 方法优势明显；未恢复完整 quantitative table，不能声称哪种配置或多大优势。历史名称 `stage1__stacked__edge_group__normalized_requ__h5x5` 仅用作代码定位。
- [确认] 同一个 primitive state 在数学硬模型中只定义一次；若 ReLU 正齐次性消除重复 gate，就在化简后的单个 state 上比较 relaxation。

#### Proposed Approaches

[历史/建议] 分离 predictor-group 和 unit-group 的控制实验，以同一个 matched likelihood/prior 和相同随机模拟数据对比 MCMC 与 flow；对 joint latent posterior 取与科学含义一致的 group-level 函数，后验恢复应包括 active slab strength 分布、inactive indicator JS、joint pair 和 PIP。MCMC 应做多链、R-hat/ESS、posterior predictive/function agreement 等诊断；shallow reference 保持足够小、可识别。若 MCMC 与 VI 使用不同 smooth/hard likelihood，则不应将其当作纯变分误差。

#### Latest Progress

[实验，Oct 25 ICLR PDF p.9；与 9 月 26 日稿一致] 20 个 matched simulation replicates，reference 为八条独立 Metropolis–Hastings chains，每链 50,000 iterations、10,000 warmup。Active SKL mean 0.203、median 0.200；Zero JS mean 0.0298。Figure 2 为 seed 569 的选定 active predictor slab-strength pair $x_1,x_4$，joint SKL 0.167，marginal SKL 0.062 和 0.090。图为 selected best example 而非总体随机样本；文中明确总体 aggregate divergences 才是主要证据。

[代码快照] 11 月 `bnn_mcmc(20261105-033751).py` 中 `run_bnn_mcmc()` 为 coordinate-wise elliptical slice sampling（N(0,I) latent prior），调用与 VI 相同 `model.log_likelihood`，默认 N=10000、burnin=2000、thin=1、S_max=100。该函数与上述论文 MH protocol 是不同 sampler/版本，不得混称。文件后部的 MH 和实际实验入口、链参数、对照是否一致需要核验。`bnn_metric(7).py` 包含 `bernoulli_js`、`kde_skl_1d`、`function_metrics` 等，支持评估 latent/slab/结构结果；需要检查实际 runner 使用何种 statistic、mask 和 gate。

#### Unresolved Issues

1. 浅层实验是否真正在严格相同的 gate/observation model/prior 下比较？保存的 MCMC draws 与论文中的 8×50,000 是否来自同一版本？
2. unit label switching 与尺度重参数化对 active SKL、joint pair 的影响；能否定义更自然的 group functionals？
3. 已报告的 mean/median、min active draw threshold、KDE 估计误差及诊断是否足够；原始 posterior samples/各 seed 散度尚未取得。
4. 单独的 unit/predictor benchmark 能否覆盖多个不同真实 nonlinear forms 和 weak-information regimes？

#### Research Continuation

先恢复论文 shallow benchmark 的实际 runner 与 outputs；保持原 seed、DGP、split、prior 不变，核验可复现性而不是立刻修改。若目标转向新 outgoing prior 或新 gate，另建匹配实验并清楚区分旧/新模型。将 group PIP、joint event、function recovery 等与 MCMC convergence 分别分析，以判断误差来自 posterior approximation 还是不可识别性或参考链未混合。

### 5.2 NF29-experiment2 — deep MLP、非线性函数与训练塌缩

#### Research Question

为什么 predictor/unit 的 shallow 测试表现正常，原先可以变量选择和 function recovery 的 MLP，却在更复杂 nonlinear simulation 中突然完全不工作？如何在不牺牲 DSS exact sparsity 的前提下，使深层结构学习稳定且适用于低信噪比、高维、interaction-heavy 数据？

#### Motivation

深 MLP 需要同时估计大量连续 slab、门控和阈值；即使局部 latent posterior 能用 flow 表达，初始化/结构 prior 与深度的组合仍可能使 likelihood gradient 失效。高维是此方法的核心应用，不能只在 easy regime 展示优秀 compression。

#### Current Understanding

[确认] 2026-09-20/21 用户报告 unit 和 predictor tests 正常，但 nonlinear MLP 突然失效。其历史 pilot 环境 `E:\positron\NFlow`、CPU，`results/dss_lvr_highdim_pilot`，seed 400，epochs 1200，warmup 300，R_train 32、R_eval 128、R_final 2000，eval_every 300，min_active_draws 25；曾在运行中遇到 RuntimeError，完整 traceback 和最终修复未恢复。用户强调旧 IAF benchmark 必须保留 DGP/split/seeds/budget 后再诊断新版。

[历史 AI 诊断，来自 9 月 21 日对话摘要，未复跑] 一次深 MLP failure 被归因于 variational slab 初始化过宽：统一 SD=0.5 时，初始预测方差约 343，而目标 signal 方差约 2.25；诊断报告约 99% 第二层 ReLU 为零。改成 fan-in 缩放后的 deep slab SD 后，报告 test $R^2$ 从约 0.00004 到 0.583，TPR 到 1.00。该轮报告称 decoder/gating bug 已排除，增大 flow depth/MC draws、分阶段 predictor/unit gate 未有效解决。**这些是特定 pilot 的旧 AI 诊断及数值，不能视为在所有任务上确认的唯一原因。** 原始日志和 seeds 应查仓库。

[代码，11 月 5 日] `GroupedBNNVI.initialize_slab_scale()` 明确将初始化与 prior 分离。`slab_init` 为 `auto|legacy|fan_in`；`auto` 在一个 hidden layer 时使用 legacy，多层使用 fan_in；默认 `slab_sd_ratio=0.1`，`slab_bias_sd=0.02`，weight initial q0 SD 按 `ratio*sqrt(gain2/fan_in)`，hidden gain²=2，output gain²=1。只改变 base distribution 的初始 slab SD，不改变 prior、base mean、已训练 flow 或 V/τ 的初始 SD。`log_prior` 仍为标准 Normal；因此这不是 Bayesian fan-in prior，也不是保证不 collapse 的充分理论条件。

[开放] 深度使门控幅度、slab 方差、非线性激活率和后验 shrinkage 共同影响信号传播。在弱信息下，ELBO 可能偏好关闭大量结构以回到 prior/low-likelihood-cost 区域。一组 gate 很早关闭后，其 likelihood gradient 在负 margin region 为零，仅受 prior 和 variational entropy/flow 耦合影响。Warmup all-on 可先学习 slab，但从 dense warmup 切换到 gated likelihood 也可能改变预测尺度而触发 collapse；需要实际记录 margin/slab/gradient、likelihood、prior、entropy 各项，不能单凭最终稀疏率判断机制。

#### Proposed Approaches

[已讨论] 单实验 notebook（不要强制 batch/history）：可在顶部编辑 DGP、network、training 参数，每 cell 独立跑一个实验，快速观察 support、function 和 gate 行为。`dss_lvr_fast_nonlinear_playground(2).ipynb` 保留 mixed/axis ReLU simulator，interaction/quadratic terms 独立开关；使用 $n=600,p=10$ 的 unit example 与 $p=100$ MLP example；`train_fast` 仅最终一次抽样，warmup 使用 `force_all_on=True`；Gaussian signal 中心化并缩放至 SD=1.5，`structure='axis'` 需要真实 units 数不少于 active predictors，mixed 通过稀疏支持构造真实 ReLU components。该 notebook 的可见执行单元 outputs 为空，不代表实验从未跑过或已成功。

[建议/开放，未决定] 保持 matched data，对比：

- 初始化与 prior：只改变 q0 fan-in initialization 与真正层级/宽度适配 prior 的区别；检查各层 activation variance、dead-ReLU fraction、预测方差、prior-induced model size。
- 结构 prior：分开 predictor/hidden thresholds、layer-specific thresholds、target prior model-size 或 hyperprior，而非所有规模网络默认同一个 activation probability；允许模型在不同层具有不同 sparsity。
- gate：hard target 的 exact-zero smooth-step 与 normalized-ReQU，transition width、warmup、分阶段训练 schedule；对同一 primitive gate 只应用一次。检查低 margin 的 slab attenuation、PIP 与 effective network collapse 是否可分离。
- 诊断：先用 no-gate dense network、latent mean-field、matched role-aware IAF，区分 network/training 本身、门控先验和 flow approximation。单项对照后才考虑更大计算预算。

#### Latest Progress

[确认] 用户早期提出 10 seeds、600 observations、80/20 split、10 true active、p=100/500/1000、with/without interaction 的实验计划；这后来被主实验协议替换。9 月 26 日对话摘要：先确认 n=2000、seeds 561–580、200 fits，随后要求停止旧实验，修复 SS-GL/SS-GHS adapter，改为 n=5000、240 fits 的计划，新增 09/24 simulator 和 shallow selection；后来明确删除 moderate p=50 setting，并以最终 simulator package 为准。不要运行早期被停止方案或把计划 fit 数当作已完成数量。

[稿件/实验] Oct 25 ICLR PDF（`NF_for_spike_and_slab (9).pdf`，pp.6–9）提供目前恢复的完整主实验版本：MLP $p\to20\to20\to1$，80% train/20% test，n=5000，p=200，10 active，独立 $X_j\sim\mathrm{Uniform}(-2.5,2.5)$，20 独立 replicates，signal population SD=1.5、baseline noise variance=1。baseline raw function 为

$$f_{raw}(x)=\sin(x_1+x_2)+\sin(x_3+x_4)+\sin(x_5+x_6)+\sin(x_7+x_8)+\sin(x_9+x_{10})+\sin(x_1+x_3)+\tfrac12 z_{12}+\tfrac12 z_{34},$$

$z_{12}=x_1x_2/(25/12),\ z_{34}=x_3x_4/(25/12)$。按稿件使用固定 population-level scaling；实际 simulator 实现为 authoritative。paired-product function：

$$f_{raw}^{PP}(x)=\sin(x_1x_2)+\cos(x_3x_4)+\sin^2(x_5x_6)+\cos^2(x_7x_8)+\sin(x_9x_{10})+x_1x_2+x_3x_4,$$

该版本对每个 dataset signal 中心化、缩放 SD=1.5。Low SNR 仅改 $\sigma^2=4$；high-dimensional 仅改 p=4000，保留 n=5000（实际训练 n=4000，故在 train 数据上 p=n）。不要笼统将此 setting 写成 $p\gg n$。

| DSS-LVR setting (20/20) | MSE | R² | TPR | FPR | Acc. | Dparam | Dedge | Dpath |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline sine-interaction | 0.993 | 0.560 | .935 | .043 | .956 | .0368 | .0380 | .0054 |
| Paired-product | .238 | .895 | .400 | .000 | .970 | .0184 | .0189 | .0023 |
| Low SNR | 2.240 | .006 | .190 | .198 | .771 | .0001 | .0031 | .000030 |
| High dimensional | 2.232 | -.001 | .300 | .276 | .723 | .0000 (rounded) | .0009 | .000001 |

原稿 baseline mean CIs：MSE [0.828,1.158]、R² [0.488,0.631]、TPR [0.908,0.962]、FPR [-0.013,0.099]、Accuracy [0.903,1.009]。这些 CIs 有越界现象，应重新确认 interval method，不能当作概率参数真的超界。

| Baseline comparator (20/20) | MSE | R² | TPR | FPR | Dparam | Dedge | Dpath | Time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DSS-LVR | .993 | .560 | .935 | .043 | .0368 | .0380 | .0054 | 5.32 |
| LBBNN-LRT | 3.444 | -.530 | 1 | 1 | .3754 | .3836 | .0865 | 41.01 |
| LBBNN-FLOW | 2.987 | -.327 | 1 | .999 | .3470 | .3555 | .0735 | 186.59 |
| ISLaB-FLOW | 3.316 | -.472 | 1 | 1 | .2739 | .3065 | .0911 | 191.08 |
| SS-GL | 2.255 | -.001 | NA | NA | .0000 | .0000 | .0000 | 2.64 |
| SS-GHS | 2.255 | -.001 | NA | NA | .0000 | .0000 | .0000 | 3.89 |
| IS-ANN-L1 | 2.327 | -.033 | 1 | 1 | .1525 | .1525 | .0155 | 9.06 |

表中 SS-GL/GHS 无 predictor-level 指标，不可擅自填零。LBBNN/ISLaB/IS-ANN-L1 的接近全选表现与 baseline 特定适配、先验/阈值/tuning 有关，**尚不能据此断言它们本质不能变量选择**。10 月稿报告 LBBNN-FLOW、ISLaB-FLOW 完成 20/20，取代 9 月早期“结果缺失”的状态。Time 仅为稿件表报告；硬件可比性尚待确认。

#### Unresolved Issues

1. 低 SNR/high-dimensional collapse 未解决，新的 fan-in 初始化改善一个 pilot 不等于解决最终实验。应确认 failure 是否来自 q0、prior model-size、优化 schedule、激活 map、参数尺度、flow capacity，或若干机制的交互。
2. Paired-product R²=.895 而 TPR=.400 表面不一致：可能是 posterior mean predictive function 使用未过 0.5 阈值但有 PIP 的 predictors、函数方差贡献高度异质、支持定义或 metrics pipeline 有差异。以上是待检验解释；须核查 joint draws、hard-selected refit/conditional prediction、各真值分量及 simulator，不应凭表认定已用 4 个变量恢复所有 10 个变量效应。
3. Baseline TPR=.935/FPR=.043 虽然表面优秀，但 p=200、10 active 时平均 TP≈9.35、FP≈8.17；all-null accuracy=.95。平均计数的比值约 0.534 不是 mean replicate precision。需报告实际 precision、FDP、selected size、F1 和 exact support，不用 accuracy 掩盖多 false discoveries。
4. 低 SNR/高维的所有 competing baselines、真实数据、合理的先验/优化敏感性仍缺完整证据；未见最新独立 runs 验证。

#### Research Continuation

从可复现的小型 nonlinear pilot 和已保存的大实验数据开始，先进行数据/指标/代码 reconciliation，再做区分模型先验和 optimization 的实验。最值得追问的统计问题是：在 $n,p$、深度、信号信息量变化时，结构 prior 的 expected model size 和 slab scale 是否应有明确的 dimension-aware calibration；以及联合后验的结构与函数信号如何避免因 shrinkage 提前消失。不预设一定要换 IAF 或采用某个新 threshold 方案。

### 5.3 NF30-ICLR — 投稿定位、证据缺口和审稿后研究

#### Research Question

怎样将 DSS-LVR 从可工作的 sparse BNN 算法提升为具有明确数学统一性、可验证创新及可信经验结果的论文？尤其怎样回应 ICLR 对结构先验、flow、activation、posterior target 和比较设计的实质问题？

#### Motivation

ICLR 论文的独立贡献不只是把 AAAI 的 scalar method 用在 BNN 上，而是用结构 groups 的一般表示统一 predictor/unit/induced structures，结合可训练的 exact-zero maps 和 role-aware IAF，保留 Bayesian uncertainty。需要分别证明这些贡献，而非仅靠最终预测指标。

#### Current Understanding

[确认/稿件] 9 月已提交 abstract 和全文；论文题目见 §1。9 月末用户倾向压缩 IAF 文字，role orders inline，posterior section 明确 Active SKL/Zero JS appendix 定义及 MCMC protocol。论文主线采用 shallow posterior fidelity + multilayer selection/function/compression，再用 sensitivity 检验。10 月 25 日版本依然有未填写 Appendix 和有限引用。最新评审文档为 11 月 14 日保存的 `粘贴的 Markdown (1)(1).md`，其中三份 review 修改时间为 11 月 6 日；评审均为 score=1 clear rejection。这不是最终会议录取决定。

[直接评审证据，以下为转述，不复制完整受限报告] 三份共同指出：appendix 缺失、实际 baseline 和理论没有充分支持全文 scope。具体：

| 方面 | 实质缺口 | 后续所需证据 |
|---|---|---|
| 稿件完整性 | A.1–A.6、B.1/B.2、C.1–C.6、D.1 等标题无内容；只有 7 references | 完整方法、实现、实验附录与 related work，核验所有内部引用 |
| Baseline 可比性 | weight-level LBBNN、node-level SS-GL/GHS 不一定是直接 nonlinear predictor selection comparator；ISLaB-FLOW 更相关 | 明确每个方法的 estimand 和 predictor-level summaries；可考虑 DART、sparse SBART、Bayesian-TPNN（reviewer 建议，未确认采纳/运行） |
| 泛化与失败 | 四设置实际上仅两类 DGP；low-SNR/p=4000 collapse | 至少有 additive、interactions with weak marginal effects、heterogeneous nonlinear DGP；跨 regimes matched baselines，合理 prior/tuning sensitivity |
| 选择和预测指标 | accuracy 高可源于不平衡，FPR 小未必 FP 少；缺真实数据、NLL | precision/FDP/F1/support size/exact recovery、预测 NLL 与不确定性、真实数据 |
| 贡献分离 | role ordering、flow、group prior 与 smooth gate 的效果未充分消融 | role-aware vs ordinary permutations/capacity matched；group/mean-field/transport/gate 独立 controls |
| 后验目标 | finite smooth gate 与 hard-gate posterior 未证明相同 | 明确定义 target，推导 smoothing error / sensitivity；共同模型 MCMC 校验 |
| MCMC 与时间 | MCMC 仅 shallow、hardware 未充分控制 | 不必强行深 MLP MCMC，但明确验证范围；matched hardware、timing protocol 与 diagnostics |

#### Proposed Approaches

[建议/开放] 分成 scientific revision（先解决 collapse 及模型定义）和 manuscript completion（完整 appendix、baselines、source code/diagnostics），但二者相互支持。角色设计的优势应依赖实际消融，不仅理论上可能增加表达力。区分 “precision of posterior approximation” 和 “quality of sparse prior/predictive model”，通过 matched target/reference 与 nonlinear prediction/support experiments 分别评估。

对于图示，用户此前希望概览图展现从 DSS 参数空间、latent representation、role transport、posterior draws 进入网络结构，网络应从左到右三列，输入 x1,x2,x3、Hidden Layer1、Hidden Layer2，inactive 用浅虚线，active 用实线。历史 `ratflow_four_stage_overview(1).pptx`、`make_ratflow_overview(1).py` 对应制图，实际图的 edges 只是示意，不作统计结果。细节以最终稿源文件为准。

#### Latest Progress

[稿件] 已恢复 `NF_for_spike_and_slab (9).pdf`（2026-10-25），以及 11 月 3–6 日 method rewrite（§5.4）。已恢复三份 ICLR reviewer substantive comments；未找到能够确认最终 author response 或会后决定的材料。后续修订不能假装空 appendix 已补齐。AAAI 接收可为论文背景提供前作引用，但两篇论文的实验和 novelty 不应混用。

#### Unresolved Issues

1. 是否继续 ICLR 当前 submission、撤回、重投其他 venue 或转向新的 NN framework？未见用户最终决定。
2. Appendix 完成情况和最新 branch/实验结果未知；reviewer 指出的问题哪些已实际解决？
3. 需要确定新论文准确的 structural estimand 和 prior semantics，再决定是否用 11 月改写替换当前主稿。
4. role-aware IAF 的统计优势是否在 comparable depth/capacity 下可复现？当前证据不支持普适 superiority。

#### Research Continuation

从 recovered reviews 建立 claim–evidence map：每个核心 claim 对应一个数学定义/证明、必要实验和失败边界。优先核验已实现的新方法与旧论文的冲突，在科学结论确定后再进行重写；不要为了投稿时间线擅自决定研究问题已解决。

### 5.4 NF31-NN revise — general group prior、多阈值、node convention 与修订代码

#### Research Question

如何用更通用、数学上简洁的 grouped DSS 表示覆盖 BNN 各层 sparsity，同时保持一个结构对象一个 gate、避免重复缩放、允许不同层/角色各自学习稀疏率，以及清楚解释非零 slab 与结构依赖？

#### Motivation

9 月写法以特定浅/深层网络的 group structure 为主，对 gate 挂在哪一端、是否共享阈值、是否有 overlaps、如何引入更灵活的 slabs 缺乏一般定义。11 月 revision 把研究从具体 decoder 改写为参数 index-set 与 assignment vector 的模型族；这既回应严谨性问题，也为未来 Transformer/general structures 铺路。

#### Current Understanding

[稿件] 11 月 3 日、5 日 07:12、6 日 05:47 的方法文本（见 §9）保留 §3.3 的一般乘积模型，允许 $R_\tau$ 任意，组 $k$ 通过 $r_k$ 指定阈值。示例 $G=6,R_\tau=3,r=(1,1,2,3,3,3)$。先验支持 joint slab distribution（如共享尺度 group Lasso 示例），而不是强制坐标独立。对于独立 V 和阈值，给定阈值 Bernoulli independent，积分阈值诱导非负 same-threshold prior dependence。这些表达是理论草案中的主要进步。

[稿件/代码] 11 月 6 日 outgoing convention 为每个 selectable node $i$ in layer $m$ 定义 group = 下一层 weight matrix 的第 i 列：

$$\mathcal G^{k(m,i)}=\{\operatorname{ind}(W_{\ell i}^{(m+1)}):\ell=1,\ldots,d_{m+1}\},\quad m=0,\ldots,M.$$

所有 input 与 hidden node 都 selectable 时 $G=\sum_{m=0}^M d_m$。bias 在 slab space 中不直接 gated，output nodes 无 outgoing group。关闭 feature 则删除第一层相应输入列；关闭 hidden unit 则阻止其输出传播。阈值可以共享全网、predictor vs unit、每层、任意 subset；这改变结构 prior 而不改变网络 topology 和 group 构造。等价 forward 和 induced edge/path 定义见 §3.5。

[版本冲突] 10 月 25 日 PDF p.5 与 11 月 5 日 20:27 的另一 method draft 使用 incoming convention：第一层 $W^{(1)}_{jk}=S(U^{(1)}_{jk})A_{\tau_1}(V_j^{(1)})A_{\tau_x}(V_{xk})$，hidden bias 与 incoming row 同 gate，后层 $W^{(m)}_{jk}=S(U)A_{\tau_m}(V_j^{(m)})$，output weight 不直接 gate。这在 ReLU 非负 gate 条件下可和 activation-gated function 表达等价，但非零参数/组定义、阈值共享粒度、bias 统计解释不同。11 月 6 日稿明确采用 outgoing convention；11 月 5 日最新代码 forward 对 input 与每层 activation 乘 gate，和 outgoing function 一致，但 metadata 仍有 incoming/unit/output weight 等角色标签，density 和 group_strength 统计量需核验。**不得默默改写论文中的 groups、旧实验统计量或把它们视作完全相同的参数先验。**

[代码] Nov 5 `model2(20261105-033736).py`：

- `NBase` trainable diagonal Gaussian；`IdentityFlow` 为 mean-field transport；`MaskedLinear`, `MADE`, `AffineIAFLayer`, `StackedIAF`，role-aware permutation。
- `MultiLayerGroupLayout` 支持 `feature_group`, `unit_group`, `feature_unit_induced_edge`，通过 `group_meta`,`feature_group_ids`,`unit_group_ids`,`group_threshold_ids`,`threshold_roles` 等索引组织。
- `s_dim` 为 slab 数，`u_dim` 为 activation group 数，`t_dim` 为 threshold roles 数，`dim=s_dim+u_dim+t_dim`；与论文符号映射 s→U，u→V，t→τ。Feature 或 unit 模式单阈值；combined 模式 `threshold_roles=('feature','unit')`，分别共享两个阈值，并非实现任意 layer-specific threshold vector。
- `GroupedMLPDecoder` 的 `group_gate` 支持 `normalized_requ`、`smooth_step`（aliases `nr`, `smooth`），`gate_scale=1.0` 默认。`group_semantics` 计算 `margin=u-t[group_threshold_ids]`、soft gate 与 `active=margin>0`；`feature_semantics`,`unit_semantics`,`edge_semantics`, `group_slab_norms` 等提取科学量。
- `forward(X,xi,force_all_on=False,structural_mask=None)` 对输入 feature 和 hidden activations 分别乘 primitive gate；bias 不在 forward 中直接乘 gate；`structural_mask` 可额外限制 feature/unit。最后 dense output 和 unrestricted `beta0`。
- `GroupedBNNVI` 用 `sample_posterior`, `log_likelihood`, `log_prior`, `elbo_draws`；Gaussian/Bernoulli/Poisson/multiclass branches；`log_prior` 标准 Normal，`initialize_slab_scale` 仅作用 q0（见 §5.2）。`elbo_draws` 使用当前 decoder 的 gate，而不是自动用 hard gate。不能仅看 `active` 的定义推断硬后验优化。
- `bnn_train(20261105-033751).py` 有 `train_grouped_bnn`（默认 epochs=2000, warmup=500, lr=3e-4, R_train=100, support_threshold=.5, grad_clip=5）和 `train_grouped_bnn_fast`（epochs=1200, warmup=300, lr=3e-4, R_train=32, R_eval=128, R_final=500, eval_every=300, `iaf_ordering_scheme='cyclic3'` 等默认值）；warmup `force_all_on=True`，后续用 gated ELBO。实际实验 config 覆盖默认值的情况很常见。上述为代码快照默认，不等于主实验 protocol。

#### Proposed Approaches

[稿件] 现有数学形式是一个 prior family，而非强制单一参数化。可以分别讨论：

1. threshold assignment：全局 1 个、feature/unit 2 个、每层、独立 threshold；在 prior calibration 与 latent dimension 之间权衡。用给定阈值时的 expected active count、prior edge/path availability 推导各层 expected effective capacity；检查维数变化时是否引入过强 topology prior。
2. group overlap：对真正需共享多个结构条件的参数采用 $\prod A$，但对于同一 primitive node 的 incoming/outgoing 不应重复使用相同 soft gate。识别哪些 group 是 mathematical prior、哪些是 derived graph summary。
3. joint slab：可考虑 shared scale、heavy-tailed 或层间 covariance，以幅度联合依赖控制功能空间；不要在尚未设计尺度 prior 前把 fan-in init 叫做模型创新。
4. [开放] 最新稿脚注还提出不同 $\Theta_j,\Theta_k$ 在共享/不共享 groups 时的 covariance。设 $B_j=S(U_j)$，$G_j=\prod A_k$，若 slab block 与 gates 独立，则 $E[\Theta_j\Theta_k]=E[B_jB_k]E[G_jG_k]$，从而 $\operatorname{Cov}(\Theta_j,\Theta_k)=\operatorname{Cov}(B_j,B_k)E[G_jG_k]+E[B_j]E[B_k]\operatorname{Cov}(G_j,G_k)$。这是由独立性直接得到的候选推导；若 centered independent slabs 即使 gates 相关，权重线性协方差也可能为零，但 nonzero events/magnitudes 仍依赖。后验 slab–gate 通常不独立，此公式不能直接套用。可继续研究 squared magnitude 与 structural indicator covariance 来体现结构依赖。
5. [开放] 从 $\Pi_0$ 到 $\Pi_\Theta$ 和 $\Pi_f$ 的 pushforward 是统一本质。给定观测 $Y_t\mid x_t,\xi\sim p_\eta\{y_t\mid f_\xi(x_t)\}$，可在同一先验框架研究 regression、classification，及 node/edge/path posterior functionals。之后再问 Transformer 中怎样将 group 的 index set 定义为 attention projection、heads、context edges，而非先写一堆专用 gate code。

#### Latest Progress

[稿件/代码] 已恢复 Nov 3–6 方法草案与 Nov 5 模型、训练、MCMC、指标代码的 metadata/相关段落。已明确目前代码结构和理论扩展之间的分歧、fan-in init 与 prior 区别。没有拿到 Nov 6 之后更新的完整代码、已执行新 prior/gate experiment 的结果或最终修订 manuscript。ICLR reviewers 11 月的意见为未来 revision 提供问题来源，而不是已经完成实验的证据。

#### Unresolved Issues

- 最终采用 incoming、outgoing 或一般 overlapping 表述的主文版本？需从用户/导师最新决定与 Git 对照确认。对同一函数的等价性不等于对参数 prior、nonzero counts 的等价性。
- 现有 layout 中的 group membership 和 edge/density/strength summaries 是否确实与新的 outgoing convention 一致？如果 metadata 依据旧 incoming 表述，则函数预测正确也可能指标错位。
- 是否将 smooth exact-zero map 视为正式 prior 还是 surrogate？Normalized-ReQU 在 scale→0 才趋近 hard indicator；bounded $m_+^{1+\delta}/(1+m_+^{1+\delta})$ 当 $\delta\downarrow0$ 趋于 $m_+/(1+m_+)$，**不是** 原 unbounded ReLU。这个已见草稿中的极限不匹配应修正或重定义 target，不能继续写自动恢复 ReLU。
- 多阈值 prior 的数学性质、可识别性、posterior learning、不同层规模下 prior predictive calibration 尚未系统完成。joint slab 的实际实现亦未确认。
- 是否需要新实验证明真正缓解 high-dimensional/low-SNR collapse？尚无可核验新数据支持。

#### Research Continuation

在继续修改前先将数学 model、代码 decoder、metrics 三者对齐；小型 hand-computable 网络可验证 hard on/off、任一连续非负 gate 的等价 forward、primitive/induced event、bias 与计数。随后研究结构 prior calibration 与 collapse 的机制，比较阈值共享方案；不要将一次普通代码 refactor 当成新的科学结论。保持 outgoing/ incoming draft 的演化证据，最终论文由用户与导师确认。

### 5.5 NF32-AAAI rebuttal（并保留 NF24-AAAI）— 证据扩展、理论修正与 Camera-Ready

#### Research Question

如何使 RAT-Flow 论文从有希望的 posterior approximation 方法发展成针对真正传统 DSS-VI、相关与高维数据、joint dependence、准确率–计算量权衡都可信的最终论文，并兑现 reviewer response 中的承诺？

#### Motivation

原始实验的 role-aware 比较较有价值，但 conventional MFVB 与 latent mean-field 混称、runtime 口径不一致、只在 baseline 做 flow architecture ablation、未直接验证 joint dependence 与 correlated predictors，导致文章主张超出已有证据。这些不是排版问题，而是统计研究设计的问题。10 月 rebuttal 是重要的独立科学阶段。

#### Current Understanding

[稿件/历史] NF24-AAAI / 原稿 Gaussian 线性 DGP：60/20/20 train/validation/test；baseline n=160（96 training）、p=100、10 active、$|\beta_{active}|\in[.3,2]$、noise variance 1；low SNR noise variance 4；weak signal active magnitude [.1,.8]；n>p: n=1000,p=100；high-dimensional n=100,p=500。各 100 datasets，共享同一数据/实验条件。原稿 MCMC 50,000 iterations/10,000 burn-in，多链 diagnostics 在 Supplement；原始 timing 为八链序列累计。原始 controls 为 latent mean-field、generic affine coupling、thinner partition（角色更细分），conditioner 比较 MLP 2 layers/64 units、Residual conditioner、deep MLP 4 layers/256 units。

[实验，Oct 25 `main.pdf` pp.5–7 / July稿] 原始 baseline（100 replicates，部分指标原表有 ×100 或 ×1000 scaling，下表已尽量用原始比例；原表只有一位小数的值注明约）：

| Method | Active SKL | Inactive JS | PIP RMSE | AUROC | AUPRC | Median runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| Latent mean-field | ~28.5 | ~.5704 | ~.814 | ~.850 | ~.460 | 17.6 |
| Affine coupling | .5624 | ~.0006 | .1236 | ~.991 | ~.976 | 441.9 |
| RAT-Flow | .3706 | .0020 | .1100 | .9963 | .9885 | 318.1 |
| Thinner partition | ~.4 | ~.0024 | ~.109 | ~.995 | ~.988 | 632.1 |
| MCMC reference | — | — | — | .9976 | .9932 | 2326.1 (8 chains aggregate) |

Generic affine coupling 的 inactive JS 比 RAT-Flow 更小；thinner partition 的 active SKL 近似相同、显示 PIP RMSE 略低，但时间约两倍。不能宣称 RAT-Flow 在所有 posterior metrics 上都严格最好。RAT-Flow 的主优势应表述为 accuracy–efficiency tradeoff 和困难环境中的 role-aware 表达效果。原稿 active SKL/zero JS 先在真值 active/inactive 集合内取 median，再跨 simulation replicate 汇总；参考具体 estimator 源码核验。6 月旧 sensitivity 表 baseline MLP2/64 与 residual、4/256 的 time 与主稿 timing protocol 不完全相同，不应并表计算。用户此前要求使用真正 divergence 而非拼接 score。

[确认/评审文件] 2026-10-26 `aaai27_complete_reviews.tex` 为内部五份 official reviews + one AI review 汇编，评分/置信度依次为 7/3、4/4、7/3、5/4、2/5。Author-feedback tasks 为 6+1：五份 PC 回复、AI review 回复各 1500 Markdown characters，另有 confidential comment；原截止 2026-11-01 05:59 Central。已经过期，不能作为当前 deadline。主要问题：

- 传统 MFVB-DSS 应是 Bernoulli–Gaussian spike-and-slab 的标准 factorization，而非 LVR-space diagonal Gaussian；应区分这两个基线。
- 原 7.3× 是 2326.1s 八链累计 / 318.1s VI。单链约 278–290s，在旧设置中未必比 VI 慢；硬件/核数不同。应重新给出 per-chain 和公平口径，不以 cumulative wall time 作为不加限定的优势。
- role-aware 的证据：需要 correlated design、困难 regime 的 architecture comparisons、larger depth/capacity sensitivity；不能仅用 baseline/conditioner sensitivity 支撑结构普适性。
- 理论：DSS exact representation 的独立/连续条件、共享 threshold 与 sparsity rate、slab tail/scale、pushforward 定义，finite smoothing 对 posterior target 的影响。
- Joint recovery：原边际 divergence 和 PIP 不证明 joint dependence recovery，需 pairwise joint SKL/covariance/joint inclusion/model probabilities 等直接证据。
- 需要扩展 Gaussian simulations 到 correlated predictors、non-Gaussian outcomes 和 real data；明确 estimator 处理 mixed measures/atom 的方法；改进 novelty positioning、文法/notation 和图表，不夸大差异。AI review 特别提示 Fallah & Rozell (2022) 的连续变量 thresholding、Davies et al. (2025) 的 transdimensional flow VI 等近邻工作；准确文献细节及是否已加入最终稿需核验，不能据此断言原创性已确认。

#### Proposed Approaches

[已实施的草稿方案] 新增传统 MFVB-DSS（Carbonetto & Stephens 2012; Titsias & Lázaro-Gredilla 2011），配合 exact DSS target；新 pairwise SKL；AR(1) correlated Gaussian predictors；在 challenging settings 中重新比较 finer partition 和 generic affine；减少 flow 深度/优化预算；增加 binary/count 和 real-data prediction/classification。重点是修正研究设计，而不是只解释原稿指标。

[建议/开放的理论工作] Smoothing：若 $A_\delta\to A_H$ 在 prior almost surely 成立，且 likelihood $L_\delta(\xi)$ 收敛到 $L_H(\xi)$ 并有可积 dominating envelope，且 $Z_H=\int L_H d\Pi_0>0$，则 $L^1(\Pi_0)$ likelihood convergence 给出 normalizing constants convergence 和 latent posterior TV convergence。对同一硬 decoder $g_H$ 的 pushforward，TV 不能增大。这提供一个可严格化的 route；不是已经恢复的原 rebuttal theorem。若 $L$ bounded 且 smooth step 只在 $0<V-\tau<\delta$ 与 hard gate 不同，可在事件并集上界得到 likelihood 积分误差；若 margin density 有界则单一 gate 的 transition probability 为 O(δ)，多 gate 可能出现 Gδ 的上界（须说明条件，不可无条件推广到高维）。对 sigmoid 非紧支撑需另外处理 tails。还要加上 VI optimization/approximation error，例如对 $\pi_\delta$ 的 reverse KL 通过 Pinsker 控制 TV，并非由 prior smoothing bound 单独保证 posterior recovery。若 likelihood 不 bounded、slab/gate 不满足 domination，则需额外条件。请从原始 theorem/proof 文件核对，不要把本段建议直接视为已完成数学证明。

#### Latest Progress

[实验，10 月 31 日 rebuttal 草稿 `粘贴的文本 (1)(20261031-011105).txt`] 明确报告的新增数值如下。**这些是 rebuttal 新协议/新增实验，原始 100-replicate baseline 数字不能与此直接计算 improvement；rebuttal table preview 中存在 seed 400 的 pilot，完整 replicate 数及 aggregation 未核验。**

| Setting/metric | RAT-Flow | Traditional MFVB-DSS | 其他比较 |
|---|---:|---:|---|
| New Gaussian baseline, active marginal SKL | .0678 | .0793 | — |
| New Gaussian baseline, pairwise SKL | .1183 | .1405 | — |
| High-dimensional, active marginal SKL | 1.0556 | 2.4549 | Generic affine 5.4736; thinner 10.2092 |
| High-dimensional, pairwise SKL | ~4.8 | 未见 | Generic affine ~10.5; thinner ~16.7 |
| Correlated X, rho=.25, pairwise SKL | .1042 | .1460 | — |
| Correlated X, rho=.5, pairwise SKL | .1773 | .1894 | — |
| Correlated X, rho=.75, pairwise SKL | .5590 | .6207 | — |
| Low SNR, pairwise SKL | .2533 | 未见 | 两个结构 controls .4089 与 .2734（对应顺序需表核验） |

Correlated design $X_i\sim N_p(0,\Sigma),\Sigma_{jk}=\rho^{|j-k|}$。草稿称 active-marginal SKL 也均优于传统 MFVB，未见每种 rho 的完整 active-marginal 数值；weak signal 下 role-aware 最好但差异较小。Binary $Y\in\{0,1\}$、count $Y\in\mathbb N_0$、两个 real-data prediction/classification applications 已在该草稿陈述为 added experiments；未获取真实数据名称、结果表/脚本、最终实际执行确认，不补编。

[实验/待核验] 改进 depth/schedule：原 architecture 为在不同环境统一较深配置，rebuttal 称 $K\ge8$ cycles 后 posterior recovery 近似不变，将 K=64 降到 K=8 并缩短保守 SGD/调整 learning schedule，baseline 318→30s；内部注释另记原 K=68 与 pilot 30.26s，对照 318.1s，约 10.5×，但不是 controlled depth-only comparison。原稿 8-chain 时间 2326.1s；新口径 baseline 单链约 290s，高维约 28605s。高维 VI 修订数值仍有 `{X1 to X2}` placeholder；注释还区分 HPC 576.5s 与本机约 6000s，提示不能混合不同硬件/协议。K=64/68 冲突、最新多环境 time 与 sensitivity 都须由 config/raw logs 确认。避免把单一 pilot runtime 宣称为严格统计效应。

[确认] 2026-12-01/02 收到 accepted notification。10 月 31 日草稿只恢复一个长 rebuttal response，不能推断所有 6+1 最终提交文本或其中所有理论证明。CRC 应首先从实际 OpenReview author responses 和仓库取出全部 commitments，再逐项落实。

#### Unresolved Issues

1. 最终 rebuttal 的每份回复和所有补充结果尚未恢复；尤其 DSS equivalence/slab tail/smoothing bound/metric estimator 的最终措辞与证明。
2. 10 月 31 日表中 pilot vs final aggregated、N/repeats/seed、MFVB implementation/prior/hyperparameter matching、AR(1)/GLM/real datasets 及 timing 需精确追溯。
3. Original and revised SKL 不应直接合并：旧 0.3706 与新 0.0678 可能对应不同数据/指标/协议；新的 joint SKL 需核验 KDE/grid/atomic decomposition。
4. Camera-ready manuscript、supplement、figure/citations、code/data release、最终 author information 及正式提交状态未知。接收不能代替完成这些事项。

#### Research Continuation

先冻结/核验 accepted submission 与最终 rebuttal，然后以 Git 上的实际文件建立修订项对照。保留传统 MFVB-DSS 与 latent MFVB 两种不同 estimands/controls。正文优先突出新联合后验证据、公平 computational tradeoff 与精确贡献定位；补充材料承载完整 sensitivity、算法、MCMC diagnostics、proof、数据机制。不要因期刊/会议接收而省略不利结果或未解决理论条件。CRC 的实际篇幅和附件规则按正式 author instructions 确认，不在本迁移文件中推断。

### 5.6 NF33-AAAI Montreal — 已接收论文的出版与参会工作

#### Research Question

如何完成 AAAI-27 已接收论文的 camera-ready、现场展示、travel funding 与志愿者安排，避免错过截止日期或影响论文出版？这是当前科研成果交付事项，与 §5.5 科学修订相关但不是新统计方法。

#### Motivation

接收信明确要求至少一名作者注册且现场在指定 poster session 展示，否则论文将不进入 proceedings；可能还会安排 oral。用户正在权衡 student scholar/volunteer 对参会时间的影响，以及导师/系里的资助。

#### Current Understanding

[确认，12 月 2 日正式通知存档] AAAI-27 在 Montréal, Canada，2027-02-16 至 02-23。Main Technical Track 42,024 submissions 中接收 5,545（通知中 13.2%）。会议接收与 publication 条件区分；remote presentation 不可替代现场。

| 事项 | 官方通知中的 deadline 或条件 | 状态（2026-12-02） |
|---|---|---|
| Student Scholar & Volunteer 申请 | 2026-12-04 23:59 ET（22:59 CST） | 紧急；未确认提交 |
| CRC invitation | 2026-12-05 前应收到 | 未确认已收到；查邮箱/垃圾邮件 |
| Camera-ready upload | 2026-12-14 AoE（12-15 05:59 CST） | 通过 AAAI proceedings，不是 OpenReview |
| Early registration | 2026-12-15 23:59 ET（22:59 CST） | 如申请 student program，需先等通知，不能提前注册 |
| Poster/oral assignment | 2026-12-21 前通知 | 未知是否 oral、poster 日期与具体材料要求 |
| Poster/video 上传 | 2027-01-16 AoE（01-17 05:59 CST） | Underline；未准备/提交状态未核验 |
| Conference | 2027-02-16–23，Montréal | 待安排现场作者展示和可能的 volunteer shift |

[确认/原申请表摘录] AAAI membership 是 eligibility requirement；申请 Student Scholar & Volunteer Program 的学生 **MUST NOT register before notification from Volunteers' Chair**，registration fee 不退款。Student rate 可满足作者注册要求。Scholar program 是否获选、获得多少 travel funding、免费注册、specific shifts 未确认。既有讨论建议申请前准备 advisor recommendation、CV、applicant letter、学生身份材料和 travel budget，并询问导师是否有额外 travel funding；这不是已完成事项。预算/酒店/机票/签证的历史建议会变化，不作为长期研究记忆保留具体报价或私人旅行证件细节。

#### Proposed Approaches

[已有建议] 同时推进 grant application 与 CRC revision。优先与 Steffen 沟通推荐信、资助缺口、由谁现场展示、CRC 正文/Supplement 分工、authorship/affiliation/acknowledgments/code release；收到官方安排后再确认 poster/oral 及行程。Poster 应以 DSS latent representation、role-aware architecture、posterior fidelity 与选择/时间 tradeoff 为主，不把未验证的 BNN/Transformer 扩展当作已完成结果。

#### Latest Progress

[确认] 已接收；12 月 2 日用户正在问 volunteer 是否每天八小时、是否 poster 当天可豁免、还是只做一天。先前 assistant 讨论提到 8 小时 volunteer work，但恢复的正式通知/表格摘录没有说明具体分班、总计与每日区别或 poster 冲突处理。**不能将 8 小时/天、只做一天、poster 当天免排班当成已核实政策。** 需要查看正式 volunteer requirements/assignment 或联系组织方。未确认推荐信、注册、行程、funding、volunteer 申请是否已经完成。

#### Unresolved Issues

- Volunteer 总工时/每班安排、是否能避开 presentation、最少在会日期、通知时间与 early registration deadline 的冲突需要官方确认。
- CRC 的最新 source、正式 author kit、supplement 页数/提交要求、作者与资助信息、最终 rebuttal commitments 仍待核验。
- 现场展示者、oral vs poster、导师资助/学校资助及材料准备尚未有最终确认；不要自动推断志愿者或出行决定。

#### Research Continuation

以通知时间线为当前短期任务索引。新的 Chat 可以继续整理科学展示重点、根据最终 manuscript 写 poster/video、讨论会议参与策略；实时政策与旅行信息需要在实际询问时重新查官方信息。Codex 可核对 accepted manuscript、rebuttal experiments 与 CRC 源码，科学结论仍由用户和导师审核。迁移文件不包含私人联系方式、邮件内容全文、会员号或旅行证件数据。

## 6. Important Research Decisions

| 决策或原则 | 依据与影响 |
|---|---|
| 连续 NF 作用于 augmented latent space，而非强行对混合 β 做可逆 flow | 保留 DSS exact zeros、可计算连续密度、推回原模型后验 |
| 区分 slab magnitude、local activation 与 shared threshold | RAT-Flow 三角色来自模型语义，不只是 index mask；联合依赖是主要研究对象 |
| RAT-Flow 与 DSS-LVR BNN 是两条独立论文 | 共享 representation 思想；AAAI 用 role-aware affine coupling，BNN 采用 role-aware IAF，不能合并 architecture 或实验结论 |
| Hard structural state 只定义一次 | 先用硬模型的幂等性/正齐次性化简，再对单个 gate relaxation；不同 soft maps 不可使用 $A^2=A$ |
| Groups 定义 structural estimand，primitive states 诱导 edges/paths | 不额外创建所有 edge/path Bernoulli states；区分 functional activity、effective weights 与结构拓扑 |
| 11 月 revision 采用一般 overlapping groups + threshold assignment 的表达 | 允许不同共享阈值与 joint slab；但目前代码仅 feature/unit 阈值 roles，incoming/outgoing 的最终论文选择仍待确认 |
| 不以大量容量或无诊断更长训练解决所有问题 | 已有 pilot 报告 MLP failure 与初始化有关，RAT-Flow 深度有 diminishing returns；不能将两者推广成所有设置的结论 |
| 传统 MFVB-DSS 必须与 latent mean-field 分开 | AAAI reviewer 明确指出旧基线不传统；新的实验用真正 Bernoulli–Gaussian variational approach |
| Posterior recovery、selection、function recovery 与 compression 分别评价 | PIP discrimination 不等于联合后验正确，预测准确不等于 support recovery；空网不是成功稀疏 |
| MCMC 作为 matched reference，优先 shallow | 深 BNN 的 posterior multimodality/对称性可能导致 reference 不可靠；主 multilayer 不强制昂贵 MCMC，但不可不诊断地将其当真值 |
| 公平 runtime 与不夸大的 superiority | 原 7.3× 口径已受质疑；generic affine 在 zero JS 有优势，thinner 在某些指标相当；report tradeoff 与失败环境 |
| 最终 simulator/seed/config 优先于早期设计 | 9 月已要求停止旧实验并删除 moderate p=50；不要重跑废弃的 200/240 fit plan，先核验真实 outputs |
| 有意义的失败须保留 | 深 MLP 初始化问题、low-SNR 与 high-dimensional collapse、ICLR appendix 缺失、finite smoothing mismatch 是继续研究的必要线索 |

## 7. User Research Preferences

[确认/迁移请求及项目记忆]

- 以数学和统计问题为中心，解释模型为什么工作、失败的机制、推导中的假设、数学对象的实际统计意义。允许对同一问题开放地探索多条路，不要未经理解就转成一串工程任务、把方法创新缩减为调参或改代码。用户希望形成具有独立统计思想的研究，而不是只获得可运行脚本。
- 区分 mathematical result、model definition、implementation 和 empirical validation。讨论初期可提出假设、反例、替代表示及诊断；涉及最终模型、先验、论文主张、实验设计、重大选择时由用户/导师确认。AI 可以独立给出推导、对照建议、代码定位和小型诊断，但不得擅自宣布方案定型、投稿结果、实验完成或自动启动昂贵重跑。
- 优先使用明确可解释的 posterior metrics，特别是 KL/SKL 与 JS，而不是堆叠复杂 heuristic score。注重 posterior dependence、PIP、active slab geometry，而不只变量选择准确率；报告真实失败。对不同方法确保 DGP、seed、split、likelihood/prior（posterior comparison）、评估 estimand、预算及硬件口径一致或明确差异。
- 实验从小型 pilot/matched reference 开始；用户喜欢一个 notebook 中顶部可编辑超参数、一个 cell 一个 experiment，而不是默认大 batch。已完成的实验/输出应保留，避免无意义重复。seed、训练阶段、posterior sampling、data provenance 可核验。
- 代码应模块化但不过度工程化，优先少量清晰函数，修改既有代码时尊重现有结构与版本差异。不要把每个小操作扩展成额外 helper/safety 层。保留运行可复现的配置与 source snapshot；在 Codex 中定位实际 Git 版本后再修改。
- 输出尽量少：科研实验首选一张 compact table + 一张必要的 figure，除非为诊断确有必要，不自动输出大量 CSV/history/log/diagnostic plots；按研究问题决定保留哪些 raw results。必要的 posterior draws 和 provenance 在仓库中另有规范保存。快速 notebook 通常只需要最终结果，不重复抽样或做非必要 flow sanity pass。
- 论文 LaTeX 源保持紧凑：少装饰注释、少空行、简单 display 公式可一行写完、次要定义 inline；长而重要的推导再多行；实验部分不过度分小节。图示清楚表达模型语义和结构状态，正文突出主要结果与贡献，细节/完整实验在 Supplement；但不能留下空附录或隐去关键假设。
- User 明确要求当前迁移是研究记忆、不是全历史/代码备份。未来使用 Git 中的最新模型/实验状态为依据；在没有确认最新 commit 时标注不确定性。中英混合术语可保留，数学符号应和对应论文一致，并明确跨版本 notation mapping。

## 8. Repository Reconciliation References

**[待核验] Repository 的 GitHub owner/repo、branch、commit、是否已经迁移到个人账户均未知。** 已知本地 root 名称 `NFlow`，历史 Windows path `E:\positron\NFlow`；HPC 目录 `~/NFlow`，使用 UMN MSI/Agate、Slurm arrays、Python/PyTorch、conda `nf311`（历史工作流）。不要把本地 root 当作已经核实的 remote URL。不要保留个人账户、密钥或 SSH 私人信息。

### 8.1 文件与函数索引（匹配线索，不是完整文件树）

| 研究部分 | 已知文件/函数/定位线索 | 状态 |
|---|---|---|
| RAT-Flow scalar data | `simfun.py`, `simfun1()`, `make_data.py`, `make_dataset()`, `export_one()` | NF24 code/data supplement 历史函数表 |
| RAT-Flow experiment runner | `run.py`, `read_job()`, `read_data()`, `make_schedule()`, `main()` | 根据 manifest row 运行 VI；历史代码 |
| RAT-Flow model/flow | `model.py`, `build_flow_vi()`, `framework.py`, `simflow`（名称见 NF24） | diagonal base、semantic flow、relaxed DSS likelihood；实际 latest function signature 待查 |
| RAT-Flow metrics | `metric.py`, `utils.py`；`mh_chain_summary.csv`（评审提及） | 检查 active marginal / pairwise SKL、zero JS/PIP 与 runtime estimator |
| BNN model | `Python/model2.py`；`NBase`, `IdentityFlow`, `MaskedLinear`, `MADE`, `AffineIAFLayer`, `StackedIAF`, `MultiLayerGroupLayout`, `GroupedMLPDecoder`, `GroupedBNNVI` | Nov 5 最晚恢复的代码快照，需与 Git 对照 |
| BNN model key methods | `initialize_slab_scale`, `group_gate`, `group_semantics`, `feature_semantics`, `unit_semantics`, `edge_semantics`, `group_slab_norms`, `forward`, `sample_posterior`, `log_likelihood`, `log_prior`, `elbo_draws`, `run_grouped_acceptance_tests`（旧版函数） | 重点核验 gate conventions、role permutation、prior/initialization |
| BNN training | `bnn_train.py`, `train_grouped_bnn`, `train_grouped_bnn_fast` | Nov 5 snapshot，warmup all-on、Adam、posterior samples |
| BNN MCMC | `bnn_mcmc.py`, `run_bnn_mcmc`；旧 MH、elliptical slice sampling versions | Nov 5 snapshot function 为 coordinate-wise ESS；报告的 MH reference 要找实际入口 |
| BNN metrics | `bnn_metric.py` (Nov 5 附件 `bnn_metric(7).py`), `bernoulli_js`, `_skl_grid`, `kde_skl_1d`, `predict_draws`, `function_metrics` | Nov 5 文件头列 Active SKL, Zero JS, MSE/R², TPR/FPR, AUROC/AUPRC, active-unit count, network/path density, stability/Kuncheva；检查所有实际定义 |
| Simulation/experiments | `experiment_utils.py`, `simfun.py`, `dss_lvr_fast_nonlinear_playground.ipynb`, `iaf_ordering_depth_test.ipynb` | 9 月 pilot/ordering test；最终 09/24 simulator package 和 actual runner 待定位 |
| Manuscript | `main.tex`, `appendix.tex`, `experiments.tex`, `math_commands.tex`, `Figures/`, `main.pdf`, `RAT-Flow.pdf`, `NF_for_spike_and_slab*.pdf` | AAAI/ICLR 同名文件可能在不同 manuscript 目录；不要按名覆盖 |
| Figure overview | `ratflow_four_stage_overview(1).pptx`, `make_ratflow_overview(1).py` | 历史示意图，3×3 左到右 nodes |

### 8.2 已知实验路径、配置、历史输出

- `results/dss_lvr_highdim_pilot`：Sep 20 pilot，seed 400，n/p 和 probe 等配置依实际 notebook。
- `results/mlp_group_selection`（历史聊天也称 `result/mlp_group_selection`）：July group selection，历史 `mlp_group_selection.zip`；`stage1__stacked__edge_group__normalized_requ__h5x5`。目录单复数需要核对。
- 历史 posterior draw 比较 `data/plot_draws/n160p100/last/seed_*`、`data/plot_draws/n160p100/mcmc/seed_*`，HPC `outputs_lastflow/n160p100_input/simple/seed_*`。早期讨论 seed 434,451,452,455,456,461,488,491,498 只为已有 draw recovery/图示线索；不代表全部 seeds。
- AAAI figure 草稿 `Figures/fig1_true_active_joint_density.png`, `fig2_true_active_marginal_density.png`, `fig3_true_zero_marginal_density.png`, `fig4_pip_recovery.png`；主稿示意 figure 是否仍使用这些名称待查。
- ICLR baseline seeds 561–580（9 月设计讨论），20 replicates；最终 raw manifests、MCMC seed 569 selected plot、baseline/paired-product/low-SNR/p4000 outputs、外部 baselines adapters（SS-GL/SS-GHS 曾被要求修复）需要确认。
- AAAI rebuttal 表 preview `AAAI27_rebuttal_table_MH_updated_preview.pdf`（10/30），seed 400 行；实际 experiments for correlation rho=.25,.5,.75、Gaussian baseline/weak signal/low SNR/high-dimensional、binary/count、real-data datasets、K depth 和 training schedule 必须从 manifest/results/logs 定位，尚无完整文件树。

### 8.3 需要优先核对的版本

| 附件原名 | 时间 | 意义 |
|---|---|---|
| `model2(20260920-180251).py` | 2026-09-20 | highdim pilot 前后旧版 |
| `model2(20260921-120244).py`, `bnn_train(20260921-120223).py`, `bnn_mcmc(10).py`, `bnn_metric(4).py`, `experiment_utils(4).py`, `simfun(10).py` | 2026-09-21 | MLP failure 用户提交的相关文件名（聊天摘要） |
| `model2(20260921-122425).py`, `bnn_train(20260921-122424).py`, `dss_lvr_fast_nonlinear_playground(2).ipynb` | 2026-09-21 | failure 后新的 pilot 附件；可读取片段 |
| `model2(20260923-142300).py` | 2026-09-23 | 实验阶段更新，旧版本 |
| `model2(20261013-084315).py` | 2026-10-13 | 较晚 BNN 快照，未完全读取 |
| `model2(20261105-033736).py`, `bnn_train(20261105-033751).py`, `bnn_mcmc(20261105-033751).py`, `bnn_metric(7).py` | 2026-11-05 | 最新恢复代码；已读模型和训练关键段落、MCMC/metric 开头，非已确认 Git HEAD |
| `NF_for_spike_and_slab (9).pdf` | 2026-10-25 | 目前恢复的较晚 ICLR稿，报告最终 20-replicate table 与失败；与 11 月 rewrite 区分 |
| `RAT-Flow.pdf`, `main.pdf` (2026-10-25) | 2026-07-29 / 10-25 | AAAI 原始稿架构、基线结果；不含最终全部 rebuttal 扩展 |

### 8.4 建议 Codex 的 reconciliation 顺序（非自动执行指令）

1. 首先识别实际 repo、branch、commit、working tree、manuscript 目录及保存结果；若存在 `research/PROJECT.md`, `THEORY.md`, `STATE.md`, `ONGOING.md`, `DECISIONS.md`, `REPORT.md` 等研究文档，读取并与本文件对照（这些是用户计划的持久结构，未确认已存在）。
2. 定位 RAT-Flow accepted version、rebuttal、CRC 与 BNN code 版本。以 Git 证据区分 frozen old experimental version / latest development version；避免用新 decoder 重算旧指标后覆盖原实验。
3. 检查 group layout、`forward`、prior、gate（hard/surrogate/continuous）、threshold roles、slab initialization、training schedules、posterior estimators 的一致性。按本文件的已知冲突逐项标注，而非默认修复。
4. 核验旧结果的 CSV、draws、manifest、time、seed、chain diagnostics 和完整输出文件名；若已存在，不重跑。先导出可用现状和 gap；如缺失，注明不可恢复而非猜测。
5. 只有在用户确认目标模型/必要比较后，进行增量数学验证和实验；优先小规模 test，再昂贵 runs。记录版本、配置、科学结论与未决问题到 Git。不要把 migration notes 直接当作代码修改要求。

## 9. Knowledge Gaps and Migration Notes

### 9.1 实际检索覆盖程度

本次通过当前项目的可见历史摘要、既有项目记忆、按指定研究主题检索到的个人历史对话摘录、Project/Library 中同项目的历史附件，以及本项目基础文献恢复。**没有一个可枚举并打开全部旧聊天的完整导出接口，未逐一取得以下精确标题的完整原聊天。** 内容与标题的归属按研究语义映射，不能保证对每个聊天的逐句覆盖。对于文件，优先使用有来源项目标记的历史附件，排除了其他研究 Project 的结果；几份搜索结果没有 raw-byte 授权，仅能读取索引文字；没有假装已下载或检查全部原文件。本次未访问实际 Git repository 或重新运行程序。

| 用户指定 chat | 实际覆盖 | 仍缺 |
|---|---|---|
| NF24-AAAI | 较详细：7 月稿、10 月原稿、代码/数据 supplement 函数表及较早 project 讨论；RAT-Flow 公式、原 100-seed 实验与稿件决策 | 原完整 chat、正式 supplement 原始 runner/数据 manifest、最终提交 exact commit |
| NF28-experiment1 | 较详细：9 月 user/assistant 摘录、shallow benchmark 稿件与指标、7 月 group discussion 摘要、MCMC/metric 新快照 | exact chat 全文、raw draws、全部浅层实验/diagnostics、MCMC label matching |
| NF29-experiment2 | 较详细：MLP failure 用户摘录、历史诊断、pilot notebook 与 Nov model/trainer、final 20-replicate main tables | exact chat 全文、旧错误 traceback、实际新 DGP package、最新 collapse experiments 和日志 |
| NF30-ICLR | 较详细：9/10 月稿件、9 月写作决策、完整三份 11 月保存的 review 摘录 | exact chat 全文、最终 supplement/response、实际 venue decision |
| NF31-NN revise | 较详细：11/03、11/05、11/06 多个 method drafts，11/05 code snapshot，明确数学/代码版本差异 | exact chat 全文、最终选定 convention、任意 threshold assignment 与 dependent slab 实现、新实验数值 |
| NF32-AAAI rebuttal | 较详细：五份官方及 AI 评审汇编、10/31 一份长回复草稿、原稿与数值对照 | 其余最终 author responses、confidential comment、证明/修改最终版、完整追加实验输出 |
| NF33-AAAI Montreal | 较详细：12/02 接收信、申请表文字、之前讨论及用户最新 volunteer 问题 | exact chat 全文、volunteer scheduling 官方答复、申请/资助/注册/CRC/行程完成状态 |

### 9.2 可迁移的主要证据文件

这些名称用于新 Workspace 或 Codex 从用户有权访问的原资料中定位核验，**不是**要求下载或公开内部评审。对评审仅保留与作者研究有关的总结，不包含无关个人信息、完整 reviewer 原文、凭据。下列时间为附件创建/保存时间，可能不同于论文实际提交/评审发生时间。

| 证据 | 作用 |
|---|---|
| `Dinh 等 - 2017 - Density estimation using Real NVP.pdf`，§3.1–3.5 | Project 基础文献，change-of-variables、coupling、Jacobian、composition |
| `Rezende和Mohamed - Variational Inference with Normalizing Flows.pdf`，§2–4 | Project 基础文献，reparameterization、flow VI、ELBO；非本项目独立实验结果 |
| `RAT-Flow.pdf` (2026-07-29)；`main.pdf` (2026-10-25), pp.2–7 | LVR-DSS/RAT-Flow 架构、原稿 smoothing 与五环境基准；本文 §3.1–3.2、§5.5 |
| `粘贴的文本 (1)(20260910-034647).txt`；`粘贴的文本 (2)(5).txt` (2026-09-24) | 9 月 group-level representation、BNN role-aware IAF、smooth map；历史稿 |
| `粘贴的文本 (1)(20260926-112014).txt`；`NF_for_spike_and_slab (8).pdf` (2026-09-26) | 投稿前后实验/方法稿；版本需与 later PDF 对比 |
| `NF_for_spike_and_slab (9).pdf` (2026-10-25), pp.5–9 | ICLR 原稿 method、MLP DGP、Table 1/2、shallow fidelity；表格文字已经读取，未重新计算 |
| `dss_lvr_fast_nonlinear_playground(2).ipynb` (2026-09-21) | 非线性 simulator、train_fast 与配置线索；恢复片段非完整运行记录 |
| `aaai27_complete_reviews.tex` (2026-10-26)；`粘贴的 Markdown (1).md` (2026-10-24) | AAAI official review & AI review，问题和原 timing criticism、历史 author feedback constraints |
| `粘贴的文本 (1)(20261031-011105).txt` | AAAI rebuttal draft，最新能直接确认的数值、MFVB-DSS、depth/runtime/confounded pilot 与未填 placeholder |
| `AAAI27_rebuttal_table_MH_updated_preview.pdf` (2026-10-30) | 仅恢复部分 preview 文本，提示 seed 400 pilot 与 MCMC timing；非已核验最终表 |
| `粘贴的文本 (1)(20261103-142942).txt`, `粘贴的文本 (1)(20261105-071237).txt`, `粘贴的文本 (1)(20261105-202740).txt`, `粘贴的文本 (1)(20261106-054724).txt` | 多个 NN revision method drafts；11/05 20:27 incoming 版本 vs 11/06 outgoing 版本；11/06 全部 166 行文本已读 |
| `model2(20261105-033736).py`, `bnn_train(20261105-033751).py`, `bnn_mcmc(20261105-033751).py`, `bnn_metric(7).py` | 11/05 BNN 代码快照关键段落；与理论一般化的差距；未执行测试 |
| `粘贴的 Markdown (1)(1).md` (2026-11-14) | ICLR 三份 reviewers 的意见（review dates Oct/modified Nov 6）；完整 114 行文字已读；未获得最终 decision |
| `粘贴的文本 (1)(20261202-100837).txt` | AAAI 正式接收通知和参会申请/讨论存档，CRC、registration、poster/video dates；本文仅保留相关事项 |

### 9.3 核心未决问题与信息冲突的保护条款

- **统计目标**：硬 DSS posterior、finite-smoothing surrogate posterior、exact-zero smooth gate 作为正式 prior 的 posterior 必须区别；PIP event 相同不代表 posterior 一致。
- **版本**：9 月/10 月/11 月 BNN 稿、incoming/outgoing gate、单/多 threshold、group density 与旧 experiment metrics，均需实际 reconciliation。Nov 5 标准 Normal prior 不能写成已实现 joint slab。旧 ReLU surrogate 极限存在明显不匹配。
- **实验**：旧 AAAI active SKL .3706 与 rebuttal .0678 不混合；K=64 vs K=68、HPC vs local time、single chain vs eight chains、rebuttal pilot vs aggregate 都待核对。BNN early n=2000/600/p=50 plans 已有更新，保留最终 source package 优先级；不能把拟议的 fit count 当作完成结果。
- **失败**：low-SNR 与 p=4000 collapse、paired-product support/function gap、ICLR baselines 近全选/近全关，都是真实报告的未解问题；fan-in initialization 的历史 pilot 诊断不是普适修复。
- **稿件状态**：AAAI-27 已接收，但尚未确认 CRC 提交；ICLR 投稿并获严厉评审，未确认最终决定。未读到的 reviewer responses 或证明必须从实际文件恢复，不补造。
- **权限和保密**：迁移只保留用户研究相关资料和本人项目的工作信息；对未公开 manuscript/peer review、合作方拥有的数据或真实数据集，用户应遵守所属机构/会议政策，勿将受限原文件、私密数据或凭据放进公开 Repository。本文件不包含密钥、密码、完整个人邮件、私人证件或病人记录。

### 9.4 新 AI 开始继续研究时最重要的事情

首先确认用户是在讨论哪条主线。若问题涉及 AAAI，优先以 accepted RAT-Flow、最终 rebuttal commitments 和 CRC actual source 为依据；若涉及 BNN，优先厘清最新数学 prior/gate 与实际 implementation，并把 ICLR 失败视为当前研究问题而非已经结束的论文故事。查到 Git 与本文件冲突时，记录出处及时间、区分新旧目标，不擅自修订用户已经确定的科学决定。这个项目的关键价值在于从可解释的连续潜表示出发，将 Bayesian uncertainty、结构稀疏与复杂模型的计算推断统一起来；后续探索应保持这一研究逻辑，而不局限于将某一旧代码实现优化到更快。
