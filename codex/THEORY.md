# 数学基础与实现对应

## 连续潜表示与 DSS

设 $U_j$ 为连续 slab，$V_j$ 为局部门控，$\tau$ 为共享阈值，$Z_j=\mathbf 1(V_j>\tau)$，$\beta_j=S_\lambda(U_j)Z_j$。代码符号 `s,u,t` 分别映射到 $U,V,\tau$。若 slab 无零点原子、独立于 $(V_j,\tau)$，且 $V_j$ 独立于阈值，给定 $\tau=t$ 时

$$\mathcal L(\beta_j\mid \tau=t)=F_V(t)\delta_0+(1-F_V(t))\Pi_S.$$

在 $V_j$ iid 的条件下，给定 $\tau$ 的 states 独立，积分共享阈值可诱导 prior dependence。若 $F_V$ 连续严格递增且 $\tau\sim F_V$，则 $1-F_V(\tau)$ 为均匀分布。反向的分位数构造可给定 sparsity-rate hyperprior，当前模型主要用独立标准正态潜先验。对 ReLU 系数映射，active slab 是正 margin 与 slab 的乘积，尾部和尺度须按该模型解释。

设 $\xi=(U,V,\tau)$，$\pi(\xi\mid\mathcal D)\propto L(g(\xi);\mathcal D)\pi_0(\xi)$。系数后验是 $g_\#\pi$，允许点质量。训练在连续空间，用 diagonal Gaussian $q_0$、双射 $T$、$\log q(T(z))=\log q_0(z)-\log|\det J_T(z)|$ 及

$$\mathrm{ELBO}=\mathbb E_q[\log L(g(\xi);\mathcal D)+\log \pi_0(\xi)-\log q(\xi)].$$

共享阈值产生的 margin dependence 在 latent mean-field 中仍然存在。一般情况下交叉协方差是 $\operatorname{Cov}(V_j,V_k)-\operatorname{Cov}(V_j,\tau)-\operatorname{Cov}(V_k,\tau)+\operatorname{Var}(\tau)$。独立的潜坐标只留下阈值方差。PIP 和 joint inclusion 要按对应联合样本中的事件估计。

## RAT-Flow 与实验用目标

- [标量 model.py](../Python/model.py) 的 `Semantic` 固定另外两块，对目标块做 $\exp(a)\odot x+b$，log determinant 为该块 log scale 之和。HEAD 的 `Flow` 每 cycle 按 `s,u,t`（slab、activation、threshold）更新三块。历史稿可见 activation-first 图式，应按实验实际代码描述顺序。当前 `K_q+K_g` 只决定单一 flow 的 cycle 数，普通 affine 按奇偶 mask，更细 partition 用五块，等 cycle 数的变换次数有差别。
- `RelaxedSAS` 的 sigmoid 路径用 $s\,\sigma((u-t)/T)$ 计算 Gaussian、Poisson 或 logistic likelihood，$T$ 是代码配置中的训练温度 `tau`。推断报告用 $s\,\mathbf 1(u>t)$ 与同一事件的 PIP。ReLU 及 group ReLU 分支另有各自映射。有限温度训练与 hard decoder 是不同统计步骤。当前 [stagewise trainer](../Python/framework.py) 经 Adam、plateau 与 learned checkpoint score 选择保存的 fit。固定温度的 `paper_full` 和降温的 `pilot` 见 [STATE](STATE.md)。
- [ESS](../AAAI27_rebuttal_verified/r/run_fast_ESS_original.R) 的系数是 ReLU margin 乘 slab，PIP 是 $\Pr(|\beta_j|>\texttt{beta\_eps})$。[硬 DSS MH](../test/AAAI/run_mh_hard_dss.R) 用 $\mathbf 1(V>\tau)$。Rebuttal 的 RAT 对 ESS 属于跨目标诊断。`mfvb` 指独立 Bernoulli 点质量和 Gaussian slab 的 conventional MFVB，Gaussian 分支有 variational EM，Poisson/logistic 用 Adam 路径，另有 latent diagonal Gaussian control。EM 学习的 inclusion rate/slab variance 与标准正态随机阈值模型有不同先验含义。[MFVB 实现](../AAAI27_rebuttal_verified/rebuttal27/mfvb.py)

## BNN 中已见实现与统计量

- [model2.py](../Python/model2.py) 的 `MultiLayerGroupLayout` 支持 `feature_group`、`unit_group`、`feature_unit_induced_edge`。单一选择模式共享一个阈值，combined 共享 feature 和 unit 两个阈值。它用 normalized-ReQU $m_+^2/(\rho^2+m_+^2)$ 或 exact-zero smooth step，后者在 $m\le0$ 为 0、$m\ge\delta$ 为 1，过渡段是 $\sigma\{\delta/(\delta-m)-\delta/m\}$。两者的 support event 均为 $m=V-\tau>0$，正区间幅度与 likelihood 各有定义。
- `GroupedMLPDecoder.forward` 在输入和每层 ReLU activation 处各乘相应 primitive gate，末层输出加自由截距。对于节点 gate 矩阵 $D_m$，这等价于下一层 weight 按 column 乘 $D_m$，bias 保留原值。这个 outgoing 函数等价性适用于任意此类逐节点 gate。使用 ReLU 正齐次性可得到某些 incoming 的函数表达，参数分布和非零计数仍取决于约定。硬 indicator 幂等，连续 gate 通常会因重复施加而衰减。
- `group_scalar_indices` 的 unit 元数据实际包括 incoming row、bias 与 outgoing column。unit slab strength 用含 bias 的 incoming norm 乘 outgoing norm，combined group norm 有单独定义。报告的 induced edge 用两端 active 的交集（输出边只取 source），其 strength 乘两端 gate。路径密度按每个 draw 相乘各层 active-node fraction 后再平均，适用当前全连接 MLP。以上统计量与 outgoing effective-weight nonzero count 需分别标明。
- `StackedIAF` 使用 MADE 一次前向产生一层 affine 参数，其三角 logdet 是 log scale 之和。`cyclic3` 的角色顺序为 $(U,V,\tau),(V,\tau,U),(\tau,U,V)$，另有 six permutations、generic 和 identity/mean-field 选择。这里的 $K$ 是 IAF 变换数。full/light-attention spline 是 [早期稿件](../file/methid.tex) 和历史 ablation 的另一条架构线。
- [BNN trainer](../Python/bnn_train.py) 先 all-on warmup，随后用当前 smooth gate 的 ELBO。`GroupedBNNVI` 的 latent prior 为 $N(0,I)$，多层 `auto` 用 fan-in q0 slab 初始化 $\mathrm{SD}=0.1\sqrt{g^2/\mathrm{fan\mbox{-}in}}$（hidden $g^2=2$，output $g^2=1$，bias 默认 0.02，有 log-SD clamp），浅层 `auto` 沿用 legacy。likelihood 有 Gaussian、二分类、Poisson、multiclass 分支，属于实现覆盖范围，数值表现取决于实验。
- [BNN MCMC](../Python/bnn_mcmc.py) 当前入口是 coordinate-wise ESS，可运行多链并计算 split-R-hat/ESS，调用同一个 decoder likelihood。[BNN metrics](../Python/bnn_metric.py) 的浅层 recovery 检查 decoder signature，对 truth-active 的 active draws 中 slab strength 做 KDE SKL，对 truth-inactive 的 inclusion probabilities 做 Bernoulli JS。unit 按 active 和 effective strength 排位。历史浅层论文的 MH protocol 需要独立溯源。

BNN Poisson 分支在静态核验中另见一个边界差异。指数项将 predictor 截断至 $[-20,20]$，$y\eta$ 项使用原 predictor。超出区间时两个项采用的 log-rate 不一致。当前 BNN 结果以 Gaussian 为主，实际影响未测定。

## 通用分组与尚未落实的模型族

11 月草案的一般式为 $\Theta_j=S_{\lambda_j}(U_j)\prod_{k:j\in\mathcal G_k} A(V_k-\tau_{r_k})$，空积为 1。允许重叠 groups、任意 threshold assignment $r_k$ 与相关 slab。若 $V$ 的各坐标独立并独立于 $\tau$，$q_k(t)=1-F_k(t)$，则不同 primitive states 的 prior covariance 为 $\operatorname{Cov}_\tau(q_k(\tau_{r_k}),q_l(\tau_{r_l}))$。同阈值时两函数同向单调而协方差非负，独立阈值时在该条件下为零。该结果是 prior 性质。重叠时，某 group 开启、该组内至少一个参数非零与某 weight 可用是不同事件。

记忆中的 group-Lasso slab 例子是 $B\mid s\sim N(0,sI_d)$、$s\sim\operatorname{Gamma}((d+1)/2,\lambda^2/2)$（shape-rate），边际密度核为 $\exp(-\lambda\|B\|_2)$。共享尺度可产生幅度依赖。任意 $r_k$、该 slab 先验及 hard/smooth posterior 误差证明属于 [ONGOING](ONGOING.md)。现有的 scalar `group_relu`、BNN 两阈值与 metadata overlaps 是具体实现线索。
