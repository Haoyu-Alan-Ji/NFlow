# 数学基础与实现对应

## 连续潜表示与 DSS

设 $U_j$ 为连续 slab，$V_j$ 为局部门控，$\tau$ 为共享阈值，$Z_j=\mathbf 1(V_j>\tau)$，$\beta_j=S_\lambda(U_j)Z_j$。代码符号 `s,u,t` 分别映射到 $U,V,\tau$。若 slab 无零点原子、独立于 $(V_j,\tau)$，且 $V_j$ 独立于阈值，给定 $\tau=t$ 时

$$\mathcal L(\beta_j\mid \tau=t)=F_V(t)\delta_0+(1-F_V(t))\Pi_S.$$

在 $V_j$ iid 的条件下，给定 $\tau$ 的 states 独立，积分共享阈值可诱导 prior dependence。若 $F_V$ 连续严格递增且 $\tau\sim F_V$，则 $1-F_V(\tau)$ 为均匀分布。反向的分位数构造可给定 sparsity-rate hyperprior，当前模型主要用独立标准正态潜先验。对 ReLU 系数映射，active slab 是正 margin 与 slab 的乘积，尾部和尺度须按该模型解释。

设 $\xi=(U,V,\tau)$，$\pi(\xi\mid\mathcal D)\propto L(g(\xi);\mathcal D)\pi_0(\xi)$。系数后验是 $g_\#\pi$，允许点质量。训练在连续空间，用 diagonal Gaussian $q_0$、双射 $T$、$\log q(T(z))=\log q_0(z)-\log|\det J_T(z)|$ 及

$$\mathrm{ELBO}=\mathbb E_q[\log L(g(\xi);\mathcal D)+\log \pi_0(\xi)-\log q(\xi)].$$

共享阈值产生的 margin dependence 在 latent mean-field 中仍然存在。一般情况下交叉协方差是 $\operatorname{Cov}(V_j,V_k)-\operatorname{Cov}(V_j,\tau)-\operatorname{Cov}(V_k,\tau)+\operatorname{Var}(\tau)$。独立的潜坐标只留下阈值方差。PIP 和 joint inclusion 要按对应联合样本中的事件估计。

## RAT-Flow 与实验用目标

- [标量 model.py](../Python/model.py) 的 `Semantic` 固定另外两块，对目标块做 $\exp(a)\odot x+b$，log determinant 为该块 log scale 之和。当前 `Flow` 每 cycle 按 `s,u,t`（slab、activation、threshold）更新三块。历史稿可见 activation-first 图式，应按实验实际代码描述顺序。当前用 `K_flow` 指定单一 flow 的 cycle 数，各变量共用一个潜阈值，普通 affine 按奇偶 mask，更细 partition 用五块，等 cycle 数的变换次数有差别。
- `RelaxedSAS` 的 sigmoid 路径用 $s\,\sigma((u-t)/T)$ 计算 Gaussian、Poisson 或 logistic likelihood，$T$ 是代码配置中的训练温度 `tau`。推断报告用 $s\,\mathbf 1(u>t)$ 与同一事件的 PIP。ReLU 及 group ReLU 分支另有各自映射。有限温度训练与 hard decoder 是不同统计步骤。当前 [stagewise trainer](../Python/framework.py) 经 Adam、plateau 与 learned checkpoint score 选择保存的 fit。当前 `paper_full`、`pilot` 的温度和训练预算 见 [STATE](STATE.md)。
- [ESS](../test/AAAI/run.R) 的系数是 ReLU margin 乘 slab，PIP 是 $\Pr(|\beta_j|>\texttt{beta\_eps})$。[硬 DSS MH](../test/AAAI/run_mh_hard_dss.R) 用 $\mathbf 1(V>\tau)$。Rebuttal 的 RAT 对 ESS 属于跨目标诊断。`mfvb` 指独立 Bernoulli 点质量和 Gaussian slab 的 conventional MFVB，Gaussian 分支有 variational EM，Poisson/logistic 用 Adam 路径，另有 latent diagonal Gaussian control。EM 学习的 inclusion rate/slab variance 与标准正态随机阈值模型有不同先验含义。[MFVB 实现](../Python/ratflow/mfvb.py)

## DSS-LVR BNN 的参数与结构

[Layout 与 Decoder](../Python/bnn/model.py) 使用 $\xi=(U,V,\tau)$，三块维度分别为 $J,G,R$，先验为独立标准正态。令 $m_k=V_k-\tau_{r_k}$，则

$$\Theta_j=s_j(U)\prod_{k:j\in\mathcal G^k}\frac{(m_k)_+^2}{\rho^2+(m_k)_+^2}.$$

- $s$ 接收完整的 $U$ 并返回 $J$ 个值。本轮取恒等映射和 $\rho=1$。每个参数与组的成员关系只计一次，重叠组的门值相乘，空积为 1。
- 先列参与门控的节点，再列额外的标量参数组。层、节点与标量索引从 0 开始，长度为 $G$ 的 $r$ 按论文取 $1,\ldots,R$，在解码器中转换一次。相同 $r_k$ 只共享阈值，每组保留自己的 $V_k$。
- 输入为第 0 层。节点组仅含该节点的全部出边权重。纯节点结构将权重列的门值提到输入或上一层 ReLU 输出上乘一次，保留偏置和截距。存在额外参数组时直接对标量施加乘积。旧版 unit 元数据中的入边和偏置不属于出边组。

[单一复合 IAF](../Python/bnn/flow.py) 逐层轮换 $(U,V,\tau),(V,\tau,U),(\tau,U,V)$，每层 MADE 的三角 log determinant 为各坐标 log scale 之和。[训练](../Python/bnn/train.py)先将门全部打开，再优化连续门控下的 ELBO。多层权重的初始变分标准差按 $0.1\sqrt{g^2/\mathrm{fan\mbox{-}in}}$ 设定，隐藏层 $g^2=2$、输出层 $g^2=1$，偏置的初始变分标准差为 0.02，均受 log-SD 边界约束。先验与变分初始化分开。[逐坐标椭圆切片采样](../Python/bnn/mcmc.py)复用模型似然，保留多链诊断。

[后验统计](../Python/bnn/metrics.py)以 $m_k>0$ 定义组开启，函数预测保留连续幅度。两个输入同次开启的比例与跨数据重复中两项 PIP 均超过 0.5 的比例分别计算。独立标准正态先验下，共享阈值时联合开启等价于阈值在三个坐标中最小，概率 $1/3$。独立阈值时概率为 $1/4$。这两个概率均只描述先验。更一般地，若各 $V_k$ 相互独立且独立于 $\tau$，令 $q_k(t)=1-F_{V_k}(t)$，则不同组开启状态的先验协方差为 $\operatorname{Cov}_\tau(q_k(\tau_{r_k}),q_l(\tau_{r_l}))$，共享阈值时非负。

诱导边要求权重所属组和两端节点开启，输出节点与未门控节点视为常开。结构可用性与有效权重非零、特定样本的 ReLU 响应分别解释。纯节点全连接网络按每次抽样的各层开启比例乘积计算路径密度，存在额外参数组时逐层累计可用路径数。

[历史讨论](ONGOING.md#nf31-nn-revise--通用先验门控和计数)中的 group-Lasso slab 取 $B\mid s\sim N(0,sI_d)$、$s\sim\operatorname{Gamma}((d+1)/2,\lambda^2/2)$（shape-rate），边际密度核为 $\exp(-\lambda\|B\|_2)$。本轮实验不采用该先验。

### 小样本实验的可选门

[小样本入口](../experiments/bnn/small_n/engine.py)设置 `gate_type="smooth_step"`、`gate_scale=1` 和零预热。该门在 $m\le0$ 时为零，在 $m\ge\delta$ 时为一，中间为 $\operatorname{sigmoid}(\delta/(\delta-m)-\delta/m)$。门宽 $\delta$ 与默认 normalized ReQU 的尺度共用配置字段。两种门均以 $m>0$ 定义结构开启。初始 IAF 为恒等时，输入开启率由独立正态位置差除以差的标准差后取标准正态 CDF 得到。训练后按同次联合抽样计算。

## 配对实验的方差份额

[生成器](../experiments/bnn/design.py)用二维 Gauss–Legendre 积分确定各对分量 $h_k$ 的总体均值 $\mu_k$ 和方差 $v_k$。令 $b_k=v_k/\sum_i v_i$、$w_k(t)=(1-t)/5+tb_k$，则

$$g_t=\sum_k\sqrt{w_k(t)}\,(h_k-\mu_k)/\sqrt{v_k},\qquad f_t=1.5\,(g_t-\bar g_t)/\mathrm{sd}_n(g_t).$$

$t=1$ 时 $g_1=(\sum_k h_k-\sum_k\mu_k)/\sqrt{\sum_k v_k}$，全样本中心化和缩放后与旧信号相同。全样本统计量只用于定义真值。实测分量方差在 $f_t$ 的尺度上计算，加上两倍非重复分量间协方差之和等于 $2.25$。

## 同质交互与函数投影

[同质生成器](../experiments/bnn/homogeneous/design.py)令 $T_k=X_{2k-1}X_{2k}$，$L=T/\sigma_T$，$\sigma_T=25/12$。96 阶二维 Gauss–Legendre 积分给出 $b=E[T\sin T]/E[T^2]=0.05350510007218$、$d=\sqrt{E[(\sin T-bT)^2]}=0.65412627924820$。$D=(\sin T-bT)/d$ 与 $L$ 总体正交，两者均值为 0、方差为 1。

$$f(X)=\frac{1.5}{\sqrt5}\sum_{k=1}^5\left[\sqrt{\alpha}L(T_k)+\sqrt{1-\alpha}D(T_k)\right].$$

固定总体缩放，五对均为同一奇函数，给定任一单列时信号条件均值为零。标准化后的 $T+\gamma\sin T$ 对应 $\alpha=\sigma_T^2(1+b\gamma)^2/[\sigma_T^2(1+b\gamma)^2+\gamma^2 d^2]$。纯正弦仍有约 2.82% 的乘积成分。只有 $\alpha=0$ 才单独保留正交剩余项。

[联合投影](../experiments/bnn/homogeneous/projection.py)在相同的测试行上对真值和固定后验预测分别回归到截距与全部十个基函数。系数衡量该方向的幅度，有限样本基底不严格正交，系数比不等于解释方差。旧五档用各自的 $z_k$、$\rho_k=E[z_kL_k]$ 与 $D_k=(z_k-\rho_kL_k)/\sqrt{1-\rho_k^2}$，保留旧全样本变换。投影不用于打分。另用带噪训练响应拟合含截距和五个已知真乘积的 OLS，在测试行上对无噪声真值打分。该参照知道真配对，没有从全部候选乘积中筛选。

## DSS-LVR 的条件引导、预测分解与总体投影

[输出层引导](../experiments/bnn/recovery/conditional.py)沿用恒等 slab、固定 $\sigma^2=1$ 与完整联合 IAF。取输出层原始权重与截距为 $u$，其余为 $Z$，训练设计 $H=[g_2h_2,1]$。用上三角 $R^\top R=I+H^\top H$，$m=(R^\top R)^{-1}H^\top y$，$L=R^{-1}$。CP 令 $w=(1-t)m+[(1-t)L+tI]u$，在原 IAF 的 log q 上减去 $\sum_j\log((1-t)/R_{jj}+t)$。按变换后的 $w$ 计算原似然与先验。仅当 $t=0$ 且 $q(u\mid Z)=N(0,I)$ 时输出才是精确条件后验，恒等 IAF 的单位残差起点满足该条件，后续联合学习没有此保证。Unit 用相同起点但不变换。同状态 $t=1$ 是即时退出读数，不能代替独立训练的 Unit。

[方向与分歧](../experiments/bnn/recovery/diagnostics.py)在固定行集上以 $S=\|P\mu\|/\sqrt n$ 和 $P\mu/\|P\mu\|$ 描述跨抽平均预测的幅度和方向。$P$ 为去均值投影。逐抽均方误差等于平均预测的响应 MSE 加固定输入处的平均抽样方差。后者精确分成抽样函数跨行均值的方差与各自去均值后跨网络的平均方差。仅需二阶矩存在。完整训练集的高斯 ELBO 由此恢复，分母为抽样数。近零幅度时方向不可靠。

[总体投影](../experiments/bnn/recovery/projection_math.py)在独立均匀分布上以正交归一 Legendre 乘积为基。$c_\alpha,a_\alpha$ 分别是真值与固定 500 抽平均预测的系数。真值阶能量占比按 $c_\alpha^2/F$ 求和，已学净贡献按 $(2c_\alpha a_\alpha-a_\alpha^2)/F$ 求和，$F=2.25$。另计常数误差和未覆盖净贡献。六维全取十阶以内的项，20 维只取单变量和真配对内项，不能称为完整分阶。独立 Sobol 重随机化组交叉乘积用于估计系数平方。这与旧同质交互的有限样本联合回归投影口径不同。

## 自适应 Legendre 估计与撤掉教师后的训练

[独立训练字典](../experiments/bnn/poly_transfer/basis.py)使用 $\psi_r=\sqrt{2r+1}P_r(x/2.5)$。每个 D 有 $20D+190D(D-1)/2$ 个非恒定项，全部单列和所有 $j<k$ 内取正次数且总次不超过 D。截距自由。每折独立中心化、缩放并重走 1→2→3→4→6，与截距和冷启动六阶比较带噪折外 MSE。旧项保留但联合重估，六阶含五阶。还原到总体正交坐标后，组能量是均值函数系数平方和。投影上限、后验二阶矩和后验纳入率是不同对象。

P1 为 MSE 加岭惩罚。P2 复用传统点质量加高斯 slab 的 Gaussian Adam 变分 EM 目标、单启动 700+10 步、30 次 M 步，读出纳入率乘条件均值。P3 取同折同级 P2 为起点，在独立标准正态先验下，以单阈值的标量联合 RAT-Flow 做四个 s/u/t 循环，训练温度 0.075，64 抽，第 25 步固定读出 5,000 抽的 $S(U)1(V>\tau)$ 均值。继承旧坐标、阈值和相容条件器。P2 的组 PIP 取独立项并集，P3 用同抽并集。Ridge 不定义 PIP。

[B1](../experiments/bnn/poly_transfer/starts.py)对估计能量最高的至多 24 组构造方向和分位折点，贪心放置至多 16 个 ReLU，第二层正向传递，按门后特征均值拟合读出。B2 从 M50 出发，用每步 256 个新辅助点、固定 256 个随机化联合正态基底，最小化平均网络对冻结估计的 MSE，100 步只动权重和偏置位置。B3 顺序执行 B1 和 B2。全部重建训练对象、优化器和训练流。无 CP 自更新 1 起只用原始 X、y。正式选 B2，常量估计退回 M50 或普通 CP。

[多项式 CP](../experiments/bnn/poly_transfer/guided.py)沿用上节残差变换与联合密度修正。C1 在训练点用 $y_\lambda=(1-\lambda)y+\lambda\hat g$。C2 在同一 Z 下把原设计和新点设计按 $1-\lambda$ 与 $\lambda n/256$ 加权，设堆叠设计为 H、标签为 z、权重矩阵为 W，则 $R^\top R=I+H^\top WH$，$m=\mathrm{solve}(R^\top R,H^\top Wz)$。辅助目标是负加权平方损失的一半减 KL，不能与自然数据 ELBO 横比。仅 t=0 且条件残差为独立标准正态时得到该目标的精确条件抽样。第 20 步前后从满引导线性过渡到 40 步零引导，t 从 40 步的 0 增至 120 步的 1，之后原始模型和自然读出。正式只用 C2 与普通 CP 作对照。

## 固定分量监督、读出合并和受限优化（方案 6.2）

[教师与分组](../experiments/bnn/component_transfer/structure.py)沿用自适应 MFVB，组键为单列或无序列对与总次数。双列内保留所有非对称次数和带符号系数，组能量是还原总体坐标后预测系数的平方和。PIP、条件均值、条件标准差各自保留。监督用非零的均值分量，不做等方差拉伸。结构起点根据这些信息分配第一层的折点，随后两层均可调整。第二层的保护通道数限制了临时预测矩阵的秩。

[临时头](../experiments/bnn/component_transfer/prefit.py)令 $H_s$ 是抽样后的末层保护特征加末列常数，$Y$ 为不含教师截距的分量矩阵，$D=\operatorname{diag}(1,\ldots,1,0)$，$E_s=H_s A-Y$。以 $SM$ 归一，$G=\sum_s H_s^\top H_s/(SM)$，$B=\bar H^\top Y/M$。逐抽 Gram 包含特征波动。对每列误差平方和及列和误差平方同时使用相应岭惩罚，正规方程为 $(G+0.001 D)A=B$。固定特征时，$A\mathbf1$ 等于只用 $Y\mathbf1$ 回归所得的解。列损失通过两层隐藏位置的包络梯度起作用。单输出随机性的解析贡献只加一次，即按全部末层特征平方乘以独立输出基底方差，再加唯一截距方差。这里使用恒等初始流和独立输出残差，训练后不假定这种独立性。

在独立 4,096 点重解后，合并位置取 $A\mathbf1+\hat\beta_0 e_{\rm last}$，自由通道输出位置为零，保留原尺度。设计矩阵中截距在末列，模型中在首坐标。合并恒等只比较同一隐藏抽样下的输出位置，或使用完全相同的一份输出噪声。正式模型没有多项式预测支路。

[分阶段训练](../experiments/bnn/component_transfer/training.py)在单一原 ELBO 内先更新第二层自由行及其出边的位置和尺度，第 101 步扩至第二层及完整输出，第 201 步放开第一层、门、阈值和联合 IAF。截距归保护部分。Adam 按首次释放时点分别计步，仅裁剪当前活动梯度。早期保护依赖冻结的共享特征和恒等 IAF。它约束优化路径，不改变最终模型和先验。教师和变分拟合均使用训练数据，初始化依赖数据，不能据此保证后验正确。

[评价](../experiments/bnn/component_transfer/evaluate.py)沿用真配对十阶投影和跨独立积分组交叉乘积，另保留六阶内所有主项和配对的带符号投影。错配对误差是零真值项误差的子集。有限重复校正项可略小于零。按真系数方向的幅度为 $\langle a_d,c_d\rangle/\|c_d\|^2$，不含正交方向的误差，须与净贡献及总体分数合读。

## 持续多项式输入的条件模型

沿用方案 6.2 按变量支持和总次数组成的非零均值列 $G(X)$。同一训练集拟合 conventional MFVB 并冻结，教师截距单存，$G$ 保留有符号原尺度。[辅助网络](../experiments/bnn/poly_input/model.py)对 $\ell=1,2$ 令 $H_0=X$、$h_0=h_X$，

$$H_\ell=\operatorname{ReLU}\{W_\ell(h_{\ell-1}\odot H_{\ell-1})+A_\ell G+b_\ell\},\qquad F_\theta=W_3(h_2\odot H_2)+A_3G+b_3.$$

两个 $m\times K$ 矩阵和一个 $1\times K$ 输出矩阵均为无新门控的恒等 slab，接在原始 $U$ 后。全部进入独立标准正态先验、Gaussian 基底、六层联合 IAF 及一次 KL。新增位置以标准差 0.05 抖动。由正交性 $E_G=E\Vert G\Vert^2=\sum_{j\ne0}\hat\beta_j^2$，新增基底标准差取 $\max\{e^{-5},0.1\sqrt{c_\ell/\max(1,E_G)}\}$，$c=(2,2,1)$，原 M50 路径不变。没有单位系数的教师项。对 $r_\theta=F_\theta-\widehat g$、$r^*=f^*-\widehat g$，有 $F_\theta-f^*=r_\theta-r^*$，仅给出整体估计的修正解释。

[全程优化](../experiments/bnn/poly_input/training.py)为 $E_q\sum_i\log N(y_i\mid F_\theta(x_i,G_i),1)-\operatorname{KL}(q\Vert p)$。取消上一轮预拟合、临时头、分区与冻结。教师使用过相同训练响应，推断条件于估计特征，不含教师不确定性，不能据此主张联合后验校准。$G$ 可绕过输入门，原始 PIP 只覆盖原始支路。

[评价](../experiments/bnn/poly_input/evaluate.py)按 $V_{\ell j}>\tau_H$ 统计各抽样开启节点，$\bar N_\ell$ 为 500 抽均值，稀疏率为 $1-\bar N_\ell/m$，合计为 $1-(\bar N_1+\bar N_2)/(2m)$。第二层全关仍有直连，只关第一层也可使用 $A_2G$。只读 $F_\theta-A_3G$ 仍保留两层辅助输入，衡量现有预测的直连依赖，不能推出重训消融效应。
