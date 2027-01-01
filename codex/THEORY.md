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

## 三层门起点与高斯输出条件坐标

[实现](../experiments/bnn/persistent_cp/training.py)在普通抖动后对每层的 $\mu_V$ 统一加 $a_\ell-\mathrm{mean}_{j\in\ell}(\mu_{V_j}-\mu_{\tau(\ell)})$，$\ell=X,1,2$。输入共享一个阈值，两个隐藏层共用另一个。层内扰动、阈值和门尺度保持不变。零起点消除随机层均值偏移，旧 M50 则移动阈值。位置、事件 $V>\tau$ 的概率和 Smooth Step 连续出边乘子是三个量。

联合 IAF 给出 $(Z,u)$。只用当前抽样和训练行组成 $H=[h_2\odot g_2,1]$，输出截距在设计矩阵最后、在原网络向量首位。令 $A=I+H^\top H/\sigma^2=R^\top R$，$b=A^{-1}H^\top y/\sigma^2$。保持 $Z$，令 $w=(1-t)b+[(1-t)R^{-1}+tI]u$。全 Jacobian 为分块三角，$\log q(Z,w)=\log q(Z,u)-\sum_j\log[t+(1-t)/R_{jj}]$。以双精度分解和三角求解并保留对 $Z$ 的导数，按原坐标算一次似然和 KL。短程 $t=\mathrm{clip}((s-40)/80,0,1)$，全程 $t=0$ 覆盖最终预测与重载。仅当 $t=0$ 且 $u\mid Z\sim N(0,I)$ 时自动得到精确条件 $N(b,A^{-1})$。训练后联合流一般不满足此条件。固定模型和 ELBO 泛函下，可表达的变分族及优化路径均可能改变。

[集合核算](../experiments/bnn/persistent_cp/decompose.py)以 $F=\mathrm{Var}(f^\star)$ 归一化。$S$ 由输入 PIP 严格大于 0.5 确定，$k=|S|$ 含误选。$f_S=E[f^\star\mid X_S]$，$C(S)=\mathrm{Var}(f_S)/F$，$B(k)$ 是同规模最大覆盖率。独立输入下累加完全包含于集合的函数 ANOVA 分量，枚举前十列的全部子集，余列可填充。冻结含已变换输出层在内的 500 抽，仅关闭集合外输入，得 $\mu_S$。由条件正交性，

$$R^2_{\rm pop}(\mu_S)-1=[B(k)-1]+[C(S)-B(k)]-E[(f_S-\mu_S)^2]/F.$$

三项均非正。中项是同规模覆盖差，末项包含拟合、掩膜和有限抽样效应。三项不能解释为可追回的独立因果收益。完整预测仍能用集合外变量，不受这个上界约束。

## 原协议中结构门的尺度与两个阶段的目标

令 $m=V-\tau$，两个共享阈值分别用于 200 个输入和两层合计 40 个隐藏节点。归一化平方整流门（Normalized ReQU）为 $g_\rho=m_+^2/(\rho^2+m_+^2)$，$\rho=1$。Smooth Step 在 $0<m<\delta$ 取 $\operatorname{sigmoid}[\delta/(\delta-m)-\delta/m]$，两端外分别取零和一。$\delta=2$ 仅对齐在 $m=1$ 的半开值，两门的导数分别为 0.5 与 1。结构事件统一为 $m>0$，连续乘子作用于出边，隐藏非线性仍为 ReLU。

[原时钟](../experiments/bnn/gate_reproduction/training.py)在第 1–300 步用 $\mathbb E_q[\log p(y\mid X,U,g\equiv1)+\log p(U,V,\tau)-\log q(U,V,\tau)]$。第 301–2,000 步把似然中的全一门换回自然门 $g(V-\tau)$。两阶段似然前向不同。先验与联合密度始终保留，流、参数、Adam 状态和抽样流连续，读出另取 500 抽。旧版位置抖动保留，不再校准均值或干预输出层。

若三层节点数为 $x,h_1,h_2$，令 $W=xh_1+h_1h_2+h_2$。[旧版指标](../experiments/bnn/gate_reproduction/scoring.py)的参数密度按节点边际 PIP 严格大于 0.5 的计数算 $W/4420$，不含偏置。边密度按每抽开启数算同式再平均，路径密度按每抽 $xh_1h_2/80000$ 再平均。均不能用连续门乘积或层均值相乘替代。

## 2026-12-22 · 单门尺度和条件预测目标

在独立标准正态证据和阈值下，单个 margin M 服从 N(0,2)。独立单位方差 slab 乘门后的方差为 A=E[g(M)²]，局部敏感度为 B=E[g′(M)²]。原门为 M₊²/(1+M₊²)。Smooth Step 在 (0,δ) 上取 sigmoid(δ/(δ−M)−δ/M)，左段为 0，右段为 1。计算 A 时加上右尾概率。对两项相对误差的最大绝对值取最小，得到 δ≈2.78642。这是看过历史走势后提出的单门先验折中，不能推出联合梯度等价或预测最优。

六层角色排列的 affine IAF 使用严格前缀，log scale 为 c tanh(r/c)。在 (V,τ,U) 层，原均匀 MADE 到阈值的局部通道仅覆盖 223/240 个 V，末隐层可达 7 个通道。以每个角色边界 1 个或 8 个通道的固定宽度掩码对照。NADE 式前缀用 ReLU(b+Σ_{j<i} wⱼxⱼ) 加逐坐标输出头，同时改变参数共享。跨层传递和实际效果仍待检验。继承 Adam 时 β₂=0.999 的第 400 步中，前 300 步的偏差校正系数之和约 0.71133，实际二阶矩贡献还取决于梯度。

末轮同一批 500 个联合抽样用于网络预测与结构统计。训练、参数、抽样及独立含噪验证集 A 的预测须有限，跨行预测 SD≥10⁻⁴，且 SSE 严格小于训练 y 均值预测的 SSE。目标是各方法在各自成功条件下的留出集 B 信号 R² 均值，分母用 B 上信号总体方差。另报共同成功配对差，保留 B 负分并标出评分异常。两个训练重复随数据集一起配对重抽 5,000 次。PIP 按 V−τ>0 计数，严格大于 0.5 才选。

## 2026-12-22 · 多层出边分组与重复启动

[解码器](../Python/bnn/model.py)令输入与各隐藏节点分别控制本节点的全部出边。输入共用一个阈值，所有隐藏层共用另一个阈值。若 $m=V_j-\tau_{r(j)}$，结构事件为 $m>0$，边际 PIP 严格大于 0.5 才计入选。SmoothStep 在 $m\le 0$ 取 0，在 $m\ge \delta$ 取 1，过渡段取 $\operatorname{sigmoid}(\delta/(\delta-m)-\delta/m)$，本轮 $\delta=2.25$。预热只在训练似然前向强制打开门，A 和 B 的评价始终使用自然门。

[结构评价](../experiments/bnn/finetune/metrics.py)在每次联合抽样内按各层实际宽度计算。输入为第 0 层，末个隐藏层为 $L$。路径密度为 $\prod_{l=0}^{L}K_l/d_l$，任一层开启数为 0 即断路。有效边数为相邻层开启数乘积之和，另加最后隐藏层到标量输出的边，不含截距。逐抽边密度均值与边际 PIP 选出网络的参数密度分别报告。结构开启不保证路径完整，有路径也不能推出函数实际依赖该输入。

每份数据四次启动中，仅在通过 A 的训练内最大化 $1-\mathrm{SSE}_A/\mathrm{SSE}_{A,0}$，基线为训练响应均值预测，同分取较小重复号。按数据等权汇总这些重复的 B 信号 R²。未覆盖的数据保留空缺，另报覆盖数及共同覆盖数据上的配对差。保留成功但 B 分数为负的重复。

<!-- iaf_a_20261224_7bc6ed9_a -->
## 2026-12-24 · 联合 IAF 方案 A

模型的 U、V、τ 先验、恒等 slab、解码器与似然不变。调整的是联合变分变换。以独立标准正态先验及局部二次代理 $a h u - a^2 c u^2/2$ 为动机，借用全开时的位置 μ 和尺度 σ 写成 $h=μ/σ^2$、$c=σ^{-2}-1$，允许 c 为负。这里的 μ、σ 是该层 MADE 的平移和尺度。

仅 UVT、UTV、TUV 可启用。每层对同一抽样只做一次 MADE，按原坐标生成普通候选 $\bar u=μ+σu$，逐组求 $Δ=\sum(h\bar u-c\bar u^2/2)$。该层共享一个从 0 学习的有符号 λ，$V'=\bar V+λΔ$，$τ'=\bar τ$。以两者的差和 SmoothStep 宽度 2.25 得到 a。取 $D=a^2+(1-a^2)σ^2$，更新 $u'=aμ/D+σu/\sqrt D$，偏置保持普通仿射。λ 为零只取消对 V 的额外平移。

固定原 U 的第一步对 V、τ 仍三角。第二步固定更新后的 V、τ，对原排列中的 U 前缀三角，TUV 所需的原 τ 可由 τ′ 单独恢复。因此整层 logdet 是全部坐标 log σ 的和减去有门权重 log D 之和的一半。复合映射本身无需在同一顺序下三角。逆向先用给定 V′、τ′ 计算门，再按排列逐坐标重建原输入。有门权重用 $(u'-aμ/D)\sqrt D/σ$，还原 V 前从已恢复的 U 重算 Δ，层间逆序。最终密度仅扣一次累计 logdet。

Δ 是学习到的分数。关闭门仅保证该层相应 U 坐标恒等，不保证整个变分后验回到先验。各层从第一次更新共同训练，预热只在似然前向强制门全开，流内和末轮始终取自然门。
<!-- /iaf_a_20261224_7bc6ed9_a -->

## 2026-12-26 · 四行消融的统计口径

依据 `DSS_LVR_Ablation_MSI_Codex.md` 第 1–5 节和 `5e9b8c6` 工作树中的[解码器](../Python/bnn/model.py)、[联合 IAF](../Python/bnn/flow.py)及[边界掩码](../experiments/bnn/msi_bnn/conditioners.py)。

**先验和组。** 对参数 $j$，令 $\theta_j=s_j(U)\prod_{k:j\in\mathcal G_k}g_\delta(V_k-\tau_{r_k})$。本批取恒等 slab。SmoothStep 在 $m\le0$ 为 0，在 $m\ge\delta$ 为 1，中间为 $\operatorname{sigmoid}[\delta/(\delta-m)-\delta/m]$，$\delta=2.25$。任一门关闭使该组精确归零。组不重叠且开启时 slab 向量几乎必然非零，组分布就有零点质量和非零部分。重叠时即使本组开门，另一组仍能压掉共有参数。若局部证据独立同分布且与共享阈值独立，给定 $\tau$ 两组独立开启，概率各为 $p(\tau)=1-F_V(\tau)$。积分后同开概率为 $(E p)^2+\operatorname{Var}(p)$。这一等式描述先验，后验联合事件须用同一抽样估计。

输入有固定变量语义，隐藏节点可在层内同步置换。每个源节点控制其出边，保留偏置。门开、有效边、联合可用路径和实际函数依赖须分开。Dense 只有 4,461 维权重及偏置 $U$。稀疏三行另有 240 个 $V$，输入共享一个阈值，两隐藏层合用另一个，合计 4,703 维。各潜坐标先验为独立标准正态。变分分布由可训练的对角高斯经六层仿射 IAF 得到，密度在连续潜空间扣除变换的 logdet，再解码成稀疏参数。

**排序与掩码。** 前两行逐层固定全坐标随机排列。后两行在角色内置换，两次循环 $UV\tau,V\tau U,\tau UV$，共享逐层排列与初始化。均匀 MADE 两隐藏层各用 64 个取整等距 degree。第四行在每层两处角色边界各保留一个单元，三种顺序的累计边界依次为 $(4461,4701),(240,242),(2,4463)$。隐藏连接允许前一 degree 不大于后一 degree，输出平移和尺度两头均要求严格小于目标位置。模型比较的解释限于这些具体对照。

**隐藏路径。** 对 500 次联合抽样，以 $V_k>\tau_{r_k}$ 统计每抽开启的节点数 $X_r,H_{1r},H_{2r}$。表中唯一隐藏结构指标为

$$\text{Path sparsity (\%)}=100\left(1-\frac{\sum_{r=1}^{500} H_{1r}H_{2r}}{500\cdot 400}\right).$$

每抽先算第一隐藏层经第二隐藏层到单输出的路径数，再平均。排除输入层和偏置。不能以两层均值相乘、PIP 选中数、连续门幅度或 ReLU 响应代替。旧 [path_density](../Python/bnn/metrics.py) 包含输入层，保留原定义。Dense 固定为 0%，输入选择指标不适用。稀疏行按 PIP 严格大于 0.5 入选，TPR 和 FPR 的分母分别为 10 和 190。

**验证和评价。** 用同一批末轮抽样逐抽预测再平均。令 $Q_A=1-\|y_A-\hat y_A\|^2/\|y_A-\bar y_{\rm train}\|^2$，$R_f^2=1-\|f_B-\hat f_B\|^2/\|f_B-\bar f_B\|^2$。零或非有限分母使对应指标缺失。A 只按含噪响应选择。锁定后评分所有可计算的 B，含未通过 A 者。跨五份数据择优同时选择了数据难度和训练表现，方法间可能选中不同测试集。原始均值描述含失败的表现，按 B 恢复与结构共同筛选的均值只描述保留子集。同数据的效应从共同 seed 的逐次差值估计。

## 2026-12-26 · 同数据五启动的统计口径

**总体矩与配对。** [数据生成](../experiments/bnn/multistart550/datasets.py)沿用 Smooth 的六项正弦和两项乘积。记 $v=2.5^2/3$，$g_\omega$ 为六项频率 $\omega$ 的正弦加 $(u_1u_2+u_3u_4)/(2v)$，$f=1.5(g_\omega-Eg_\omega)/\sqrt{\operatorname{Var}(g_\omega)}$。独立均匀输入时均值为零，令 $a=2.5\omega,b=\sin(a)/a,c=\sin(2a)/(2a)$，方差为 $3(1-c^2)+1/2+2b^2(1-c)$。频率翻倍时共享输入、噪声和划分，扩维时取同一矩阵前缀，保持响应和信号逐值相同。

相关场景令 $C_{jk}=\rho^{|j-k|}$，潜高斯相关取 $2\sin(\pi C_{jk}/6)$，经 $5\Phi(Z)-2.5$ 得到均匀边际，观测 Pearson 相关为 $C_{jk}$。三档共享高斯创新。活跃列从第 10 列起间隔 20，故 $Eg_1=\rho^{20}$。展开二阶矩后正弦与乘积的交叉项由中心对称消失，其余每对按至多四个不同坐标的高斯子矩阵做 Gauss–Hermite 积分。提高阶数后冻结总体尺度，另用独立样本核对。与 Smooth 相比列布局也改变，相关强度主要比较三档内部趋势。

**启动层级。** 对数据 $d$ 的每个 $k$ 元启动子集按 A 选一次，先等权平均 $\binom5k$ 个子集的指标，再等权平均十份数据，缺失另列覆盖。估计对象是在固定数据上随机取 $k$ 个启动再按 A 选择的表现。$k=1,5$ 分别对应单次和五选一。子集重叠，重抽以 $d$ 为单位并保留场景和方法配对。成功要求可评且 $R_f^2>0$。稀疏行还须结构可核、PIP 严格大于 0.5 的计数不等于 $(p,20,20)$，且至少一抽 $X_tH_{1t}H_{2t}>0$。FPR 分母为 $p-10$，邻列替代仍计误选和漏选。隐藏路径稀疏率沿用上节的同抽乘积，不含输入。

**首层初始化。** 当似然强制全开，单节点位置项方差为 $\mu^\top\Sigma_X\mu$。独立位置扰动下其期望为 $0.05^2\operatorname{tr}(\Sigma_X)=0.05^2pv$，不含偏置和抽样噪声。有效 SD 为 $s_p=\max(0.1\sqrt{2/p},e^{-5})$，从 $p=500$ 起本批三档均触及下限。初始流为恒等，按位置扰动平均的首层权重 KL 除以训练样本数为 $20p(s_p^2+0.05^2-1-2\log s_p)/(2\cdot4000)$。训练后仅联合 KL 表示完整散度，梯度贡献须在同一状态和抽样下比较。

## 2026-12-27 · 多层网络与两种深度比较

令 $h=(p,h_1,\ldots,h_L,1)$。权重和偏置数 $J=\sum_{\ell=1}^{L+1}(h_{\ell-1}+1)h_\ell$，源节点出边组数 $V=p+\sum_{\ell=1}^L h_\ell$，两个阈值分别供输入及全部隐藏层共享，潜维数 $D=J+V+2$。偏置不受组门控制。第 $t$ 抽的开启输入数为 $X_t$，隐藏层开启数为 $H_{\ell t}$。隐藏路径数 $P_t=\prod_\ell H_{\ell t}$，稀疏率为 $100(1-\bar P/\prod_\ell h_\ell)\%$，完整有路率为 $\Pr_{\rm draws}(X_tP_t>0)$。同抽先连乘，另看 ReLU 响应。

20×40 与 20×20×20 的 $J$ 分别为 $20p+901$ 和 $20p+881$，$V$ 相同，潜在隐藏路径却分别有 800 和 8,000 条。相同配方下的逐数据差描述近等参数量下重新分配 60 个节点的效果。各深度独立选优后的差还包含宽度、优化、搜索范围与候选数的差异。比较时并列绝对路径数、每层保留率、边数和耗时。

只把首层权重位置扰动改为 $\sigma_\mu=0.05\sqrt{200/p}$ 时，$E_\mu\operatorname{Var}_X(X\mu)=pv\sigma_\mu^2$ 固定在 p=200 的水平。名义基底 SD、截断后的有效 SD 与经过六层流后逐坐标的跨抽 SD 是三个量。训练后流引入的尺度和依赖可改变首层预激活，须在相同预热长度下配对检查。

## 2026-12-28 · 首层方向、交互投影与启动预算

沿用独立均匀输入下的 $b,c,g_\omega$。记 $C(S)=\operatorname{Var}(E[f\mid X_S])/\operatorname{Var}(f)$。频率为 2 时，相应的未标准化条件均值为 $E[g_2\mid X_5]=b\sin(2X_5)$，故 $C(\{5\})=b^2(1-c)/(2\operatorname{Var}(g_2))=0.00543$，$C(\{5,6\})=(1-c^2)/(2\operatorname{Var}(g_2))=0.13969$。已知第六列时第五列的增量为其单独贡献的 24.7 倍。三对后六变量合计约 41.91%，仅作总体难度参照。

[初始化](../experiments/bnn/u_init/initialization.py)只改变首层 $U$ 的基底位置矩阵 $M$。整列置换保持 $MM^\top$。给单位配对方向 $d$ 和正交单位向量 $u_\perp$，方向组取 $\tilde w=\|w\|(\sqrt{1-\alpha}\,u_\perp+\sqrt\alpha\,d)$，非零行的方向能量占比为 $\alpha$。两类操作均保持总平方范数，初始流恒等、尺度相同且先验为标准正态时，解析 KL 相同。样本预激活和训练后分布仍可能变化。

[交互评价](../experiments/bnn/u_init/analysis.py)只在锁定 A 选择后进行。$P_H$ 投影到 B 上三列中心化真实后六正弦分量的张成空间。$C_H=(\|P_Hf_B\|^2-\|P_H(f_B-\hat f_B)\|^2)/\|f_B-\bar f_B\|^2$ 可为负，$R_f^2-C_H$ 也可能包含其他误差，不能直接归给前四列。

[启动预算](../experiments/bnn/u_init/stats.py)按数据份先平均同大小的全部启动子集，再等权平均 10 份数据。每组十次启动有 1,023 个非空子集，枚举五选一平均 252 个子集，固定前五次另报成功份数。重叠子集共享拟合，配对重抽的单位为数据份。

## 2026-12-29 · RWF 位置、分层门与交互估计量

[首层分解](../experiments/bnn/rwf_gating/rwf_model.py)仅改变高频模型 $q_0$ 中第一层 20 行权重位置的优化坐标。对第 $j$ 行，$\mu_j=e^{s_j}b_j$，$b_{j0}=e^{-s_{j0}}\mu_{j0}$，$U^{(0)}_j=\mu_j+\Sigma_j\odot\epsilon_j$。$s,b$ 为确定性坐标，变分族、潜空间维度、先验、联合 KL 及 flow Jacobian 不变。对负 ELBO 记 $g=\nabla_{\mu_j}\mathcal L$，则 $\nabla_{b_j}\mathcal L=e^{s_j}g$，$\partial_{s_j}\mathcal L=\mu_j^\top g$。联合等步长梯度下降的一阶项为

$$\Delta\mu_j=-\eta(e^{2s_j}I+\mu_j\mu_j^\top)g+O(\eta^2).$$

固定尺度的 R2 没有第二项。实际使用 Adam 和一次全局裁剪，逐次核对 $\Delta\mu_j=(e^{\Delta s_j}-1)\mu_j+e^{s_j^+}\Delta b_j$。需联合观察实际位移、方向变化、流后均值及跨抽 SD。尺度变大不能直接解释为实际步长或预测改善。

[分层门](../experiments/bnn/rwf_gating/gates.py)按来源节点控制整组出边。$m=V_j-\tau_r$ 对应的自然结构事件恒为 $m>0$。$A_{\delta,\beta}$ 在 $m\le0$ 时为 0，$m\ge\delta$ 时为 1，区间内为 $\sigma[\beta(\delta/(\delta-m)-\delta/m)]$。训练似然在 $t\le t_r$ 时强制该类全开，之后用相应门。早、晚末步为 $W,W+150$，逆温度从 $0.5^{1-\mathrm{clip}((t-W)/275,0,1)}$ 回到 1。两类共享时间原点。降低逆温度保持宽度与半高点，不能开启负 margin。全开、实际训练与自然读出用同一批抽样。每抽计数 $K_\ell$，通路率估计所有层同时非空的概率，含输入密度按逐抽 $\prod_{\ell=0}^L K_\ell$ 除以原宽乘积再平均。去掉输入得到隐藏路径密度。

[函数恢复](../experiments/bnn/rwf_gating/analysis.py)延用中心化三列的 $C_H$，另在 B 的 1,000 行共享替代输入，算四角差 $D_{ij}f=f(X)-f(X^{(i)})-f(X^{(j)})+f(X^{(ij)})$。每角先求后验预测均值，$R^2_{\rm int}=1-\sum(D_{ij}f-D_{ij}\hat f)^2/\sum(D_{ij}f)^2$，分母不中心化。该量消去两变量的可加预测，也可能响应含该对的更高阶混合项。三对等权，零分母留缺。R3 与延迟输入的差中差按同份数据、四臂皆可评计算，同启动和独立选优分开。

含偏置的预激活 $Z=\sum_iG_iU_{ji}X_i+b_j$ 按经验总体方差分解为 $E_X\operatorname{Var}_q(Z\mid X)+\operatorname{Var}_X E_q(Z\mid X)$，两项与直接算的联合方差核对。第二项包含无关列造成的输入变化。逐节点分解与无门无偏置 $XU^\top$ 诊断并列。

## 2026-12-30 · 预测激活、配对误差带与真实方向

[预测解码器](../experiments/bnn/activation600/gates.py)在两层含偏置的预激活上计算 $H=\phi(Z)$，再乘源节点的连续出边门。MADE 仍用 ReLU。检查训练门、全开与自然门时共用抽样，改变似然前向幅度，事件仍由 $V_j>\tau_{r(j)}$ 判定。对每抽先按样本中心化，隐藏协方差的参与率为 $(\operatorname{tr}\Sigma)^2/\operatorname{tr}(\Sigma^2)$，零协方差单列。失活比例与结构关闭分别记录。

令 $L_k$ 为 A 各行带噪平方损失 $\ell_{ik}$ 的平均，$k_0$ 为同池普通最小值。保留 $L_k-L_{k_0}\leq \operatorname{sd}_{n-1}(\ell_{ik}-\ell_{ik_0})/\sqrt{1000}$ 的候选。这是配对经验规则。按自然门 500 抽计算 $D_H=\overline{H_{1s}H_{2s}}/(h_1h_2)$，$P_{\rm route}=\overline{\mathbf1\{X_sH_{1s}H_{2s}>0\}}$，三种计数来自同一抽。带内有路、结构完整且 PIP 大于 0.5 的节点未整网全选时，按 $(D_H,L_k,r)$ 最小化。无合格结构时标明回退，保留普通胜者。详见[选择](../experiments/bnn/activation600/selection.py)。

B 上以三个中心化真分量的投影恢复量 $C_H$ 及三对等权四角差衡量后六交互。第 225、375 步各 64 抽，末步另用 500 抽。[三次与五次方向](../experiments/bnn/activation600/projection.py)使用 $\sqrt{2j+1}P_j(x/2.5)$ 乘积基，合并同向的真系数再计算 $S_d=\sum_\alpha c_\alpha^2/2.25$。令 $z_{i\alpha}=\hat f_i\psi_\alpha(x_i)$，以不同行的平均乘积估计 $a_\alpha^2$，计算 $\widehat G_d=\sum_\alpha(2c_\alpha\bar z_\alpha-\widehat{a_\alpha^2})/2.25$ 和 $\widehat G_d/S_d$。仅覆盖 22、34 个真方向，允许负值和抽样波动。不得加总作测试 R² 或用来选模。

### GH 的层间路径和联合恢复

令 t* = 225 + w。第 226 至 t* 步三层或两层隐藏门均自然，输入仍强制全开，第 t*+1 步起全部自然。对每抽先算各隐藏层开启数的乘积 P，再取平均。隐藏稀疏率为 1 − E[P] / ∏h，通路率为 Pr(XP > 0)，X 为开启输入数。D1 和 D2 的潜在路径分别为 8,000 和 64,000，跨深度还须看绝对路径、有效边和成本。节点入选要求 PIP 严格大于 0.5。

三对四角差分各自以未中心化真差分平方和作分母，K 为分数严格大于 0.5 的对数，任一不可评时 K 缺失。单个模型同时达到 K = 3 和信号 R² ≥ 0.90 才是联合达标。分别统计启动数、至少一次出现的池数和实际胜者数。系数 0.11721 乘以三项差分分数之差的总和只用作与实测 ΔR² 对照的经验量，不构成精确分解。

### GH103 的共同方向与门事件

对输入列，\(M_j=V_j-\tau_x=(V_j-\bar V_x)+C\)，\(C=\bar V_x-\tau_x\)。前一项表示列间差异，后一项是所有列共享的偏移。若基底初值均值独立、同方差，则 \(\tau_x\) 对共同初值方差的贡献为 \(p/(p+1)=200/201\)。这只描述初始化时的方差分解。输入强制开时，似然对最终的 \(V_x,\tau_x\) 不敏感，在独立先验下这部分精确阶段后验仍为先验。共享门事件的依赖、变分分布的耦合和有限 MC 的梯度漂移要分别考察。

令 \(z=(V_x,\tau_x)\)，\(a=(1/p,\ldots,1/p,-1)^\top\)，\(c=E_q[a^\top z]\)。2A 用独立 16,384 抽估计 \(\hat c\)，仅在末层变换后加一次冻结向量 \(d=-2\hat c\,a/(a^\top a)\)。平移后共同均值为 \(c-2\hat c\)，中心化波动、列间差异、协方差和对应样本的变分对数密度保持不变。标准正态先验下期望对数先验变化为 \(2\hat c(c-\hat c)/(a^\top a)\)。仅当取真实均值时才保证期望翻转与期望二次项守恒，此时在强制输入开启的策略下期望 ELBO 也不变。用另 4,096 抽同抽核对误差。第 376 步起自然门似然也会响应。报告分列基底、未平移 Flow、外加偏移和有效值。

2B 对每一抽设置输入事件 \(1\{M_j>0.05\}\) 和幅度 \(g_{2.25}(M_j-0.05)\)，两层隐藏门仍以零为界。PIP 是事件平均，入选条件为 PIP 严格大于 0.5。\(c_t-0.05\) 仅为描述统计。自然门同抽读出差异与继续更新后的成败差异分列。门计数的离散放大可能混合 64 抽的 MC 波动，另用高精度读出比较。

### GH425 正向初始化、更新速度与有符号输入门槛

令 \(m=0.05Z\) 为原始随机模板中共享输入阈值的初始变分均值。A 改为 \(|m|\)、\(m+a\) 或 \(|m|+0.05\)，仅写入初始基底 \(\mu_{\tau_x}\)。方差、标准正态先验与后续抽样不变，正初值也允许出现负阈值。A3 与 A5 的位置和散布都变，不能单独识别分布形状效应。

B 对基底位置及对数尺度参数、六层 MADE 分别使用固定步长。比值 \(\eta_b/\eta_f\) 相同时，绝对步长和预算仍可能改变末态。全局裁剪与 Adam 的历史矩影响实际位移。六层中 \(W_1\) 对应的 shift 输出行及行偏置只应用一半提议位移，矩与计数照常更新。用 \(c_t^{base}=\bar\mu_{V_x,t}-\mu_{\tau_x,t}\)、\(c_t^{flow}=E_{q_t}[\bar V_x-\tau_x]\) 及两者之差描述位置，结合两组梯度与位移 RMS 观察学习速度。位置分解本身无法识别梯度贡献。

C 以未干预的第 375 步断点为共同起点。每抽先求原始 \(M=V_j-\tau_x\) 与有效 \(u=M-b\)，事件 \(1\{u>0\}\)，连续幅度 \(g_{2.25}(u)\)，隐藏门仍用零门槛。负门槛允许部分负 margin 开启。PIP 是事件均值，严格大于 0.5 才选列。第 375 步同抽自然门的即时差与第 376 步起继续优化的差异分开。

### 2027-01-01 · GH175 的处理量和配对差

A5 只在第一次更新前把输入阈值的初始变分均值从 $m=0.05Z$ 改成 $0.05+|m|$，先验和初始尺度不变，后续均值及各抽阈值可为负。输入门以每抽 $u=V_j-\tau_x-b$ 严格大于零定义事件，用宽度 2.25 的 SmoothStep 给幅度。隐藏门槛为零。MADE 步长固定为 $2\times10^{-5}$，Base 比值 15、10、12 自第 1 步生效。首层权重的 shift 行与偏置只将 Adam 提议位移减半。对输入尚强制开放的前 375 步，同一初始化和学习率可共用完整模型与优化器状态。

以每份数据各自的 A 胜者 B 信号分 $Y$ 为例，比值 12 的门槛与初始化交叉差为 $[Y(X7)-Y(X2)]-[Y(X5)-Y(B3)]$。同法计算比值 10、15 和每池成功比例。逐份差值各占均值的 1/5。带噪 A 的常数分母分别取 A 均值和训练均值，后者标为 $q_A$。固定预测器的独立新样本期望误差包含 1 的观测方差，A 已参与筛选，实测 MSE 减一不能代替 B 误差。
