# 当前工作树

2026-12-15 · AAAI-27 定稿整理。历史迁移见[核验报告](../RECONCILIATION_REPORT.md)，逐表来源见[结果索引](REPORT.md)。

## RAT-Flow

- [正文](../papers/aaai/main.pdf)、[独立补充材料](../papers/aaai/appendix.pdf)、[评审记录](../papers/aaai/aaai27_reviews.html)与原始 LaTeX 文件同放在 `papers/aaai/`。正文 PDF 是作者的第 11 版，嵌图仍写 row-aware。[编译用图](../papers/aaai/Figures/intro_joint.pdf)已更正为 role-based。第 10 版补充材料保留 A.1、A.2 和 C.4 的原结构。
- 模拟只读[正式协议](../test/AAAI/unified_formal/protocol.json)。从根目录用 `python -m test.AAAI.unified_formal.freeze --check` 检查。输入、拟合、评分与汇总依次为同目录的 `cases.py`、`vi.py`、`score.py`、`summarize.py`。拟合及评分实现为 `flow_fit.py` 与 `posterior_metrics.py`。历史配置已合并，勿以 seed 400 预实验覆盖正式设置。
- 九个设置各用 400–409。RAT 固定读出轮次，两种对照用训练诊断；三种 flow 都从同一数据的 MFVB-DSS 初始化。训练固定温度，后验用严格的 V > τ。逐例数据、初始化和配对评分参考来自原 HPC archive。原始部署哈希见 [frozen.zip](../data/ratflow/unified_formal/frozen.zip)。本机有评分明细及部分输入，不含整批链和权重。`local_inputs/p_gt_n` 保留本地数据核对依据，响应与正式归档有舍入差，不能直接替换。
- [MH 计时](../results/ratflow/unified_formal/mh_a2_per_seed.csv)、[收敛诊断](../data/ratflow/camera_ready_hpc_tables/summaries/mcmc.csv)和 posterior scoring 的配对参考分开。内部参考实现不进入公开仓库。Boston 和 GSE 只评价注入负对照。
- seed 400 的选定历史配置和计时输入保存在 `data/ratflow/camera_ready_preflight_seed400/selected/` 与 `data/ratflow/seed400_sampling_times/`。真实数据初始化及预实验辅助脚本并入 [camera_ready_hpc](../test/AAAI/camera_ready_hpc/)。原始 100C 快照保留当时路径和校验值。

## DSS-LVR BNN

**2026-12-26 · 代码与研究记录补充发布。** 四行消融已完成、复算并回传，400 次拟合全部可评分。继结果提交 `4a97d6b` 后，按用户后续要求补充[六组实验代码](../experiments/bnn/README.md)、[测试](../test/bnn/)、六份研究记录及[四行消融摘要](../results/bnn/ablation4/ab4_20261226_5e9b8c6_a/memory.md)。下文各次“未上传”描述相应阶段的状态。MSI 登录信息改用本地配置，目录以主目录和项目账户表示。原始数据、抽样、模型和环境快照不随代码发布。历史摘要对应各批次实际运行的快照。

**2026-12-21 · 原门复现及 Smooth Step 宽度。** [报告](../results/bnn/gate_reproduction/README.md)和[实现](../experiments/bnn/gate_reproduction/)基于 `main` 的 `ade6a05462161d529d3239db461dea754d805563`，固定版旧代码来自 `79070b35c2b66ea751ddb30c609b9267b3d6f991`。保留已有工作树和上轮档案。核对了本机原稿第 9 版及正式任务包。本机 Windows 的 CPU 环境匹配 Python 3.11.15、NumPy 2.0.2、Torch 2.11.0+cpu，2 线程，旧版正弦原门 20 次。配对环境为 RTX 4070 SUPER、Python 3.11.14、NumPy 1.26.4、Torch 2.2.2+cu121、4 线程、float32，关闭 TF32。协议 `paired-original-budget-v1`，2,000 步内含前 300 步似然全开，每步 32 抽，末轮 500 抽。

GPU 完成开发 56、主组 60、迁移 40、补充正弦趋势 140 次。连同独立 CPU 复算共 316 份，全部有限。21 份匹配的本地旧档用于终点和轨迹核验，缺联合抽样与第 300 步状态，按原协议重放补齐。48 个共享断点和 296 份 GPU 末轮状态已重载检查。BNN 测试 191 项通过。原门先对照，随后冻结取宽规则，开发后锁定 δ=2，用户追加的 7 个宽度单独存放。旧集群的限制见[历史口径](../results/bnn/gate_reproduction/history.csv)。

本地 `data/bnn/gate_reproduction/` 约 39.17 GB，含 `archive_cpu/`、`development/`、`main/`、`transfer/`、`trend/`、环境、冻结规则及锁定记录。`trend/` 共用 `main/` 数据和断点。小表和图在 `results/bnn/gate_reproduction/` 和 `figures/bnn/gate_reproduction/`。从项目根目录运行 `python -m experiments.bnn.gate_reproduction.tables --check` 核验原设计，另两个同包入口 `archive_tables --check` 和 `trend_tables --check` 核验 CPU 与扩展宽度。本地源码指纹见 `results/bnn/gate_reproduction/sources.csv`。

**2026-12-21 · 原始输入与输出条件坐标。** [中文报告](../results/bnn/persistent_cp/研究说明.md)与[代码](../experiments/bnn/persistent_cp/)接续 `66fa97000b6a8960087faedb76f8b35a7c30832c`，开工时工作树干净。采用原始 200 维生成器、两层各 20 个 ReLU 节点、两个共享阈值、宽度 1 的 Smooth Step、6 层联合 IAF、一次原高斯 ELBO，无强制全开和多项式。协议 `smooth-cp-1`，RTX 4070 SUPER、Python 3.11.14、Torch 2.2.2+cu121、NumPy 1.26.4，训练图用 float32，条件分解用 float64。

已实际完成开发 216 次、独立开发复核 96 次、正弦和式正式配对 80 次、乘积混合迁移 20 次，无数值故障。每次 1,000 步，每步 32 抽，末轮另取 500 抽。2026-12-21 05:38:41.625 UTC 在正式运行前锁定三层平均位置均为 0 的普通输出。它是唯一满足复核门槛的候选，正式结果未显示恢复和选择兼顾。完整 BNN 测试 179 项通过，含本轮 19 项。已核对逐步时钟、划分和配对随机流，重载全部 412 份末轮检查点逐项复现抽样，重算全部正式指标、配对区间和 40 份锁定选集分解。见[结果索引](REPORT.md#原始输入与全程条件变换)。

`data/bnn/persistent_cp/` 约 26.14 GB，包含 `runtime.json`、`lock.json`、每批数据、逐次设置、状态与抽样。`fit.npz` 的 `xi` 已是模型坐标，不重复变换。小表和图在 `results/bnn/persistent_cp/`、`figures/bnn/persistent_cp/`。从根目录用 `python -m experiments.bnn.persistent_cp.tables --check` 仅由小表核验，`figures` 入口重画，`verify --reload` 用原 GPU 环境核验本地大档。完整顺序及[源码指纹](../results/bnn/persistent_cp/sources.csv)见报告。此前各节运行说明按各自协议保留。

**2026-12-20 归档更新。** [初始化与多项式迁移回顾](../results/bnn/初始化与多项式迁移回顾.md)汇总此前六轮探索和同批对照。本地清理 18,740 份旧文件，共 231.67 GB。下文涉及 `nonlinear`、`small_n`、`hidden_layers`、`recovery`、`poly_transfer`、`component_transfer` 的逐次原始归档及直接续训命令均为历史记录。完整重放旧研究需按原报告重新生成所需档案。`poly_input` 的 160 份检查点、240 份评分及其协议全部保留，`component_transfer` 中 286 份共用原件仍在原路径。历史报告、结果表、代码及独立基准仍保留。核验已存实验请用 `python -m experiments.bnn.poly_input.verify --replay`，此命令无需重训。

2026-12-17 · [方法](../Python/bnn/)包括布局、解码、IAF、训练、后验统计与通用椭圆切片采样。[数值测试](../test/bnn/)集中检查分组、阈值、变换、解码和新旧实现。旧 BNN 实验脚本、notebook、表图与本地运行产物已清理，稿件与研究笔记保留。

[方差归因实验](../experiments/bnn/)只拟合 DSS-LVR。已完成 561–580 每个 seed 独立训练五档，共 100 个主拟合，另有 561–565 的 5 个份额互换对照。网络固定为 200→20→20→1，输入节点共享阈值 1，隐藏节点共享阈值 2。配对共用设计矩阵、噪声、划分、初始化、IAF 排序与训练随机数。逐次数据和拟合记录放在 `data/bnn/`，汇总及图见[结果索引](REPORT.md#dss-lvr-bnn)。

同环境新旧对照固定在 Git `79070b35`。旧训练以 `79070b35:Python/bnn/dss_runner.py` 实际调用为准。历史 HPC 更新包缺少当时的核心源码，无法由仓库版本确认其精确修订。历史 20 次均值只用于整体比较。

从仓库根目录运行 `python -m unittest discover -s test/bnn` 做数值检验。`python -m experiments.bnn.run --stage all` 依次复现、跑前五组、扩展并做反向对照。单独复现或只跑前五组可用 `--stage reproduce`、`--stage pilot`。旧代码按需从本地 Git 解到系统临时目录，退出后删除。AAAI 协议按字节冻结了 `Python/simfun.py` 和 `Python/metric.py`，旧 BNN 片段留在原处，新包不调用它们。

本机使用 Python 3.11、NumPy 1.26.4、PyTorch 2.2.2+cu121、RTX 4070 SUPER、float32，OMP 和 MKL 均用 4 线程。只对 IAF 使用 CUDA Graph，训练随机数、共享阈值梯度、Adam 与最终读出仍按旧次序计算。训练计时包含图捕获，不含初始化与最终抽样。

本机 `nf311` 自带 CPU 版 Torch。以下 PowerShell 命令在仓库根目录使用临时目录里的 GPU 版。若系统清除了该目录，命令会按相同版本重新安装到临时目录。

```powershell
$py = "$env:USERPROFILE\anaconda3\envs\nf311\python.exe"
$cuda = Join-Path $env:TEMP 'nflow-cu121-nf311'
if (-not (Test-Path -LiteralPath "$cuda\torch\__init__.py")) {
    & $py -m pip install --no-deps --target $cuda --index-url https://download.pytorch.org/whl/cu121 torch==2.2.2+cu121
}
$env:PYTHONPATH = $cuda
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& $py -m experiments.bnn.run --device cuda --stage all
```

每次运行按 `data/bnn/<seed>/<档位>/<配置哈希>/` 存储。用 `np.load(..., allow_pickle=False)` 读取 `data.npz` 的模拟数据与分量矩、`fit.npz` 的 PIP、选集（从 1 开始）、同次联合事件概率、逐轮 ELBO 和测试集预测。两者均含 `config` 字符串，内含代码版本、源文件哈希、随机流和超参数。`reference.npz` 仅用于三次新旧比较。重复执行同一命令会复用已完成的拟合，中断的单次从初始状态重跑，`--retry` 重跑失败项并保留失败记录。仅重建图表用 `python -m experiments.bnn.run --stage summary`，无需 GPU。

### 同质交互实验

在上面的 PowerShell 环境中从仓库根目录运行下列命令。这里只复用环境设置，运行同质实验无需调用旧五档的训练入口。

```powershell
& $py -m experiments.bnn.homogeneous.previous
& $py -m experiments.bnn.homogeneous main --device cuda
& $py -m experiments.bnn.homogeneous main --device cuda --summary
```

首条只读上轮逐次数据和预测。第二条执行三环境、各五个 seed，重复执行会跳过已完成的拟合，若有中断可从第 300 轮的状态继续。第三条只重建图表。数据、表、图分别在 `data/bnn/homogeneous`、`results/bnn/homogeneous`、`figures/bnn/homogeneous` 下。各条件按环境、seed、配置摘要存储。训练前核对原配置和数据指纹，同设备下也比对初始参数、IAF 排序及训练随机流。

`epoch300.pt` 保存更新后的网络、Adam、随机流和训练配置。`fit.npz` 的 `history` 记录每轮更新前 32 个训练抽样的 ELBO、训练对数似然、KL、各层有效开启数、全关概率及断路比例，列名在配置的 `history_columns`。以 `diag_` 开头的字段则在指定更新后读出。第 300 轮的两次读出使用同一批潜变量，全开按实际生效的 200、20、20 个节点记录。中间诊断共用独立流的 500 组基底随机数，末轮使用原训练流正常生成的 500 个最终抽样。训练和测试的函数分数都对无噪声真值计算，测试数据不影响模型。

这 15 个拟合在同一进程中运行。最后一项 sine 565 开始前，磁盘上的入口脚本将数据核对用的局部变量从 `residual` 改名为 `alpha`。进程使用的入口代码未变。已核对改名前后哈希并将该项的 `runner_sha256` 更正为进程实际加载的版本，原磁盘哈希留在 `runner_disk_sha256_at_start`。后续入口在导入时取一次哈希。模型、数据、训练和预测数值均未变。

比例曲线和两条续训现已执行，均支持 `--check` 只检查数据与配置。

```powershell
& $py -m experiments.bnn.homogeneous curve --device cuda --check
& $py -m experiments.bnn.homogeneous branches --condition sine --device cuda --check
```

`curve` 复用 15 个拟合并增加 20 个，合计七种不同的 $\alpha$。`branches` 在指定环境复用五个主拟合，每个 seed 从同一检查点固定全开或只开真实输入，保持隐藏层全开，分别继续 1,700 轮，共 10 个续训。固定门不报告选择成绩。检查模式会加载检查点、验证第 300 轮的两种原读出并应用固定掩膜，不更新参数。

### 非线性、初始化与阈值

[中文研究说明与命令](../results/bnn/nonlinear/研究说明.md)集中记录探索、留出定义和结果。新增 [实验入口](../experiments/bnn/nonlinear/)沿用统一节点模型和第 300 轮检查点接口。[阈值模块](../Python/bnn/thresholds.py)提供分配及两种坐标下的关闭概率先验，不改变旧默认配置。逐次档案在 `data/bnn/nonlinear/<形状>/<seed>/<方法>/`，记录生成参数、行号、训练轨迹和末轮抽样。旧档案仍在原目录。

### 小样本与输入门初始化

[独立入口](../experiments/bnn/small_n/)已完成 60 次 A、45 次 B 及中间环境的 10 次等时续训。[研究说明与复跑命令](../results/bnn/small_n/研究说明.md)列出数据与检查点布局。新入口从第一步启用 Smooth Step，旧入口保留原门函数与预热配置。正式 MFVB 直接调用原 Gaussian 变分 EM，只有逐列纳入概率用于输入位置映射。

### 隐藏门起点与第 40 步干预

[隐藏层实验](../experiments/bnn/hidden_layers/)已按小样本 A2 的五种形状和三个种子完成 225 条轨迹，输入端保持默认。75 条干预分支共用 D 的第 40 步状态。数据、联合抽样和可重载状态在 `data/bnn/hidden_layers/`。[研究说明](../results/bnn/hidden_layers/研究说明.md)包含配对结果、局限和复跑命令。M50 仅作为候选起点，默认实现未变。

### 学习时序、条件引导和分阶恢复

[本轮入口](../experiments/bnn/recovery/)以 main `d299b07` 上的 A2 和隐藏层归档为基线。五形状 × 811–813 × 100/2,000 行 × 15 组，共 450 条，其中 60 条旧条件按原流重放加密，390 条新训练。沿用 20→20→20→1 ReLU、Smooth Step、6 层 IAF、32 抽全批 Adam、1,000 步、500 抽读出。前 150 步每五步测量，另读 121、200、300、500、1,000。CP 在 0–40 步取 t=0，第 120 步完全撤掉。末轮按自然门计分。旧 A1、A2 与本轮共 993 个不同的总体投影读出。

本地 `data/bnn/recovery/` 存数据、配置、逐步更新和 40/80/120/1000 步联合抽样，`projection/` 存积分重复。用 `python -m experiments.bnn.recovery.run pilot` 后接 `run all`。同一包依次运行 `verify`、`projection truth`、`projection all`、`tables`、`figures`。训练和积分按已完成文件续跑。[研究说明](../results/bnn/recovery/研究说明.md)有实际 CUDA 环境、旧归档依赖和复跑命令。

### 自适应多项式与原输入 BNN 迁移

2026-12-20 · 以 main `6dfe4aa` 为基线。[独立入口](../experiments/bnn/poly_transfer/)与[正式协议](../experiments/bnn/poly_transfer/protocol.json)已完成，协议摘要 `b6da9666`。20 个独立均匀输入、10 个活跃输入、F=2.25、噪声方差 1。100 行训练和 25 行测试，追加 1,900 行到大样本。同种子跨函数共用设计、噪声、列置换和划分。保留旧五形状，新增等方差八分量 Mixed。五折只见带噪训练数据。旧 811–813 的 30 个条件用于开发，另有其中 12 个条件的 Oracle。正式用新种子 31001–31010。开发前不看 Mixed 恢复。

开发 270 个直接读数和 318 条网络，Oracle 新增 36 个直接读数和 72 条网络。正式共 360 个直接预测，先跑 N0/N2/N6 共 360 条自然训练，再跑 840 条 CP。31001–31003 的 36 条 N0 续训各读两档等时预算。2,328 份评分全部核验，129 项 BNN 测试及本机 AAAI 冻结检查通过，重进各阶段复用断点，无拟合失败。开发和 Oracle 的 N2/N6 或对应对照用 B3，正式多项式起点全部用 B2。统一 1,000 步、500 抽、8×16,384 独立 Sobol 全输入积分。大档案、fold、初始化快照、联抽和断点在 `data/bnn/poly_transfer`。

本机 nf311 配合临时 `nflow-cu121-hidden` 中的 Torch 2.2.2+cu121，RTX 4070 SUPER。见[中文说明末尾的环境和命令](../results/bnn/poly_transfer/研究说明.md)。从仓库根目录用 `python -m experiments.bnn.poly_transfer.run development`，然后同入口运行 `oracle`、`formal`。正式前以同包 `protocol` 核对锁定版本。用 `verify all`、`tables`、`figures` 重建证据。旧实验定义和冻结源码未改。GitHub 收录六份分组汇总、三张图以及补充的 `transfer.csv`、`trajectory.csv` 和 `transfer_dynamics.csv`。同包 `compact` 从本地明细重建汇总，`dynamics` 从已保存的 500 抽重建六个时点的预测和结构指标。完整训练记录、积分明细及约 20.6 GB 原始归档只存本地。

## 开发与稿件资料

[学习 notebook](../test/learn.ipynb)、[独立探索](../test/tuning/)与 [BNN 稿件和笔记](../papers/bnn/)保留。BNN 笔记整套迁移，内容未改。

## 固定多项式分量与网络内保留 · 开发前记录

固定分量迁移待执行。开始于 main `3d51a8ab34659803b7fadcb5c49e70dfef22a388`，工作树干净。单独用 `component_transfer`，保留旧归档与冻结源。开发用 811–813，正式种子待核查，开发时仅授权本地执行。

## 方案 6.2 执行结果 · 2026-12-20

开发前记录中的待执行状态已结束。本轮从干净的 main `3d51a8ab34659803b7fadcb5c49e70dfef22a388` 接续，工作树新增[独立实现](../experiments/bnn/component_transfer/)和[协议生成代码](../experiments/bnn/component_transfer/protocol.py)，本地原始冻结协议的规范摘要为 `ba14f20de7782aa6a71fc850fe6bbb6f9f5ab4431a7171db060cc85c72495700`。源码逐文件摘要在协议中。旧入口与旧结果未改。本轮同步范围为报告、三张图、源码、测试和研究记录。七份 CSV、含逐种子开发结果的冻结协议和完整归档仅保留在本地。

开发 811–813、四形状、两档样本量，24 个直接教师及 360 个网络结果，实际训练 348 次。统一采用代数结构。平方、乘积和正弦交互均触发扩宽，保留 20、64 两档双隐藏层。正式用 32001–32019 的十个奇数、六形状、100/2,000 行。120 份教师，840 + 600 条网络结果，纯截距共三份，复用 15 + 12 条，实际训练 825 + 588 次。无数值失败。开发与正式共 1,944 份末轮或直接读数，网络另存合并起点积分与四个诊断时点。

Windows nf311、Python 3.11.14、Torch 2.2.2+cu121、RTX 4070 SUPER、4 线程、TF32 关闭。149 项 BNN 测试通过，两宽的保护、续训、教师隔离和重载已实测。旧正式 31001 平方的三种对照逐值复现。所有条件通过 `verify all`，七份 CSV 复算哈希一致。本地 `data/bnn/component_transfer` 约 90.4 GB，Git 忽略。见[中文报告与复算命令](../results/bnn/component_transfer/研究说明.md)。已有本轮本地归档和冻结协议时，从仓库根目录用 `python -m experiments.bnn.component_transfer.tables all`，再运行同包 `retention` 与 `figures`。无待补实验。

## 持续多项式辅助学习 · 2026-12-20

从干净的 main `d2584234bdaf261bfb925cfcaefeb340a41b56f9` 开始，[新实现](../experiments/bnn/poly_input/)独立于原入口。原归档 `data/bnn/component_transfer/formal/` 的同一数据、置换、折号、40 份 `poly/teacher.npz`、普通与保护方案读数均已核对。新协议 `data/bnn/poly_input/protocol.json` 的规范 SHA-256 为 `ddaf50320994fb92007b91a07e1bd891a290e224bf7617219241f69dcdcb797a`。同一批十个奇数种子 32001–32019，2,000 行正弦交互、混合和 100 行乘积每层 20，2,000 行平方每层 64。双隐藏层、M50、Smooth Step 宽度 1、两阈值、恒等 slab、六层双 128 单元 MADE。Adam 0.0003、裁剪 5、全批 32 抽，联合训练至 2,000 步。原高斯坐标初始化和抽样基底匹配，新增权重独立流，扩维后的排列与 IAF 参数不能逐值匹配。

80 条训练轨迹、160 个检查点均已完成，无数值失败。`data/bnn/poly_input/formal/形状/种子/样本量/` 下分别存 `plain/` 和 `assisted/` 的 `1000.pt`、`2000.pt`，合计约 76.66 GB，`scores/` 另含 240 份评分（含 80 份历史读数）。该目录仅存本地。[结果及命令](../results/bnn/poly_input/研究说明.md)含图表和五个小型 CSV。本轮同步范围为代码、测试、研究记忆、报告、三张图及五张小型汇总表。

Windows、RTX 4070 SUPER、nf311 Python 3.11.14、Torch 2.2.2+cu121、4 线程、TF32 关闭。运行 `python -m experiments.bnn.poly_input.development`、同包 `run`、`verify --replay`、`tables` 与 `figures`。仅用 `fits.csv` 时，执行 `tables --from-fits` 和 `figures`。BNN 160 项测试通过，20/64 宽开发普通轨迹、辅助断点续训、40 条正式普通第 1,000 步轨迹及抽样逐值复现。160 个检查点均核验，32001 的 16 个检查点重新抽样评分通过。最大配置 1,070 列、143,749 潜坐标，分块省略 MADE 固定零区域，保留全部活跃连接。

## 2026-12-22 · MSI 实际部署及旧档案变动

本机与远端 main 在启动前均核至 `28f932dd2aaa67d4a499111af67540f40fdb0dcb`。六份研究记录已有改动，工作树亦有未跟踪实验代码。此次单独冻结运行所需的 38 个文件，源码清单版本 `efc0456152f9521e03bf90bec3fa992029b90a55917f39b2641724a4ce62ea39`，协议 SHA-256 `147d5e25e370fbf1aef0eebdd780f2b1eaee9674527b7a2c15e7c37808ef4c42`。本地 `data/bnn/msi_bnn/msi_bnn_20261221_28f932d_a/` 留有源码包、协议、校验与调度回执。实际运行根目录为 `$HOME/NFlow/msi_bnn/bnn_20261222_28f932d_a`，大断点位于 `/projects/standard/$ACCOUNT/shared/$USER-NFlow-bnn_20261222_28f932d_a`。详见[作业和取回说明](../experiments/bnn/msi_bnn/README.md)。

原 MSI nf311 为 CPU 构建，在运行目录另建 gpu-env，沿用 Python 3.11.15，Torch 2.2.2+cu121、NumPy 1.26.4、SciPy 1.14.1、sklearn 1.5.2、pandas 2.2.3、Matplotlib 3.9.2。正式训练固定 A100-SXM4-40GB、float32、关闭 TF32，每分片 6 CPU、主机 8 GiB、临时盘 2 GiB。先验及数据生成沿用原入口，开发正弦 730101–730108、独立确认 730201–730220、迁移 730301–730320，每份 2 次。生产配置见 `resources.json`，预算和 Slurm 账目分别见 `budget.json` 与 `jobs.json`。监控入口 `nflow_bnn_status` 在冻结训练包之外，去除合并数组与逐分片账目的重复计数。

本轮清理后，早期记录里的本地与 MSI 归档路径只描述当时留存状态。旧 BNN 断点和抽样需重跑才能还原，原报告、配置及汇总继续保留。本地清理清单为上述部署目录的 `old-*-removed.csv`，MSI 清单位于本批 `cleanup/`。仅精简 NFlow 内旧 RAT-Flow 模拟与预实验文件，保留 3deb 正式拟合、100C 匹配输入与参考链、MFVB、MH 收敛和计时、实际数据、敏感性汇总和论文冻结材料。独立发布仓库未改动。无本次 GitHub 提交或同步。

## 2026-12-22 · MSI 整批完成，结果已回传

运行 `bnn_20261222_28f932d_a` 在美国中部时间 00:45:24 放行，04:58:03 生成完成回执，用时约 4 小时 13 分钟。26 项作业完成，1,344 次去重拟合全部核验。每次 2,000 步和 500 抽。按唯一拟合汇总实际训练计时为 32.03 小时，未计排队、读写和汇总开销。该计时不等同于调度器计费时长。

本地 `data/bnn/msi_bnn/returns/bnn_20261222_28f932d_a/` 已收到 `complete.json` 和 `compact.tar.gz`。归档 SHA-256 为 `6aec4e4cd3f50a064c0f7f59f1c8ea9c2a441d967e8604953f5d3aa957fe8326`。5,409 个成员、源码与协议、6 份阶段签名及选优记录已核对。按归档的拟合记录重建逐次表及其余 8 张 CSV，与回传内容一致。完整原报告见 `compact/report.md`，另有[本地结果解读](../results/bnn/msi_bnn/README.md)。完整断点约 177.51 GB（按 1,344 份末轮文件回执求和，另有预热状态），保留在 MSI。

对同一数据种子，归档所有方法和重复使用相同数据指纹。Windows 按种子重建数据时 48 份原始字节指纹均与 MSI 有差异。本机切分索引为 int32，转 int64 后有 6 份吻合，仍有差异的原因未全部定位。用保存的预测复算 1,408 条去重读出，A 判定及失败原因全部相同，B 信号 R² 最大绝对差为 0。正弦 A 的 SSE 最大绝对差 7.52×10⁻⁶，乘积为 0。需要逐字节复核时以 MSI 运行目录的 `datasets/` 为准。

回传时本地 HEAD 与 GitHub main 均为 `28f932dd2aaa67d4a499111af67540f40fdb0dcb`。遵循 `compact/merge.md` 增量更新本地科研记录，原始材料未覆盖。尚未提交或同步 GitHub。

## 2026-12-22 · MSI 正弦开发精调已托管

批次 `finetune_20261222_79dd0ab_a` 在 MSI `$HOME/NFlow/msi_bnn/finetune_20261222_79dd0ab_a`。本地 main 与 GitHub main 的提交基点为 `79dd0ab10ed986f4dd0e23a0107912ab997e92ac`。当前[精调程序](../experiments/bnn/finetune/)、依赖的上批 MSI 代码、新测试和本地科研记录包含未同步工作。实际部署以 42 个文件的源码清单为准，revision 为 `182b349a3da654bbcb765816f33b23c5a5e77281f5161bac65ea878ccaa067b5`，本机 `data/bnn/finetune/finetune_20261222_79dd0ab_a/` 留有源码、协议及回执，本轮未上传 GitHub。

[设计](../experiments/bnn/finetune/bundle.py)固定正弦数据种子 842201–842205，A 加 90,000,000，每份数据四次独立启动。初始化、Flow、训练 MC 和末轮抽样流分别固定。只有 A 选重复，B 用于开发选型。正常新增 24 + 12 + 68 种配置，对应 480 + 240 + 1,360 次拟合，另有 80 + 80 个复用单元。合计最多 4,160,000 次更新。分支无法选优时实际数量随之缩减。

**实测环境**　短测 10919622 在 aga43 成功退出，耗时 52 秒。复用上批保留的 `gpu-env` 与 `nf311`，Python 3.11.15、PyTorch 2.2.2+cu121、CUDA 12.1、NVIDIA 驱动 580.196.11、A100-SXM4 40 GB。NumPy 1.26.4、pandas 2.2.3、SciPy 1.14.1、scikit-learn 1.5.2、Matplotlib 3.9.2。本地 30 项测试和合成结果完整打包验证通过。MSI 13 项 CPU 测试和 6 项 GPU 测试通过，三种架构各跑 12 步并评价 500 抽，未计入正式结果。

| MLP / MADE | 峰值显存 MiB | 短测稳态步时 P90，秒 |
|---|---:|---:|
| 20–20 / 128 | 2,840 | 0.04691 |
| 48–48 / 256 | 4,586 | 0.04496 |
| 40–40–40 / 256 | 4,616 | 0.04896 |

**调度与成本**　msigpu 分区，每分片 1 张 A100、6 CPU、32 GiB 主存、4 GiB 节点临时空间，最多 40 卡并发。训练默认每块 256 抽，补缺可减小分块，仍累计 256 抽后统一裁剪梯度。主数组 120 / 60 / 340 个分片，上限 20 分钟。各阶段两轮补缺，每轮 40 / 20 / 114 个分片，上限 54 分钟。msismall 的 CPU 任务各 4 CPU、16 GiB、60 分钟。按三种短测外推约 52–83 个 GPU 小时，未承诺排队或总历时。主数组申请时间上限合计 173.33 卡时，计入两轮补缺上限 486.53 卡时，完整结果直接跳过。

| 顺序 | 主任务 | 第一轮补缺 | 第二轮补缺 | 核验及选优 |
|---|---:|---:|---:|---:|
| prepare | 10919885 | | | |
| s1 容量 | 10919886 | 10919887 | 10919888 | 10919889 |
| s2 梯度裁剪 | 10919890 | 10919891 | 10919892 | 10919893 |
| s3 预热与学习率 | 10919894 | 10919895 | 10919896 | 10919897 |
| finish | 10919898 | | | |

[调度程序](../experiments/bnn/finetune/slurm.py)登记全部 14 个作业、873 个任务槽，检查 Slurm 依赖和范围后释放 prepare。各阶段以 prepare 或上一阶段核验成功为前提。主数组、两轮补缺和核验之间依次使用 afterany。finish 在第三次核验结束后运行，再复核三阶段结果。科学失败照常记录，基础设施故障使用原种子补缺。部署目录中的 `jobs.json`、`dependencies.json` 和 `verification.json` 保留登记及核验信息。

**存储**　清理后项目组配额余约 1.66 TB，个人余约 148 GB。临时断点在本批专用 `/projects/standard/$ACCOUNT/shared/$USER-NFlow-finetune_20261222_79dd0ab_a/fits`。通常 40 个分片同时替换大型断点约 55.25 GB，极端故障堆积按 1,331.61 GB 估算，长期保留文件按 8.34 GB 预留。每个结果通过校验即清理对应断点。最后验证压缩包后清理五份共享数据。保留轻量标量、轨迹、配置与汇报。

**只读监控**　在 NFlow 根目录运行 `.\experiments\bnn\finetune\MSI-status.cmd`。PowerShell 7 中亦可按以下方式加载后重复查询。

```powershell
. .\experiments\bnn\finetune\Watch-BNNFinetune.ps1
Watch-BNNFinetune
```

在 MSI 的 home 目录中可执行以下命令。

```bash
python3 -B NFlow/msi_bnn/finetune_20261222_79dd0ab_a/src/experiments/bnn/finetune/status.py --root NFlow/msi_bnn/finetune_20261222_79dd0ab_a
```

完成后由 [汇总程序](../experiments/bnn/finetune/analysis.py)在批次目录生成 `compact/report.md`、`summary.csv`、`runs.csv`、`best_of_4.csv`、`selection_record.json`、图及 `memory.md`。届时从本地运行 `.\experiments\bnn\finetune\MSI-results.cmd` 仅取回 `complete.json` 与 `compact.tar.gz`，校验后解至 `data/bnn/finetune/returns/finetune_20261222_79dd0ab_a/compact/`。本次交接尚无正式结论。

2026-12-22 14:49:36 CST 通过本机 `Watch-BNNFinetune -DeploymentSession` 复用已认证终端实际查询。prepare 已完成，s1.a0 的 120 个分片等待资源，已核验 0/480，后续作业等待依赖，异常分片及计算问题均为 0。交接后正常查询无需 `-DeploymentSession`，不依赖这次连接。

## 2026-12-22 · 正弦精调完成回传

批次 `finetune_20261222_79dd0ab_a` 于美国中部时间 20:22 生成完成回执。已在 `data/bnn/finetune/returns/finetune_20261222_79dd0ab_a/` 校验压缩包、33 个文件、源代码清单和冻结协议。重建逐次记录后 2,080 个独立训练摘要、三阶段签名与选优决定均匹配。阶段逻辑数量为 480、320、1,440，新增分别为 480、240、1,360。第三阶段有 8 个单元由首轮补缺数组完成。2,078 次达到 2,000 步，另 2 次因非有限 ELBO 或梯度提前结束，实际 4,156,469 次更新，合计 45.51 个 GPU 更新小时。

[发布目录](../results/bnn/finetune/README.md)已推送到 GitHub main，提交 `7bc6ed9ce7969c932ae541451fe30440702130ec`。仅发布 17 份报告、图和轻量表格。完整 13,430 行标量轨迹、作业记录和原回传包保留在本地，实验程序与科研记录未随本次结果提交。

<!-- iaf_a_20261224_7bc6ed9_a -->
## 2026-12-24 · 联合 IAF 方案 A

已核验 55/55，11 个选择记录和最终表格均通过原向量复算。 本机进程本次启动时间 2026-12-25T02:33:40.805413+00:00。工作树提交基点 `7bc6ed9ce7969c932ae541451fe30440702130ec`，实际源文件摘要 `568c44950666ba8383fe4ca7abbc440db77b1ba8bc7443b03e99d3dfee743b1b`。训练结束时尚未上传。

[独立入口](../experiments/bnn/iaf_group_a/control.py)使用 `%USERPROFILE%\anaconda3\envs\nf311\python.exe`，Python 3.11.14，PyTorch 2.2.2+cu121，CUDA 12.1，NVIDIA GeForce RTX 4070 SUPER，驱动 610.88，float32，TF32 关闭。21 项测试及 11 组 GPU 短测通过。沿用上一批的单通道边界 degree 和验证 A 规则。正弦数据种子 842206，验证种子 90842206。每轮 11 组共用随机流，五个启动独立。

本地 `data/bnn/iaf_group_a/iaf_a_20261224_7bc6ed9_a/` 内有 source、manifest.json、accepted.json、acceptance.log、pilot.json、train.log 与拟合目录。结果目录 `results/bnn/iaf_group_a/iaf_a_20261224_7bc6ed9_a/`。在 NFlow 根目录运行 `.\experiments\bnn\iaf_group_a\status.cmd` 查看进度，同目录 resume.cmd 恢复，recompute.cmd 在完成后复算。
<!-- /iaf_a_20261224_7bc6ed9_a -->

### 2026-12-24 · 联合 IAF 方案 A 结果发布

已按用户后续指示推送[总览](../results/bnn/iaf_group_a/README.md)、原报告和四张表，远端 main 已核实为 `5e9b8c65d4f252231c662f5af61ed11098fa9bb6`。原始数据、抽样、程序和本地记录未随本次提交上传。

## 2026-12-26 · Smooth 四行消融已提交 MSI

根据本地任务书 `DSS_LVR_Ablation_MSI_Codex.md` 和用户执行指示，在 `main@5e9b8c65d4f252231c662f5af61ed11098fa9bb6` 的当前工作树实现[独立入口](../experiments/bnn/ablation4/)。历史未提交实现及研究记录保留，未改稿、未清理历史、未提交或推送 GitHub。仅将运行所需源码、测试、配置、参考检查和任务表同步到 MSI。

**冻结版本。** 批次 `ab4_20261226_5e9b8c6_a`。本地 `data/bnn/ablation4/ab4_20261226_5e9b8c6_a/` 留有 worktree.txt、source.json、src/、manifest.json、tasks.csv、reference.json、site.json、各阶段回执及 last-status.json。38 份代码和测试的版本摘要为 `b2b47ebf55fcca00c0226a2990c05e34ded11e6fbb7b1e708f4696e59f940c2d`。源码包 SHA-256 为 `2fca0491f80e22e1ff319b6e9daff6126374cd50c36ee6288c99fa3121ad076e`。MSI 已核对包及全部 43 项文件摘要。

**设计与检验。** [清单与协议](../experiments/bnn/ablation4/protocol.py)固定 Smooth 400–499，100 份独立数据各四行、每行一次，按 seed 轮换运行次序。原 CPU Torch 数据流，划分种子加 123456，4,000 训练、1,000 无噪 B。含噪 A 使用种子加 90,000,000 的原序前 1,000 行。[初始化、置换和抽样](../experiments/bnn/ablation4/models.py)单独分流。详见 [DECISIONS](DECISIONS.md) 与 [THEORY](THEORY.md)。稀疏三行共享阈值配置，前 225 步仅似然强制全开。四行均为 200–20–20–1，六层联合 IAF，双层 64 单元 MADE，尺度上限 3，SmoothStep 宽度 2.25，Adam 0.0003，全局裁剪 40,000，完整 KL。全批 2,000 步，每步 256 抽，末轮 500 抽。Dense 只有 4,461 个 U 坐标。稀疏三行为 4,703 维。

本地 nf311 使用 CPU 版 PyTorch 2.2.2，28 项检查通过，含合成 400 键的端到端复算、损坏回执补缺、调度依赖和回传冲突保护。固定输入下第 4 行与上一批 05 的首步前后预测、log q、联合变换、目标和首次梯度最大差均为 0。实际沿用旧单通道算法，未重建。六层两套 degree、掩码与排列摘要见 reference.json，四行 MADE 有效权重数为 2,582,016、2,721,408、2,721,408、2,721,556。

**MSI 托管。** 远程根目录 `$HOME/NFlow/msi_bnn/ab4_20261226_5e9b8c6_a`，作业登记 jobs.json，依赖核对 dependencies-1.json，日志 logs/，环境 environment.json，预算 budget.json。复用原环境 Python 3.11.15、PyTorch 2.2.2+cu121、CUDA 12.1、NumPy 1.26.4，float32、TF32 关闭。QOS normal，GPU 分区 msigpu，分区 QOS common_agate。提交前个人余量约 148 GB、660,907 个文件，按 4 GB 和 20,000 个文件预留预算。

| 作业 | Slurm ID | 已核对的申请和依赖 |
|---|---|---|
| 独立 GPU 预检 | 11286455 | 已完成。aga08 上的 NVIDIA A100-SXM4-40GB，驱动 580.196.11。seed 999 四种方法各 16 步，稀疏行两阶段各 8 步，末轮 500 抽。实测峰值分配约 1,974 MiB。微型汇总及复算通过，不计入正式数据 |
| 数据准备 | 11286772 | msismall，4 CPU，16 GiB，30 分钟。校验 100 个唯一指纹，每份数据只存一份 |
| 正式训练 | 11286773 | afterok:11286772，数组 400–499，最多 40 个同时运行。每个元素一张 A100，6 CPU，32 GiB 主存，4 GiB 临时空间，20 分钟，四行依次启动独立进程 |
| 汇总与复算 | 11286774 | afterany:11286773，msismall，4 CPU，16 GiB，30 分钟。缺项生成 incomplete.json。齐全后先锁定 A，再对所有可评 B 打分，复算一致才生成 complete.json |

**使用。** 在本地仓库根目录执行 `.\experiments\bnn\ablation4\MSI-status.cmd`。已通过部署会话实测。正常查询不提交作业，完成后只拉取 compact 内 12 个文件和完成回执，核对摘要与键后将结果写入 `results/bnn/ablation4/ab4_20261226_5e9b8c6_a/`，补写 STATE、REPORT、ONGOING，冲突另存 pending 文件。远端不会主动写入离线电脑。上轮未通过 A 者无 B 分数，本轮保留全部可评 B，跨五份数据择优，另按十份分组分析联合筛选影响。

仅在上批调度终止且仍缺项时执行 `.\experiments\bnn\ablation4\MSI-recover.cmd`。程序只对有缺口的 seed 提交数组，跳过已核验键，数值失败不补种子，重新挂接汇总。已在模拟调度与损坏记录上验证补缺逻辑，未对正常运行的作业实际补交。若需单独复算，在 MSI 获配的 CPU 节点进入该批次根目录，执行 `source ./activate.sh && cd src && python -B -m experiments.bnn.ablation4.pipeline recompute`。原始预测、对齐的结构事件和数据均留在 MSI。

2026-12-26 06:36:58（MSI 中部时间）实测监控回传。独立 GPU 预检与数据准备均已完成，100 个数组元素等待资源，已核验 0/400，汇总等待训练。未出现已知基础设施异常。远程尚未完成，本地尚未收取正式结果，未写入本批成绩。

<!-- ab4_20261226_5e9b8c6_a-verified -->
## 2026-12-26 · Smooth 四行消融回传

[四行消融报告](../results/bnn/ablation4/ab4_20261226_5e9b8c6_a/report.md)已在 MSI 完成，400 条拟合记录、80 条选择和 40 条分组汇总已独立复算。远程完成于 2026-12-26T13:33:51.121506+00:00。小型结果已收回并通过本地校验，未同步 GitHub。
<!-- /ab4_20261226_5e9b8c6_a-verified -->

### 2026-12-26 · 四行消融结果发布

按用户后续指示，[四行消融总览](../results/bnn/ablation4/README.md)、原报告、8 张 CSV、JSON 汇总和 LaTeX 表格已发布。核验 GitHub main 为 [4a97d6b](https://github.com/Haoyu-Alan-Ji/NFlow/commit/4a97d6b33cd194a263426744a49fbe98436b6820)。本机已收齐 12 份轻量文件，摘要与回执逐份一致。本地导入文件 memory.md 已排除，未推送原始数据、抽样、程序或内部记录。

## 2026-12-26 · 同数据五启动，MSI

[本轮实现](../experiments/bnn/multistart550/)基于 main 的 `e3f2501b69f410b7f993ed1a1db9ffd754841278`，与任务书指定版本一致，运行时含本地新增代码。批次 `ms550_20261226_e3f2501_a`，源码摘要 `5cac799cd8bd773937feac646f14db43b4bf6fdd4366268e8abefcf3f7c122c9`。复用的上批训练与模型源文件和 MSI 留档一致，包入口已经改为相对家目录。运行清单、分流映射、校准、回执与测试留在本机 `data/bnn/multistart550/ms550_20261226_e3f2501_a/`，MSI 原始目录为 `~/NFlow/msi_bnn/ms550_20261226_e3f2501_a/`。

正式 80 份场景数据、110 组、550 次拟合。历史留档未查到数据种子重叠，按默认值用 `s=6100+10d`、`run_seed=s+r`，d 取 0–9，r 取 0–4。相关场景真列从 1 起算为 10、30、…、190，其余为前十列。独立校准样本相邻列 Pearson 相关约为 0.2496、0.4998、0.7497。同一 p 的 Full 共用对齐随机流，跨 p 仅按设计共享数据前缀、响应与划分。原始输入、两层 20、六层 IAF、64×64 MADE 和原始 ELBO，2,000 步，稀疏前 225 步强制全开。每步固定 256 抽，p 为 200、500、1000、4000 时分别每块 256、256、128、64 抽，累积后统一裁剪和更新一次。14 个时点使用独立的固定 64 抽诊断，末轮 500 抽分块读出。

本机源码及独立快照均通过 26 项测试。固定输入下四行旧版预测、log q、ELBO、梯度和首次 Adam 更新逐值一致，分块梯度相对差小于 2.7×10⁻⁷。MSI 快照逐文件校验通过，Python 3.11.15、Torch 2.2.2+cu121、CUDA 12.1、NumPy 1.26.4、SciPy 1.14.1。独立预检 11345086 使用种子 7090，在 A100 上先测 p=4000，预检结果排除在正式分析之外。

独立预检 7/7 通过，每次 16 步，稀疏行在第 9 步切回自然门。500 抽读出与 21 份轻量文件独立复算通过，分项梯度最大相对差 5.39×10⁻⁷ 以下。p=4000 实测峰值分配 15,211 MiB，峰值预留 18,848 MiB。按实测值估算存储预留 11 GB。

MSI 中部时间 20:30:18 放行。准备 11345325 成功后四个 GPU 数组分别执行 p=200、500、1000、4000 的 400、50、50、50 次拟合，作业号依次为 11345326–11345329。每元素一张 A100、6 核、48 GiB 内存，时限依次 10、10、13、29 分钟，账户 A100 上限 40 张。11345330 等全部数组结束后检查缺口，再锁定 A、评 B、生成报告、从原始记录独立复算。两个 CPU 作业各 4 核、40 GiB、90 分钟。调度依赖已核验。

在本地仓库根目录运行 `.\experiments\bnn\multistart550\MSI-status.cmd`。完成后同一命令校验并收取轻量文件到 `results/bnn/multistart550/ms550_20261226_e3f2501_a/`，按批次补记 STATE、REPORT 和 ONGOING，保留手工修改。全部作业终止且有缺口时运行 `.\experiments\bnn\multistart550\MSI-recover.cmd`，只重提损坏或缺失的原键并重新挂接汇总，数值失败不重训。

20:31:56 本机实测，正式准备通过，80 份数据指纹、10 个划分与 550 个拟合引用已核验。四个 GPU 数组均在按优先级排队，正式 0/550，数值失败和基础设施异常均为 0。汇总等待全部训练结束。已用模拟回执测试本地接收和研究记录合并，尚无正式结果回传。本轮仅部署至 MSI，未同步 GitHub，未改论文。

<!-- ms550_20261226_e3f2501_a-verified -->
## 2026-12-27 · 同数据五启动回传

[同数据五启动报告](../results/bnn/multistart550/ms550_20261226_e3f2501_a/report.md)已在 MSI 完成，550 条拟合终态、110 组五选一和 3,410 个子集选择已独立复算。远程完成于 2026-12-27T06:01:05.712133+00:00。小型结果已收回并通过本地校验，未同步 GitHub。
<!-- /ms550_20261226_e3f2501_a-verified -->

### 2026-12-27 · 同数据五启动结果发布

上述“未同步”记录的是自动回传时的状态。用户随后授权更新 GitHub。本次发布含[实验代码和测试入口](../experiments/bnn/README.md)、[11 组对照](../results/bnn/multistart550/README.md)、25 份已复算的轻量文件和相关研究记录。原始模拟、逐抽门事件、完整预测、站点配置、作业日志和本机回执不随仓库发布。

MSI 最终状态为 550/550，全部完成 2,000 步，数值失败、基础设施异常和评分缺失均为 0。回传的 25 份文件与回执逐份一致，46 个运行快照源文件经 LF 统一后与本地一致。发布前 26 项测试通过。用逐次记录重建的 3,410 个 A 选择及 110 个五选一结果与导出表相符，7,700 个诊断时点齐全。模型表现及失败原因见[结果索引](REPORT.md)。

## 2026-12-27 · 高维与高频交互的深度实验已托管

[实验入口](../experiments/bnn/depth_tuning/) · [配置](../experiments/bnn/depth_tuning/design.py) · [选型](../experiments/bnn/depth_tuning/selection.py) · [调度](../experiments/bnn/depth_tuning/schedule.py)。本轮从干净的 main@dd50bfa0a94b5121fe51d344b741ebf1d1b197eb 开始。运行的是该版本加本轮未提交实现，源码摘要 `8207d2a28327fd0ab97ff6313747f499ba1600b3c45f42a2734fa953b580ab13`，逐文件核验 56 项。批次 `depth_20261227_dd50bfa_a` 位于 MSI 的 `~/NFlow/msi_bnn/` 下。本机 `data/bnn/depth_tuning/` 下同名目录保存 manifest、来源、资源估算、测试和部署回执。未改论文，未同步 GitHub。

沿用上批生成器与总体校准。各份 4,000 训练、1,000 含噪 A、1,000 信号 B。开发 7200、7210、7220，独立确认 7300 至 7390 每隔 10 一份，p=4,000 短探针 7400、迁移 7410 和 7420，预检 7500。每份正式数据五启动，按维数和用途分流，每个启动的训练随机流间隔 8,192 步。全批 256 抽，末轮 500 抽，固定诊断 64 抽。四条分支各自用开发 A 晋级，确认和迁移配方锁定后才生成对应数据。先保存五选一再评 B。完整启动上限 3,345，短探针至多 20，另有开发至多 60 条、确认至多 200 条轨迹可延长。延长重建并比对模型、Adam 和随机流状态，单列重放成本。

本机工作树及独立快照各通过 31 项测试。MSI 环境为 Python 3.11.15、PyTorch 2.2.2+cu121、NumPy 1.26.4，CUDA float32 关闭 TF32。A100 40 GB 预检 `11397702` 八档全部通过，分项梯度最大相对误差低于 7.8×10⁻⁷，峰值 25,646 MiB，最大检查点 9.29 GB。按各档稳态步耗时第 90 百分位及探针实测估计首轮 95.2 GPU 小时，全量上限方案约 273.4 GPU 小时，含重放，不计排队。预计预留 22 GB、85,000 个文件。预检时个人剩余 145.81 GB 和 650,392 个文件。

13:55:41（明尼苏达）放行首轮 121 个配置共 1,815 次。准备 `11397846` 成功后启动四组数组 `11397847–11397850`，各 495、330、825、165 次，分别限 16、17、11、12 分钟。每项在 msigpu 申请一张 A100、6 核、64 GB 内存，账户 A100 并发上限 40。四组终止后 `11397851` 核验并按 A 选型。后续由 MSI 依次生成第二阶段两轮、按条件延长至 4,000 和 8,000、独立确认、确认续训、迁移与短探针、汇总复算作业号，空阶段直接跳过。有缺口则停在当阶段。准备和选型在 msismall 用 4 核、20 GB、60 分钟，最终汇总与独立进程复算使用 4 核、80 GB、150 分钟。

登录 MSI 后执行 `~/NFlow/depth-status` 看单次状态，`~/NFlow/depth-status --watch` 每分钟刷新至完成并展示摘要，`~/NFlow/depth-status --report` 在复算后展示完整报告。可随时退出监控。作业登记、日志、最终报告分别在批次下的 `jobs.json`、`logs/`、`compact/report.md`。在本机仓库运行 [MSI-status.cmd](../experiments/bnn/depth_tuning/MSI-status.cmd) 查询，独立复算成功后可收取轻量结果至 `results/bnn/depth_tuning/` 同名目录并增量更新研究记录。[MSI-recover.cmd](../experiments/bnn/depth_tuning/MSI-recover.cmd) 仅在原作业结束后补齐缺失或损坏的原键并重挂后续依赖。原始数据、预测和逐抽门事件留在 MSI。

13:56:54 实测，本机和 MSI 状态入口均可用。准备作业完成，日志确认开发集 6 份。四个 GPU 数组等待资源或优先级，正式完成 0/1,815，数值失败与调度异常均为 0。后续阶段已登记，尚未生成作业号。未回传正式结果，定量结论待复算。

<!-- depth_20261227_dd50bfa_a-verified -->
## 2026-12-28 · 深度与门控切换回传

[深度与门控切换报告](../results/bnn/depth_tuning/depth_20261227_dd50bfa_a/report.md)已在 MSI 独立复算并回传。3165 条轨迹含短探针，3180 个端点，636 组五选一。完成时间 2026-12-28T09:35:27.593961+00:00。运行快照 8207d2a28327fd0ab97ff6313747f499ba1600b3c45f42a2734fa953b580ab13。本机校验通过，未同步 GitHub。
<!-- /depth_20261227_dd50bfa_a-verified -->

### 2026-12-28 · 深度实验结果发布

上面的“未同步”记录自动回传时的状态。用户随后授权发布。本次更新含[实验代码与测试入口](../experiments/bnn/README.md)、[独立确认与迁移概览](../results/bnn/depth_tuning/README.md)、22 份轻量文件和本轮研究记录。MSI 最终汇总作业 `11454059` 完成，调度异常为 0。3,145 次正式启动中，初筛和第二阶段各有一次非有限梯度，独立确认 500 次均完成。15 条开发轨迹续至 4,000 步，无 8,000 步或长程确认。各阶段尝试用时合计约 135.1 小时，含重放，不含排队与预检。

发布前逐项比对回执和冻结源码，22 份文件与 56 项源码摘要均一致。31 项本机测试通过。已核对 63,053 个诊断时点、636 组 A 选择和 3,100 个确认集启动子集。原始数据、模型、登录配置与运行回执未纳入发布。

### 2026-12-28 · 历史存储与首层 U 实验

按用户确认保留上一轮深度实验的完整正式复算材料。清理前核对本地轻量结果、MSI 汇总与回执。清理后在 MSI 清点到 3,180 个正式端点和 29 份数据。删除更早的精调、消融和 550 次启动遗留拟合、数据及日志，以及旧预检数据，共 16,303 个文件、2,546,080,687 字节。本机清除旧 IAF A 的 111 个数据和拟合文件、529,343,722 字节。保留代码、报告、轻量表和共用 GPU 环境。已清除原始档案的早期实验若需逐抽复算，须先重跑相应任务。

[首层初始化实验说明](../experiments/bnn/u_init/README.md)与[实现](../experiments/bnn/u_init/)基于 main 的 `5ff89e6ea1da1c2f2dfff5d849ec6c9870384732`，批次 `uinit_20261228_5ff89e6_a`。本地 27 项测试通过，含上一轮基准对齐、调度边界、训练信息隔离和子集选择。上传时校验 69 项代码、测试及说明，源码摘要 `10b7a9e87577b01fb336e9b85b98cda8f98d194d3c425d737346018bfc022525`。MSI 采用 Python 3.11.15、PyTorch 2.2.2+cu121、NumPy 1.26.4、SciPy 1.14.1。独立 A100 预检作业 `11492532` 单列，正式训练计划为 475 次开发、1,600 次确认。

MSI 批次位于 `~/NFlow/msi_bnn/uinit_20261228_5ff89e6_a/`，登录后执行 `~/NFlow/uinit-status --watch`。本地部署记录在 `data/bnn/u_init/uinit_20261228_5ff89e6_a/`，用 [MSI-status.cmd](../experiments/bnn/u_init/MSI-status.cmd) 收取通过独立复算的轻量表和报告。尚未向 GitHub 发布本轮实验。

清理后另移除本地历史实验下 742 个空目录，再核对上一轮的 22 份轻量结果，均与回执一致。12 月 28 日中部时间 12:30，预检仍按优先级排队。已启动本机批次目录中的 `follow.py`，沿用登录连接核对预检回执和资源预算，通过后提交首阶段并核对依赖，完成后收取结果。提交后各阶段和复算均由 MSI 作业推进。实时状态以调度器和 `last-status.json` 为准。

若提交前连接断开，先用 MSI 监控确认预检通过且没有正式作业。在 MSI 的批次目录执行 `cd src && source ../activate.sh && python -B -m experiments.bnn.u_init.schedule submit` 可完成首阶段交接。已提交的正式任务中断时，核对日志和队列后才用 [MSI-recover.cmd](../experiments/bnn/u_init/MSI-recover.cmd) 续交缺口。

**12:49 更新（美国中部时间）**。预检 `11492532` 于 12:48 通过，19 个 A100 案例使用种子 8350，各跑 12 步，不进入正式分母。三组基线与旧实现前缀匹配，梯度分解最大相对误差为 7.67×10⁻⁷，峰值已分配约 5,582 MiB（设备 40,440 MiB）。预留 78 GB 和 52,000 个文件，当前个人余额约 146.9 GB 和 62.2 万个文件。按各分组保守计时估算高频、两层高维、三层高维各需 59.78、21.37、21.78 个累计 GPU 小时，共约 102.94 小时。该估算包含启动及诊断余量，不能据此确定墙钟完成时间。

本机跟踪程序核对回执后于 12:49:41 放行开发第一阶段。Slurm 已核实准备作业 `11496496`、225 项 GPU 数组 `11496497`（并发上限 40）和 CPU 核验作业 `11496498`。先前尝试的备用提交作业未进入队列，正式提交只发生一次。后续作业由 MSI 依次生成，断开本机不影响训练与复算，自动回传需要连接。查询、回传和恢复入口见[本轮说明](../experiments/bnn/u_init/README.md)。第一阶段提交时尚无正式分数。

**13:00 更新**。CPU 作业完成 8100 至 8140 共五份训练集的分箱评分和数据核验。首个正式端点 `51f42c9b6933c972-s8100-r0-e2000` 对应 U0 × L0，在 A100 上完成 2,000 步，写出耗时 73.87 秒，调度与数值异常均为零。其余 224 个开发一任务当时仍在排队。单次训练完成不能说明模型有效，开发选型、独立确认及最终复算尚待完成。

## 2026-12-28 · 首层 U 初始化的 CPU 独立批次

MSI 批次 `ucpu_20261228_5ff89e6_a` 以 `5ff89e6` 工作树为基础，冻结源码摘要 `11d9211112d78c92498f9ff407b01b8b93bb58dd43cca5c2aa68051e8d1a68b7`。保留原 A100 作业与快照。CPU 与默认模式各通过 38 项本地测试。两批的正式配置除设备和批次标识外一致，按各自开发 A 选型，按数据份配对，见[执行说明](../experiments/bnn/u_init/README.md)。

MSI 中部时间 17:41，独立种子 8350 的 CPU 预检 `11526939` 通过。AMD EPYC 7763 上 6 组各 4 核并行，19 个配置各跑 12 步，最大梯度相对误差约 6.29 × 10⁻⁷，最大进程驻留内存 7,195 MiB。按各场景最慢配置的第 90 百分位步时外推，含诊断的 2,000 步单次预算约为高频 77 分钟、高维两层 312 分钟、三层 309 分钟。时间依节点和负载而变。预检不进正式分母。

正式训练在 `msismall` 分区运行，每次申请 4 核、15 GiB。开发三阶段各 225、50、200 次，确认 16 组各 10 份数据、每份 10 个启动，共计 2,075 次。预检后续控制作业 `11526940` 负责启动开发一。MSI 的 `~/NFlow/msi_bnn/ucpu_20261228_5ff89e6_a/` 保存登记、决定、日志和复算入口，`environment.json` 记录项目盘私有目录，存放数据、训练评分和逐次拟合。预计预留 78 GB。查询用 `~/NFlow/ucpu-status --watch`。本机同名批次在 `data/bnn/u_init/` 保留部署与预检记录，复算通过后才向 `results/bnn/u_init/` 回传轻量结果。

**18:00 进度**。17:45 开放第一阶段。准备作业 `11527728` 核验通过，8100 至 8140 五个训练集的评分摘要逐份与 GPU 批次一致。数组 `11527729` 由 100 项扩至 200 项，再到全部 225 项同时运行，共 900 核。17:58 已看到第 7 项推进至 600/2,000 步。18:00 尚无整次拟合完成，数值失败、调度异常均为零。核验作业 `11527730` 等待整组结束，再按开发 A 推进。此处只记录运行状态，方法差异须待独立确认和复算。启用本机后台监控，连接中断不影响 MSI 作业，可通过 `MSI-CPU-status.cmd` 重新收取结果。

**23:30 恢复记录**。本机旧连接在 19:28 最后一次有效查询后中断。MSI 的 CPU 第一轮完成 224 项，`11527729_87`（U3 × L0，数据 8120，启动 2，种子 8122）在 acn162 上最后记录到第 1,400 步，21:10 超过 198 分钟时限。核验 `11527730` 因这一个缺口中止。两条调度错误来自同一缺口，数值失败为零。核对作业全部结束后按原键只补第 87 项。准备 `11552837` 已完成，`11552838_87` 在 acn05 从头运行至第 100 步，实测调度上限 12 小时。新核验 `11552839` 等待该项，时限 3 小时。历史错误保留。

本轮冻结的训练源码、预检计时及 2,000 步预算不变。MSI 单核作业 `11553044` 已启动，监看 `jobs.json`，按[时限设置](../experiments/bnn/u_init/cpu_walltime.py)对本批新登记且仍整体排队的 CPU 作业提高时限。高频 12 小时，高维 36 小时，准备与核验 3 小时，最终汇总 8 小时。实际值以 Slurm 和 `walltime/guard.log` 为准。如作业已开始或数组已部分运行，保留原时限。工作树中的 CPU 调度器对新批次直接采用上述时限下限。两种本机模式各通过 40 项测试。

**23:31 GPU 对照**。A100 三个开发阶段已分别核验 225、50、200 次。开发 A 冻结 U4a、U1、L4。独立确认从 23:28 的 340/1,600 增至 23:31 的 351/1,600，总计 826/2,075。确认高维两层 137/300、三层 108/300、高频 106/1,000。作业 `11543961` 依赖这三组全部结束，当前有 18 项运行，1,231 项等优先级，调度异常和数值失败均为零。开发选择还不能回答确认阶段的成功率和方法改善。

<!-- uinit_20261228_5ff89e6_a-verified -->
## 2026-12-29 · 首层 U 初始化与十启动回传

[首层 U 初始化与高维十启动报告](../results/bnn/u_init/uinit_20261228_5ff89e6_a/report.md)已在 MSI 独立复算并回传。2075 次正式启动，开发 95 组、独立确认 160 组，核对了 163,680 个非空确认子集。数值失败 0 次。完成时间 2026-12-29T11:35:18.945527+00:00。源码摘要 10b7a9e87577b01fb336e9b85b98cda8f98d194d3c425d737346018bfc022525。未同步 GitHub。
<!-- /uinit_20261228_5ff89e6_a-verified -->

### 2026-12-29 · GPU 报告发布

上面的回传回执描述接收时点。用户随后授权同步 GPU 成果。[GPU 运行版本](https://github.com/Haoyu-Alan-Ji/NFlow/commit/ed6b352e818f4d5f8ed8010be2d0e4abe0787c26)的 69 个源码文件与 MSI 冻结摘要一致。原版通过 27 项测试，兼容 CPU 的工作树通过 40 项。已核对 [26 份文件](../results/bnn/u_init/gpu_receipt.json)，从逐次结果独立重建 320 个五次和十次选择及[16 行汇总](../results/bnn/u_init/gpu_summary.csv)。[中文解读](../results/bnn/u_init/README.md)与派生表单独保存，不改动 MSI 原表。

中部时间 10:38，CPU 单项补跑和三个开发阶段均已通过，独立确认完成 1,585/1,600，15 个高维任务仍在运行。开发 A 锁定 U4b、U4b、L2。此次发布仅含 GPU 结果。两批原始训练档案仍在 MSI。

## 2026-12-29 · 高频 RWF 与高维分层门控

**上轮状态更正**　上文首层 U 初始化进度为清理前快照。用户随后要求终止未完成的 CPU 对照并清理本轮档案。两批 MSI 原始运行目录和 CPU 项目盘档案已删除，未做 CPU 正式报告。已发布的 [GPU 轻表](../results/bnn/u_init/README.md) 和 `ed6b352e` 的 GPU 源码仍可核对。清理后无法依靠上轮原始抽样重算。再前一批深度实验及共用环境保留。

**GPU 批次已取消**　原批次 `rwf_20261229_09c3115_a`，运行快照 `803367a6dee6c54df7ee4d66a107662ff97fd22077f6d46bf9df0f0181f6a616`。2026-12-29 22:09（美国中部时间）按用户要求取消排队中的 A100 预检 `11719619` 和自动接续 `11719621`，MSI 已核对两项均为 CANCELLED，正式拟合为 0。原本地 24 组验证保留在[本地预检](REPORT.md#2026-12-29--rwf-与分层门控的本地预检)。不得从旧批次恢复。

**现行 CPU 批次**　[实现与命令](../experiments/bnn/rwf_gating/README.md)以 `09c31159a033a2a50ae39068c6403c5ec025ed34` 为基线，批次 `rwfcpu_20261229_09c3115_a`，运行快照 `e27b1fb6108266dc1a29059666001d34406e5fb8c06c355b8c4aae2112e5b835`。原清单逐项对照一致，设备和批次名已更换。88 份源码与测试文件已通过 MSI 校验，本机冻结副本的 35 项测试通过。沿用 Python 3.11.15、Torch 2.2.2+cu121、NumPy 1.26.4、SciPy 1.14.1，禁用 CUDA。代码和记录只在本机与 MSI，未改稿、未推送。

**调度**　12 月 29 日 22:36（美国中部时间）确认 msismall 预检 `11722292` 通过，接续 `11722293` 完成，正式作业全部登记并放行。数据准备 `11724839`，高频 1,300 项 `11724840`，高维两层 400 项 `11724841`，高维三层 700 项 `11724842`。训练每次占一个数组元素。尾部检测与补跑 `11724843` 确认齐备后，`11724844` 锁定 245,520 个 A 选择，`11724845` 用 260 个分片重放 1,300 个高频启动，`11724846` 最后独立汇总两次并逐文件比对。任务状态和原始存储路径见 `~/NFlow/msi_bnn/rwfcpu_20261229_09c3115_a/` 下的 `jobs.json`、`logs/`、`guard/` 与 `environment.json`。

**接续**　登录 MSI 后用 `~/NFlow/rwf-cpu-status --watch --report`。仅在自动修复未能补齐、先前作业全无活动副本后用 `~/NFlow/rwf-cpu-status --recover`。本机部署回执在 `data/bnn/rwf_gating/rwfcpu_20261229_09c3115_a/`，从仓库根运行 `.\experiments\bnn\rwf_gating\MSI-status.cmd` 取回并复核轻量结果，输出到 `results/bnn/rwf_gating/rwfcpu_20261229_09c3115_a/`。在已分配的计算节点进入批次的 src，执行 `source ../activate.sh`，再运行 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m experiments.bnn.rwf_gating.pipeline recompute`。待通过回执后按[未决问题](ONGOING.md)核对四项研究结论。

**22:49 复查**　数据准备完成，首批正式训练已开始。MSI 显示高频 200 项运行、1,100 项等资源，两组高维合计 1,100 项等资源。已有启动更新到 275/2,000 步。完整拟合回执为 0/2,400，数值失败、计算缺口及历史错误均为 0。尾部检测 `11724843` 已退出依赖等待，正在排队，尚未获得 1 核资源。MSI 会在分配后启动轮询，实际补跑事件须看 `guard/status.json` 与 `guard/events.jsonl`。正式 A 锁定、差分重放、独立复算和本地结果回传都待完成。

<!-- rwfcpu_20261229_09c3115_a-verified -->
## 2026-12-30 · RWF 与分层门控回传

[RWF 与分层门控 CPU 报告](../results/bnn/rwf_gating/README.md)已从 MSI 回传并核验。24 个配置，2,400 个正式启动，数值失败 0 次。运行源码摘要 e27b1fb6108266dc1a29059666001d34406e5fb8c06c355b8c4aae2112e5b835。
<!-- /rwfcpu_20261229_09c3115_a-verified -->

**正式完成。** MSI 于 2026-12-30 11:05（美国中部时间）完成独立复算。2,400 个启动全部跑完 2,000 步。尾部检测实际撤销了 9 个慢任务，高维两层 2 个、三层 7 个，均按原键补跑一次后完成。无未解决的缺口。1,300 个高频启动均已重放。27 个结果文件在本地与 MSI 回执的 SHA-256 一致。GitHub 版报告保留全部结果，附 22 个表格及摘要文件和[核验记录](../results/bnn/rwf_gating/rwfcpu_20261229_09c3115_a/receipt.json)。原始报告和 inclusion、trajectory、rwf、preactivation 四张完整明细表留在本机结果目录与 MSI。冻结的 88 份源码和测试对应提交 `2a69f0c`，发布后回传入口优先链接到仓库版报告。

## 2026-12-30 · Smooth 激活比较，已在 MSI 登记

[本轮入口](../experiments/bnn/activation600/README.md)及 [7 份测试](../test/bnn/)已在本地实现。main 基线 `6699aa7ae765f6fa42bea81b373ecf4f1bb3ec87`。隔离打包核对 108 份文件，源码摘要 `4777e6bfbf75c6e73f4818eeb66dbe3352955037e53c301159d22117bcbe414d`。本地预检和回归见[结果索引](REPORT.md)。未动原有稿件改动，未提交或推送。

批次 `act600_20261230_6699aa7_a`。本地与 MSI 已查旧清单和种子，未发现同批或冲突。MSI 上传与 108 份源码摘要核对通过。计算环境为 Python 3.11.15、Torch 2.2.2+cu121、NumPy 1.26.4、SciPy 1.14.1，仅用 CPU，msismall 每个训练任务 6 核、16 GiB、AVX2。MSI 在美国中部时间 18:05 已登记独立预检 `11860697` 和通过预检后自动接续的 `11860699`，依赖关系已核对。正式提交由预检和资源测算触发。运行版本见 `data/bnn/activation600/act600_20261230_6699aa7_a/source.json`。接续时先看该目录的 `launch.log`、`launch.err`、`last-status.json` 及 `received.json`，不要重复提交。

登记后 MSI 用 `~/NFlow/activation-status --watch --report`。档案在 `~/NFlow/msi_bnn/act600_20261230_6699aa7_a/`，`environment.json` 指向项目储存，`jobs.json` 记录作业。仅在作业已终止且存在缺口时用 `~/NFlow/activation-status --recover`。重建时在分配的 CPU 节点进入该批 `src` 目录，加载 `source ../activate.sh`，执行 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m experiments.bnn.activation600.pipeline recompute`。Windows 用 [MSI-status.cmd](../experiments/bnn/activation600/MSI-status.cmd)核验回传，预期目录为 `results/bnn/activation600/act600_20261230_6699aa7_a/`。

### 2026-12-30 18:19 · CPU 正式作业全部登记

预检和接续均已完成，测算见[结果索引](REPORT.md)。已用 Slurm 的排队和记账记录复核作业名、编号及依赖。数据准备 `11863663`，A、B、C 三个 200 元素数组分别为 `11863666`、`11863668`、`11863671`，尾部检测 `11863673`，A 决定锁定 `11863676`，四角重放 `11863678`（120 个分片，每片 5 个启动），汇总复算 `11863679`。此时正在排队准备数据，尚无完成的正式拟合。Slurm 持有完整流程，Windows 连接用于每两分钟查询一次并在完成后校验回传。连接中断可用 [MSI-status.cmd](../experiments/bnn/activation600/MSI-status.cmd)继续查询和回传，不要重开批次。

18:30（美国中部时间），MSI 已核验五份 Smooth 数据。训练实际启动，A、B、C 各运行 150、50、0 个，另 400 个按优先级排队。已观察到 A 的第 325 步，以及 B 的 GX 和 GH 两种策略的启动记录。完整回执 0/600，异常 0。进度以最新 `last-status.json` 及 `launch.log` 为准。

<!-- act600_20261230_6699aa7_a-verified -->
## 2026-12-31 · Smooth 预测激活与训练配置回传

[激活函数与训练配置报告](../results/bnn/activation600/README.md)已从 MSI 回传并核验。600 次正式拟合，60 个池和 260 条决定。数值失败 0 次。运行源码摘要 4777e6bfbf75c6e73f4818eeb66dbe3352955037e53c301159d22117bcbe414d。
<!-- /act600_20261230_6699aa7_a-verified -->

**正式完成。** 美国中部时间 2026-12-30 21:33:48（UTC 12 月 31 日 03:33:48），MSI 完成 600 次拟合和 600 次差分重放的独立复算。五份正式数据各 120 次，所有启动均执行 2,000 步。8 个慢任务各按原键重投一次，最终无缺口。最初的监控连接中断，22:12 通过单次查询收齐 19 份文件并验证摘要。后续以 [完成回执](../results/bnn/activation600/act600_20261230_6699aa7_a/receipt.json) 为准。

[运行快照](https://github.com/Haoyu-Alan-Ji/NFlow/tree/79c33326ba7284d77e67ad5f86feb029e3c1c557/experiments/bnn/activation600)和 MSI 的 108 份源码及测试逐项一致。发布版包含[中文报告](../results/bnn/activation600/README.md)、15 张结果表、统计摘要和回执。MSI 原始 `report.md`、逐列 `inclusion.csv.gz`、三读出 `trajectory.csv.gz` 留在本地结果目录和 MSI。发布后回传入口优先链接到仓库版。

### 2026-12-31　GH 500 实现与提交

[入口与复算](../experiments/bnn/gh500/README.md) · 批次 `gh500_20261231_3e30a41_a` · 基线 `3e30a419a83be30acfb8133ed269f3167638ad0e` · 运行源码摘要 `c7072f143cc99328776ebee5775d31c6aa0edb287c066b019dbfabdca1fe811f`。本地 29 项回归通过，另以 9460 完整形状压缩到 12 步验证全部 20 个组合和四角重放。旧表 100 个 GH 启动和 20 个池均核对原锁胜者。MSI 10:39（美国中部）已登记 CPU 预检 12056880 和成功后接续 12056881，当时尚无正式训练。预检需从旧档案读取原 A 预测再核验。正式训练采用 MSI 旧数据的逐字节副本，核对生成器、划分和替代流。

MSI 根目录 `~/NFlow/msi_bnn/gh500_20261231_3e30a41_a`，作业登记在 jobs.json，冻结清单见 manifest.json，运行环境见 environment.json。用 `~/NFlow/gh-status --watch --report` 监控，存在中断缺口时用 `~/NFlow/gh-status --recover`。Windows 根目录运行 `.\experiments\bnn\gh500\MSI-status.cmd` 收取核验后的轻量结果。复算还需保留旧批 `act600_20261230_6699aa7_a` 的原始档案。当时尚未同步 GitHub。

10:52（美国中部）已确认 MSI 预检通过，旧 100 次档案及其替代输入摘要一致，原始 A 预测复算的 20 个胜者均吻合原锁。预检 20 组合与 23 个产物重复生成一致。6 核、16 GiB、AVX2，预检进程峰值 4.10 GiB，D2 的每步耗时第 90 百分位较大值为 1.559 秒。按实测预留 36 GB，单次拟合估计 27–52 分钟，实际排队及重试另计。

已登记数据 12059506，L1–L4 分别 12059507、12059508、12059509、12059510，W1/W2 为 12059511、12059512，D1/D2 为 12059513、12059515，H1/H2 为 12059516、12059517。每个数组 50 次。尾部检测 12059520，A 锁定 12059521，交互重放 12059522（100 片，每片 5 次），复算与报告 12059523。此时待数据准备，尚无正式结果。

13:36（美国中部）监控已核验 500/500 个正式训练终点，数值失败 0。原始数据、划分与旧档案摘要均通过。尾部监测在持续过慢且确认停止后按原键补跑了 3 次，L1 的 9343、9345 由 12080968 补齐，W1 的 9307 由 12081424 补齐，均为 SiLU。原训练日志保留，补跑不增加分母。此时尚待 A 锁定与交互重放。

<!-- gh500_20261231_3e30a41_a-verified -->
## 2026-12-31 · Smooth GH 窗口、容量与步长回传

[GH 训练、容量与交互恢复报告](../results/bnn/gh500/README.md)已从 MSI 回传并核验。新增 500 次正式拟合，复用 100 次历史 GH，合并为 120 个五选一池。数值失败 0 次。运行源码摘要 c7072f143cc99328776ebee5775d31c6aa0edb287c066b019dbfabdca1fe811f。
<!-- /gh500_20261231_3e30a41_a-verified -->

13:49:30（美国中部）MSI 作业 12059523 完成独立复算。原始 A 预测锁定 100 个新池，空池 0，500 份四角重放齐全。新选模文件摘要 `3271a824818229113b3dd6413047d27ca03c1066243c4d9ebecbe88b3fc62e6d`，旧 GH 对照来自 `4777e6bfbf75c6e73f4818eeb66dbe3352955037e53c301159d22117bcbe414d`。训练和复算均使用上列 c7072f1 开头的冻结源码。新批实际运行于 AMD EPYC 7702（253 次）和 7763（247 次），每次 6 线程，float32，PyTorch 2.2.2，NumPy 1.26.4，AVX2。拟合进程峰值约 4.17 GiB。按拟合与重放尝试时间折合约 2,125 核时，不含排队、监控、预检与汇总。

13:50 本机接收 23 份轻量文件，共约 43.3 MiB，原始档案仍在 MSI。文件摘要、120 条决定、17,100 条四角差分、38,550 条轨迹及末轮 PIP 计数均通过本机复核。收取回执和冻结清单位于 `data/bnn/gh500/gh500_20261231_3e30a41_a/`。本机监控已正常结束。

按用户后续授权，发布[中文报告](../results/bnn/gh500/README.md)、19 张轻量表、统计摘要、[核验记录](../results/bnn/gh500/gh500_20261231_3e30a41_a/receipt.json)及研究记录。[源码与测试版本](https://github.com/Haoyu-Alan-Ji/NFlow/commit/bd9a038734593d61c71a8ee1c730439de858c86d) 的 126 份源文件摘要均与实际运行快照一致。原始回传报告、逐列 PIP 和完整轨迹只留在本地与 MSI。

### 2026-12-31　GH103 的实施与预检

[实现](../experiments/bnn/gh103/README.md) 基于本地与远端一致的 `b22576e1046f9bea88f3b0ec3a5261bfab7b16e7`。本地 24 项测试通过，9470、9480 短步预检使用原形状与抽数，逐次训练、分支重载、4 个预检选择、5 条重放和 18 个轻量输出重复生成一致。MSI 批次 `gh103_20261231_b22576e_a`，运行摘要 `78155284b559e450a9608d282e792b40a313d8b3c99f45cdb02d72685e805fcc`。预检 12123084，成功后接续 12123086。使用 msismall、PyTorch 2.2.2、float32、AVX2、每训练任务 6 线程和 16 GB。原始档案放在项目私有目录，批次 `data/`、`fits/`、`replay/` 指向该位置。MSI 执行 `~/NFlow/gh103-status --watch --report`，作业登记和运行环境见 `~/NFlow/msi_bnn/gh103_20261231_b22576e_a/{jobs,environment}.json`，原键恢复用 `~/NFlow/gh103-status --recover`，Windows 轻量回传用 `.\experiments\bnn\gh103\MSI-status.cmd`。

MSI 原 50 条归档与训练模板、10 个旧决定核对通过。CPU 预检 6/6 通过，预留项目空间 37 GB。已登记准备 12123873、共享前缀 12123875、核对 12123876、1/2A/2B/3A/3B 依次 12123878、12123880、12123881、12123883、12123887，拟合核对 12123889、锁定 12123891、重放 12123892、重放核对 12123894、复算和报告 12123897。Interactive GPU 仅查询资源与无提交排队估算，用户随后决定不用 A40。

2026-12-31 19:23:49 CST 完成独立复算，19:24 已回传。正式 103/103、共享前缀 25/25、95 个候选的 19 个新决定、103 个重放与 50 个历史参照全部核实。196,625 次更新，0 数值故障、0 不匹配前缀、0 补跑。18 个原始轻量文件通过摘要校验，本地另留[核对记录](../results/bnn/gh103/gh103_20261231_b22576e_a/receipt.json)。[报告与复算命令](../results/bnn/gh103/README.md)的原始版本保留在本地批次目录和 MSI 的 compact 目录，原始大档及完整断点留 MSI。逐列与动态表仅在本地结果目录及 MSI，Git 忽略。未修改论文。

用户随后授权同步。[运行源码](https://github.com/Haoyu-Alan-Ji/NFlow/tree/f3640411baed83503bbf191f291299179422fdec/experiments/bnn/gh103) 的 151 个文件与 MSI 冻结摘要一致。GitHub 版收录[中文报告](../results/bnn/gh103/README.md)、10 张轻量结果表、4 张图、统计摘要和核对记录。原报告和两份明细表保留在本地与 MSI。

### GH425 实现和 MSI 执行

2026-12-31 23:14 CST。基于 main `12a2d3dde8673bd98bb970482d716b01ed900283`，本地 [GH425 入口](../experiments/bnn/gh425/README.md) 已实现。实际部署的 171 个源码、测试和说明文件摘要为 `cbde9c8bf82d47d0c93c924c3722dda445c33a8208df5fa14ea028aaa1463f3d`。本地 24 项测试通过，9470 全形状压缩预检完成 17 个新设置及其重放，重复生成的表图一致。GH500 对应 `bd9a0387`，GH103 对应 `f3640411`，原始运行摘要和批次名见 [版本常量](../experiments/bnn/gh425/__init__.py)。旧档只读。

MSI 已部署 `~/NFlow/msi_bnn/gh425_20261231_12a2d3d_a`，CPU 预检 12156216，成功后交接 12156218。大档通过批次下的 data、fits、replay 指向项目空间。检查进度用 `~/NFlow/gh425-status --watch --report`，本地通过 `experiments\bnn\gh425\MSI-status.cmd` 取回轻量结果。正式作业以批次的 jobs.json 为准。

2026-12-31 23:26 CST。MSI 在读取本轮正式数据前已用两批历史档案复核 64 条不同轨迹、10 个旧锁、5 个重组池、25 个原始断点与三行参考数值。17/17 非正式设置通过，项目空间预留估计 64 GB，单任务 6 线程、16 GB。正式作业链已提交，准备 12157457，初始化 12157458，学习率 12157459，门槛 12157460，拟合核对 12157462，A 锁定 12157465，重放 12157467，重放核对 12157468，独立复算与报告 12157469。训练各数组并行排队。

2027-01-01 01:41 CST 最后一条训练完成，02:10:26 MSI 独立复算通过，02:12 本地核对回传。425/425 新终点与 425/425 重放，实际更新 793,750 次。100 个 A 决定全部已锁定且可评，未发生数值故障、调度重试或空池。两次独立生成的 17 个轻量文件一致，Windows 复核全部摘要及 500 个候选的身份、排序和 475 个同启动配对。源码与批次的 171 个文件摘要逐一相符。大档和原始断点留在 MSI，未改论文。

用户随后授权同步。[运行源码及测试](https://github.com/Haoyu-Alan-Ji/NFlow/tree/52ce5ed593ac35c00ec3dd525e57843c57838fc4/experiments/bnn/gh425)对应 `52ce5ed`。GitHub 版包含[中文研究报告](../results/bnn/gh425/README.md)、11 张轻量表、3 张图、统计摘要和[核对记录](../results/bnn/gh425/gh425_20261231_12a2d3d_a/receipt.json)。报告增补逐份贡献与结构解读，A、B 图调整标注。原始 `report.md`、调整前的 A、B 图与 `dynamics.csv.gz` 保存在本机和 MSI。原始 A 选择摘要 `0ebaa2c4f39860d2fcf9e2a00824b232edc1a22b550350e24ca5a9be94a72e1a`。从 MSI 已分配的 CPU 节点进入本批 src，载入 ../activate.sh 后按报告末尾命令复算。

### 2027-01-01 · GH175 实现与预检

本机和远端 main 为 `6f75b0e7615b8de1bc55165dc30871c2d0feda84`。新增 [gh175](../experiments/bnn/gh175/README.md) 与 25 项本地测试，全部通过。批次 `gh175_20270101_6f75b0e_a` 的冻结源码摘要为 `472342408ca1dd75775e32543f59b426a979545e55d4bfa71b1764528636abff`。GH500、GH103、GH425 的源码提交依次为 `bd9a038`、`f364041`、`52ce5ed`。MSI 盘点有 25、25、75 个匹配终点，后者没有可续训的对应状态。本机已核对 25 个历史胜者，9470 全形状压缩预检重放与两轮复算一致。另以旧版 9470 重核了 P3–P5 各 5 步，均不计正式更新。

MSI 目录 `~/NFlow/msi_bnn/gh175_20270101_6f75b0e_a/`。CPU 预检 12189083，自动接续 12189084。MSI 运行 `~/NFlow/gh175-status --watch --report` 查询；中断且无活动副本时用 `~/NFlow/gh175-status --recover`。Windows 仓库根目录运行 `.\experiments\bnn\gh175\MSI-status.cmd` 可查状态，并在独立复算后收回轻量结果。

### 2027-01-01 04:41 CST · GH175 正式提交

MSI 预检在 acn37 复核 125 个原始终点和 25 个历史决定，完成 5 个压缩前缀与 7 个分支、连续路径核对、锁定、重放及双次复算。按预检估计需 726 CPU 核时和 101 GB 项目盘预留。正式链已提交，数据准备 12190557、前缀和核对 12190558–59、续训和核对 12190560–61、A 锁定 12190562、重放和核对 12190563–64、独立复算及报告 12190565。每个训练任务 6 线程、16 GB，CPU float32、AVX2，PyTorch 2.2.2。大文件位于项目盘私有目录，由批次下的 fits、replay、data 链接定位。

### 2027-01-01 06:13 CST · GH175 训练、选择和重放完成

125 条共享前缀、175 条正式续训和 175 条锁定后重放均通过各自核对，三个阶段补跑均为 0。75 条历史配置重建至第 375 步，模型及 Adam 指纹、225/300/375 同抽、逐步梯度范数与诊断数组均匹配。60 池的 A 锁已写入，其中新决定 35、历史决定 25。正式训练无数值故障。选后结果以独立复算为准。

### 2027-01-01 06:19 CST · GH175 独立复算和本地回传完成

最终作业 12190565 在 06:17:54 CST 写入完成收据。两个进程从档案生成的 18 个文件摘要一致。实际更新 46,875 + 284,375 = 331,250 次，175 个新终点、125 个旧终点、60 池，无空池或重试。本机已收取全部轻量结果，逐文件核对，并复查 60 个决定、900 个自然门末步交互分、775 条逐启动和 155 条逐份比较。原收据在 `data/bnn/gh175/gh175_20270101_6f75b0e_a/received.json`，实验配置和冻结源码保存在同目录。断点和原始预测留 MSI，连接已关闭。

GH175 的[源码提交](https://github.com/Haoyu-Alan-Ji/NFlow/commit/151fe62fb6412cf29f4a58ade6b5956f52e4bdb1)与运行时的 190 个源码文件一致。仓库收录[中文总览](../results/bnn/gh175/README.md)、[详细报告与表图](../results/bnn/gh175/gh175_20270101_6f75b0e_a/details.md)和[复算收据](../results/bnn/gh175/gh175_20270101_6f75b0e_a/receipt.json)。MSI 原版 `report.md` 与训练轨迹 `dynamics.csv.gz` 保留在本地批次目录。

### 2027-01-01 23:39 CST · X6 四场景十启动已在 MSI 托管

批次 `x6ten_20270101_9919bc7_a` 基于 `9919bc71`，源码摘要 `a118ed25ab57c13007bc04cd713576ed1e2ac2826792fa988e04e710a2f1676b`。[执行说明](../experiments/bnn/x6ten/README.md)。本地 16 项测试通过。MSI CPU 预检 12312928 用 9470 走完四种维度与频率组合的短程训练、选模、重放与复算，并核对 GH175 的 25 条 X6 轨迹及五个原决定。预检不计入正式结果。

自动接续 12312929 已完成。数据准备 12313524，依次登记 W1、W2、W3、P1000 四个并行训练数组 12313525、12313526、12313527、12313529，分别为 25、50、50、50 个新拟合。拟合核对 12313530、锁定 A 选择 12313531、重放 12313532、重放核对 12313533、复算与报告 12313534。MSI 运行 `~/NFlow/x6ten-status --watch --report`，完成后的报告位于 `~/NFlow/msi_bnn/x6ten_20270101_9919bc7_a/compact/report.md`。当前只确认托管，未回传正式结果。

### 2027-01-02 03:11 CST · X6 四场景十启动完成并取回轻量结果

MSI 最终作业 12313534 于 03:06:52 CST 完成。175 个新拟合共 350,000 次更新，175 个锁定后重放，两阶段均未补跑。加上 25 个 GH175 旧终点共 200 个可评候选，无数值故障或空池。本地收取的 13 个文件与独立复算摘要一致，核对了 100 个选模决定、10,080 个子集决定和 1,725 个交互分数。16 项回归测试通过。[源码提交](https://github.com/Haoyu-Alan-Ji/NFlow/commit/04c520aadfd1361b82652aa58d7a4abf43f8c297)与运行时 208 个文件一致。

[中文总览](../results/bnn/x6ten/README.md) · [详细报告](../results/bnn/x6ten/x6ten_20270101_9919bc7_a/details.md) · [复算记录](../results/bnn/x6ten/x6ten_20270101_9919bc7_a/receipt.json)。原版报告保留在 `results/bnn/x6ten/x6ten_20270101_9919bc7_a/report.md`，下载收据在 `data/bnn/x6ten/x6ten_20270101_9919bc7_a/received.json`。原始预测、网络抽样及检查点留 MSI。
