# 当前工作树

2026-12-15 · AAAI-27 定稿整理。历史迁移见[核验报告](../RECONCILIATION_REPORT.md)，逐表来源见[结果索引](REPORT.md)。

## RAT-Flow

- [正文](../papers/aaai/main.pdf)、[独立补充材料](../papers/aaai/appendix.pdf)、[评审记录](../papers/aaai/aaai27_reviews.html)与原始 LaTeX 文件同放在 `papers/aaai/`。正文 PDF 是作者的第 11 版，嵌图仍写 row-aware。[编译用图](../papers/aaai/Figures/intro_joint.pdf)已更正为 role-based。第 10 版补充材料保留 A.1、A.2 和 C.4 的原结构。
- 模拟只读[正式协议](../test/AAAI/unified_formal/protocol.json)。从根目录用 `python -m test.AAAI.unified_formal.freeze --check` 检查。输入、拟合、评分与汇总依次为同目录的 `cases.py`、`vi.py`、`score.py`、`summarize.py`。拟合及评分实现为 `flow_fit.py` 与 `posterior_metrics.py`。历史配置已合并，勿以 seed 400 预实验覆盖正式设置。
- 九个设置各用 400–409。RAT 固定读出轮次，两种对照用训练诊断；三种 flow 都从同一数据的 MFVB-DSS 初始化。训练固定温度，后验用严格的 V > τ。逐例数据、初始化和配对评分参考来自原 HPC archive。原始部署哈希见 [frozen.zip](../data/ratflow/unified_formal/frozen.zip)。本机有评分明细及部分输入，不含整批链和权重。`local_inputs/p_gt_n` 保留本地数据核对依据，响应与正式归档有舍入差，不能直接替换。
- [MH 计时](../results/ratflow/unified_formal/mh_a2_per_seed.csv)、[收敛诊断](../data/ratflow/camera_ready_hpc_tables/summaries/mcmc.csv)和 posterior scoring 的配对参考分开。内部参考实现不进入公开仓库。Boston 和 GSE 只评价注入负对照。
- seed 400 的选定历史配置和计时输入保存在 `data/ratflow/camera_ready_preflight_seed400/selected/` 与 `data/ratflow/seed400_sampling_times/`。真实数据初始化及预实验辅助脚本并入 [camera_ready_hpc](../test/AAAI/camera_ready_hpc/)。原始 100C 快照保留当时路径和校验值。

## DSS-LVR BNN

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
