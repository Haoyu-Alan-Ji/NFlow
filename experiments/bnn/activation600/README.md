# DSS-LVR 预测激活比较

本批 `act600_20261230_6699aa7_a` 限于原 Smooth、200 列、ω = 1 的 CPU 配对实验。运行基线为 main 的 `6699aa7ae765f6fa42bea81b373ecf4f1bb3ec87`。具体执行版本用 `source.json` 的 revision 标识。

| 配置 | 隐层 | MADE 步长 | W1 shift 行与行偏置 | 每份数据 |
|---|---|---|---|---|
| A | 20 × 20 | 3e−4 | 完整 Adam 更新 | 10 G0 |
| B | 20 × 20 | 3e−4 | Adam 提议的一半 | 5 GX、5 GH |
| C | 20 × 40 | 2e−5 | Adam 提议的一半 | 5 GX、5 GH |

四种预测激活为 R ReLU、T tanh、S SiLU、G 精确 GELU。MADE 保持 ReLU。U0、jitter 0.05，基底步长 3e−4，阈值宽度 2.25。每步 4,000 行、256 抽、全局裁剪 40,000，每次 2,000 步。第 226 步 G0 恢复自然门，GX 只恢复输入，GH 只恢复隐藏。第 376 步起全部自然门。训练目标以外的诊断不改变训练流。

[设计](design.py)和[清单](protocol.py)固定正式种子 9300、9310、9320、9330、9340。第 d 份数据第 r 次启动用 seed + r，d、r 从零开始。B、C 在 r + d 为偶数时用 GX。同一启动跨激活共享随机流，GX、GH 的实际启动不同。预检仅使用 9450，20 种组合各 12 步，在第 4、6 步切换门，保留完整抽数与样本量。

## 提交与查看

Windows 在仓库根目录用 nf311 运行。部署依赖已核验的上一轮 RWF CPU 环境和本机校准记录。首次提交前运行本地回归并保留日志。已有提交时只查状态。密码与 Duo 由本人在 OpenSSH 窗口输入。

~~~powershell
$local = 'data/bnn/activation600/act600_20261230_6699aa7_a'
New-Item -ItemType Directory -Force -Path $local | Out-Null
python -B -X utf8 -m unittest discover -s test/bnn -p 'test_activation*.py' -v 2>&1 | Tee-Object -FilePath "$local/local-tests.log"
.\experiments\bnn\activation600\MSI-start.cmd
~~~

登录后检查存量作业、种子和个人与组配额。源码、测试、校准与清单封包后先在独立目录验证。仅向新批次目录传送代码和运行配置。MSI 的 msismall 预检使用 6 核、16 GiB、AVX2，预检通过才自动按时间与空间测算提交 3 × 200 个正式分片。监测程序核实本批异常尾部，并在原分片终止后按相同键至多重投两次。数值失败保留，模型表现差不补跑。

确认预检和接续作业已登记后，关闭 Windows 窗口不影响 Slurm。保持连接则每两分钟检查并在完成后收取轻量结果。MSI 登录后可直接运行

~~~bash
~/NFlow/activation-status --watch --report
~~~

同一批次的登记、作业日志及完成回执在 `~/NFlow/msi_bnn/act600_20261230_6699aa7_a/` 下的 `jobs.json`、`logs/` 和 `complete.json`。也可直接运行该目录的 `./monitor`。确认无活动副本且有基础设施缺口时使用 `~/NFlow/activation-status --recover`。Windows 的查询及回传入口是 `experiments\bnn\activation600\MSI-status.cmd`，恢复入口是 `MSI-recover.cmd`。不要用恢复命令重复启动在途批次。

## 选择、诊断与独立复算

[选模](selection.py)只用第 2,000 步 500 抽自然门的 A 逐行均值预测、带噪 A 响应和无真值的结构摘要。固定前五、普通十选一和配对一标准误内优先稀疏的十选一共 180 条，另有 GX、GH 各 40 条。缺失或回退也占一条。普通最优按 float64 MSE 和启动号排序。稀疏优先在逐行损失差的配对标准误内，要求同抽有路率大于零且 PIP 严格大于 0.5 的节点未整网全选，按同抽隐藏路径平均密度、MSE 和启动号排序。空集回退到普通胜者。锁定后不根据 B 递补。

[诊断](diagnostics.py)固定取训练集第 floor(i × 4000 / 128) 行，i 从 0 至 127，仅用于隐藏表示。分位数为 5%、50%、95%。全开、训练门与自然门复用同抽，保留自然事件，干预改变门幅度。20 个时点各 64 抽，末轮另有 500 抽。锁定后重放第 225、375、2,000 步四角，评估三对后六交互。[阶贡献](projection.py)只在 B 上估计三次与五次真实方向内的净恢复。五份数据等权，成败与可评数量分列。

MSI 端 `environment.json` 记录受限项目目录，`data/`、`fits/`、`replay/` 保留原始预测、同抽事件、三时点变换后样本与差分预测。汇总作业在新进程内从原始存档重建全部表，逐文件比较摘要。完成后可在已分配的 CPU 计算节点独立复核

~~~bash
cd ~/NFlow/msi_bnn/act600_20261230_6699aa7_a/src
source ../activate.sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m experiments.bnn.activation600.pipeline recompute
~~~

核验回传后，中文报告和表格在 `results/bnn/activation600/act600_20261230_6699aa7_a/`。先看 `report.md`、`overview.csv` 和 `paired_by_data.csv`。本地 `data/bnn/activation600/act600_20261230_6699aa7_a/` 保存运行清单、登录连接产生的非凭据回执、最近状态和校验记录。代码不自动提交 Git 或推送 GitHub。
