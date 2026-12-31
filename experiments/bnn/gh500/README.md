# GH 训练、网络容量与交互恢复

批次 `gh500_20261231_3e30a41_a`，基线 main 的 `3e30a419`。实际运行内容由 `source.json` 的 revision 和各文件摘要确定。只在原 Smooth 独立 200 列、ω = 1 的五份开发数据上比较。上一批 `act600_20261230_6699aa7_a` 须保留完整原始资料以供复算。

| 行 | 隐层 | MADE 步长 | 仅隐藏门自然的步数 |
|---|---|---|---|
| 旧 B-GH、C-GH | 20×20、20×40 | 3e-4、2e-5 | 150 |
| L1 | 20×20 | 2e-5 | 150 |
| L2、L3、L4 | 20×40 | 3e-4、1e-5、5e-5 | 150 |
| W1、W2 | 40×20、40×40 | 2e-5 | 150 |
| D1、D2 | 20×20×20、40×40×40 | 2e-5 | 150 |
| H1、H2 | 20×40 | 2e-5 | 75、300 |

两种激活为 SiLU 和精确 GELU。五份数据 9300 至 9340，间隔 10，交替取原编号 1、3、5、7、9 或 0、2、4、6、8。每行每种激活各 25 个启动。每次 2,000 步，前 225 步全开，随后按表先释放全部隐藏门，再释放输入门。包含偏置，基底步长 3e-4，首层预测权重对应的六层 shift 行及行偏置只走半步。每步 4,000 行、MC 256 抽、裁剪 40,000。独立验证 A 用 500 抽自然门后验均值，先按 float64 未舍入 MSE，再按 r 决定胜者。所有 100 个新决定落锁后才评价测试 B、结构与交互。历史 20 个决定逐一与原锁核对。

[设计](design.py) · [训练](engine.py) · [原始数据与复算](pipeline.py) · [历史复用](history.py) · [选模](selection.py) · [汇总](analysis.py) · [同数据配对](contrasts.py) · [中文报告](report.py)

## 在 MSI 查询

已提交过的批次只需要监控。退出监控不影响 Slurm 作业。

~~~bash
~/NFlow/gh-status --watch --report
~~~

确认存在基础设施缺口且无活动副本时用 `~/NFlow/gh-status --recover`。常规尾部监测由批次自带作业处理。数值失败和低分均保留。Windows 仓库根目录运行 `.\experiments\bnn\gh500\MSI-status.cmd` 查询，完成后自动校验并收取轻量结果。若手动恢复则使用同目录的 `MSI-recover.cmd`。

在 MSI 获得 CPU 分配后可以从档案独立复算，核对全部输出文件的摘要。原始预测、门、联合抽样和四角读出留在对应批次的 data、fits、replay 目录。

~~~bash
cd ~/NFlow/msi_bnn/gh500_20261231_3e30a41_a/src
source ../activate.sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m experiments.bnn.gh500.pipeline recompute
~~~

## 首次部署

使用 nf311 在 Windows 仓库根目录运行。需要本地旧表、原批校准和原回执。部署入口会先检查重复任务、旧锁、账户与配额，再把源码和最小配置送到 MSI。预检用 9460，20 个组合各 12 步，保留完整形状和抽数，执行三种读出、选模、四角重放及复算。正式链按实测预算接续。

~~~powershell
$local = 'data/bnn/gh500/gh500_20261231_3e30a41_a'
New-Item -ItemType Directory -Force -Path $local | Out-Null
python -B -X utf8 -m unittest discover -s test/bnn -p 'test_gh500*.py' -v 2>&1 | Tee-Object -FilePath "$local/local-tests.log"
python -B -X utf8 -m experiments.bnn.gh500.launch --login --watch
~~~
