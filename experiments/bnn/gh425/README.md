# GH425 单因素实验

基于 main 的 `12a2d3dd`。只读 GH500 的原始 S-L1（源码对应 `bd9a0387`）和 GH103 的翻转、未干预前缀与 2B（`f3640411`）。实际运行以各批次下的 `source.json` 与 `manifest.json` 为准。GH425 数据、模型和预算的入口是 `design.py`、`protocol.py` 与 `schedule.py`。

| 方向 | 历史位置 | 新训练 | 改变量 |
|---|---:|---:|---|
| 共用 L1 | 25 | 0 | SiLU 20–20，225 步全开，150 步强制输入开，2,000 步终点 |
| A | 25 | 100 | 只改变输入共享阈值在基底分布中的初始均值 |
| B | 0 | 175 | 两组固定 Adam 学习率，W1 的 shift 行与行偏置保留半步 |
| C | 25 | 150 | 逐抽输入事件和连续幅度使用同一平移，每条从原始 375 步后独立更新 1,625 步 |

`history.py` 核对两个历史锁文件、25 份原始模型和 Adam 状态。A1 在读取损失前按原符号指定物理轨迹，重新选模。与 L1 重叠 11 条，所以 500 个候选位置只对应 489 条不同轨迹。新增更新计划 793,750 次。正式五份数据及替代流均与旧版一致。非正式预检只用 9470，走完 17 个新配置的压缩训练、续训、锁定和重放。

`selection.py` 从各自的 500 抽自然门均值预测与验证 A 重算未舍入 MSE。同一配置同一数据按误差和原 r 选五次启动中的一条。锁定 100 个决定后才计算测试 B 的信号恢复和交互。每份数据等权，空池不补人，负分照计。只有调度确认中断且无活动副本的缺口才可恢复。主成功与分数只用于分析。

本地测试与单次部署使用项目的 Python 3.11 环境。已有批次直接查看进度，避免重复提交。

~~~powershell
python -B -m unittest discover -s test/bnn -p "test_gh425*.py" -v
.\experiments\bnn\gh425\MSI-status.cmd
~~~

在 MSI 登录终端可持续查看，Ctrl+C 只退出显示。独立复算完成后，Windows 的状态命令会取回经核验的报告、表格和图。大档案仍在 MSI。若调度中断且相关作业都已退出，用 `~/NFlow/gh425-status --recover` 核对并续接缺口。

~~~bash
~/NFlow/gh425-status --watch --report
~~~

在已分配的 MSI CPU 节点上，可从三批原始档案重算全部 A 决定、核对读出与结构、重建报告并逐文件比对。

~~~bash
cd ~/NFlow/msi_bnn/gh425_20261231_12a2d3d_a/src
source ../activate.sh
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m experiments.bnn.gh425.pipeline recompute
~~~
