# GH103 共享阈值与 9320 恢复高度

本轮基于 `b22576e1`，只读 GH500 的 S-L1、S-H2 各 25 次以及 10 个原始决定。部署时的对应代码版本为 `bd9a0387`，源文件摘要见 `__init__.py`。本轮的实际源码及环境以新批次下的 `source.json`、`manifest.json`、`environment.json` 为准。

- 主模型 S-L1 的 25 条初始阈值取反从第 0 步开始。另重建 25 条未干预前缀，核对 225、300、375 步的指纹与已有同抽读出。2A 从原状态开始固定平移最终潜变量，2B 从同一原状态开始把输入门逐抽判定及幅度平移 0.05。两者各续训 1,625 步。已存的联合抽样可以直接解码。
- S-H2 只用于高分案例。20 条迁入 9320，8 条把 9325 或 9329 的整套训练流迁出。训练流按来源，数据、切分和交互替代列按目标。五组共 103 条新终点，196,625 次计划更新，25 条共享前缀不另计终点。
- 19 个五选一池按末评 500 抽的验证 A 均值预测、未舍入 MSE 和原编号锁定。3B 无池。所有新终点在锁定后才读取测试标签和结构真值。低分、数值失败和前缀不匹配均保留，只有确已终止的基础设施缺口可原键恢复。

本机可用 `python -B -m unittest discover -s test/bnn -p "test_gh103*.py" -v` 验证。正式批次只部署一次。先使用独立的 9470、9480 两份数据在 MSI 作完整形状预检，通过后自动接续。批次目录为 `~/NFlow/msi_bnn/gh103_20261231_b22576e_a`，作业见 `jobs.json`。在 MSI 终端运行以下命令监控，按 Ctrl+C 只退出显示。

~~~bash
~/NFlow/gh103-status --watch --report
~~~

出现基础设施中断且所有相关作业退出后，可运行 `~/NFlow/gh103-status --recover`。Windows 端运行 ` .\experiments\bnn\gh103\MSI-status.cmd` 可检查本批，在独立复算通过后收回轻量结果。完整断点与联合抽样保留在 MSI。已有独立复算回执时，可在分配的 MSI CPU 节点复核表格和图。

~~~bash
cd ~/NFlow/msi_bnn/gh103_20261231_b22576e_a/src
source ../activate.sh
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m experiments.bnn.gh103.pipeline recompute
~~~
