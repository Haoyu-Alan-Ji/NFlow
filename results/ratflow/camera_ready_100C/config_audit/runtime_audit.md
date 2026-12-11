# Camera-ready 计时核对

## Baseline MH 的 127.4 秒

这是 MSI 的 Gaussian baseline、数据 seed 400、Slurm job 9245917。节点 acl02 的 CPU 为 AMD EPYC 7763 64-Core Processor，作业分配 8 个核。表 1 读取 HPC 上 `~/NFlow/camera_ready_100C/mh/baseline/seed_400/summary.json` 的 `serial_equivalent_wall_s = 127.37757032318041`。10 个区块，每块连续 5,000 sweeps。先累加每条链各块的 R 进程实测 wall time，再把 8 条链相加。该口径包含启动与退出 R 进程、读入状态、采样、轨迹和 RNG checkpoint 写出。8 条链同时执行，采样区块实际并行耗时之和为 18.177635 s，单链平均 15.922196 s。另计诊断 166.099069 s，完整 MH phase 实耗 202.696250 s。三个统计量的时钟边界不同。

实现为 Python `mh.py` 启动 8 个单线程 `Rscript mh_chain.R` 进程，各进程通过 R 的 `.Call` 运行 `mh_kernel.cpp`。硬门控 DSS 取独立标准正态的 $V_j,W_j,W_0$ 及 $\beta_j=V_j 1(W_j>W_0)$，似然只用训练行。坐标高斯随机游走以标准差 0.10 起步，在前 10,000 sweeps 中每 100 sweeps 向接受率 0.44 调整。初始链 seed 为 400+100,000×链号。每链先运行 50,000 sweeps，去除 10,000 warmup，thinning=1。每完成 50,000 sweeps 检查诊断。达到 R-hat ≤1.01 且 bulk/tail ESS ≥400 时停止，否则再追加 50,000。baseline 各链保留 40,000，无延长。正式任务指定并行八链的时间总和，可用 127.4 s 报告这一定义下的 MH 基准。后验恢复所用的 R ESS reference 单独生成。

## 与旧正文的 2326.1 秒有何不同

旧表的 2326.0975 s 是 100 个 baseline seed（400–499）的 `total_runtime_s` 中位数，历史区间为 [2250.553, 2351.332] s。对本地保存的 100 个旧 `mh_runtime_summary.csv` 重新求中位数可逐数重现。相同 seed 400 的旧值为 **2222.573 s**，其中八链采样累计 2222.543 s，其他开销 0.030 s。8 条链分别为 280.539, 273.313, 279.242, 278.505, 274.851, 277.283, 280.145, 278.665 s。

旧 benchmark 的 8 条链在 1 个核上顺序运行，历史 Slurm 脚本申请 24 GB。旧记录标为 `naive_componentwise_rwm`，每一坐标提议都重算完整 log posterior。每个 baseline seed 记录 80,400,008 次完整求值。正式新 benchmark 使用编译的 C++ 内核，在一个 sweep 内增量更新线性预测量并复用不变的似然，每个 sweep 开头重建预测量。两者均为硬 DSS 的逐坐标随机游走。新旧 100-seed 中位数/单 seed、运行内核、进程调度、计时范围都有差别。新值已把八条并行链的时间相加，不能把总差额解释为简单的八路并行加速。历史输出没有对应的 CPU 型号和负载，无法量化硬件贡献。

旧附录把八链计时描述为含收敛检查、可按诊断延长。生成 2326.1 s 的 100 个具体留存记录却全部写明 `stopping_rule=fixed_iterations`、每链 50,000。代码补充材料的 RUN_MULTICHAIN_MH 伪代码也写明 50,000 次。附录的文字不能用来证明这些旧时长包含所述诊断。当前仓库的历史 R 文件还包含带诊断的版本，无法据此认定它逐字等同于生成当年固定长度输出的文件。

旧数据见 `results/ratflow/runtime_summary.csv`、`results/ratflow/runtime_raw.csv`、`data/n160p100/n160p100_mh8_output/simple/seed_<seed>/mh_runtime_summary.csv`、同目录 `mh_chain_summary.csv`。历史单核提交脚本 `test/AAAI/mh_array.sh`。代码补充材料 `RAT_Flow_Code_and_Data_Supplement.qmd` 第 107–127 行。旧附录 `RAT_Flow_supplementary_appendix.tex` 第 334–351、389–415、499 行。

## 正式 MH 各设定

每项取数据 seed 400。末列为运行完整 MH 作业的 Slurm step MaxRSS 实测值（MiB），包含诊断阶段。“单链峰值”是整次运行中单个链进程 RSS 的最大记录。两项的对象与采样时点不同。

| Setting | Sweeps / 链 | 保留 / 链 | 单链平均 s | 八链并行 s | 八链累计 s | 单链峰值 MiB | 作业 MaxRSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 50000 | 40000 | 15.922 | 18.178 | 127.378 | 99.4 | 987.6 |
| rho025 | 50000 | 40000 | 13.540 | 15.051 | 108.319 | 99.4 | 1011.2 |
| rho050 | 50000 | 40000 | 12.415 | 13.863 | 99.320 | 99.4 | 1033.5 |
| rho075 | 50000 | 40000 | 15.091 | 16.307 | 120.725 | 99.6 | 1041.0 |
| weak_signal | 50000 | 40000 | 10.257 | 11.604 | 82.056 | 99.3 | 1022.7 |
| low_snr | 50000 | 40000 | 14.107 | 16.175 | 112.854 | 99.3 | 1121.7 |
| p_gt_n | 350000 | 340000 | 152.069 | 165.165 | 1216.552 | 19051.9 | 22876.0 |
| logistic_raw_scale | 150000 | 140000 | 72.555 | 82.022 | 580.440 | 1630.1 | 2628.1 |
| poisson | 50000 | 40000 | 12.488 | 13.700 | 99.906 | 99.3 | 1010.3 |
| boston | 50000 | 40000 | 9.923 | 11.191 | 79.386 | 99.4 | 544.5 |
| gse32448 | 50000 | 40000 | 16.781 | 18.860 | 134.250 | 99.0 | 818.5 |

最后一轮 `mh/<setting>/seed_400/rounds/<iterations>/chain_times.csv` 的 `wall_seconds` 包含此前各轮和 warmup。逐设定求和均与正式 summary 未舍入值一致。11 个逐设定 protocol 的内核与 R driver SHA-256 均与取回的 HPC snapshot 匹配，分别为 `936d12c1…ec3bbe63` 和 `9db4e596…58203186e`。下表仅为显示保留三位小数。

| Setting | 链 1（s） | 链 2（s） | 链 3（s） | 链 4（s） | 链 5（s） | 链 6（s） | 链 7（s） | 链 8（s） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 14.622 | 15.741 | 16.069 | 15.363 | 15.612 | 17.124 | 16.405 | 16.442 |
| rho025 | 13.726 | 13.162 | 13.601 | 13.556 | 13.280 | 13.978 | 13.500 | 13.514 |
| rho050 | 11.611 | 12.301 | 12.159 | 12.608 | 12.157 | 12.497 | 12.907 | 13.081 |
| rho075 | 15.196 | 15.105 | 15.077 | 15.303 | 15.048 | 15.051 | 15.068 | 14.877 |
| weak_signal | 9.911 | 9.577 | 10.523 | 10.254 | 11.019 | 10.484 | 10.306 | 9.982 |
| low_snr | 14.095 | 13.897 | 14.341 | 13.678 | 14.246 | 14.279 | 14.071 | 14.247 |
| p_gt_n | 151.158 | 148.642 | 152.087 | 155.379 | 149.348 | 151.942 | 154.088 | 153.909 |
| logistic_raw_scale | 70.789 | 72.147 | 71.380 | 73.965 | 73.332 | 73.240 | 71.912 | 73.675 |
| poisson | 12.622 | 12.775 | 12.348 | 12.405 | 12.452 | 12.942 | 12.195 | 12.167 |
| boston | 10.318 | 9.888 | 9.793 | 9.813 | 10.049 | 9.897 | 10.260 | 9.368 |
| gse32448 | 16.896 | 16.505 | 17.346 | 16.976 | 16.535 | 16.878 | 16.445 | 16.667 |

## VI 拟合、选点、抽样与内存

`fitting_including_checkpoint_s` 从进入方法拟合开始，包含初始化、优化、候选 checkpoint 评估、排名与选中权重恢复。`checkpoint_selection_s` 为评估及排名，`replay_s` 仅计所选权重的恢复，`training_excluding_checkpoint_s` 扣除这三段。独立计时的 `posterior_generation_5000_s` 为选中模型的 5,000 次后验抽样与解码（含构造 PIP）。正式表的 `total_s` 为各 seed 的拟合加后验生成。对于 $p>n$ 及 GSE 的 RAT，另将同 seed MFVB donor 的拟合时间计入一次。该总数不含独立 ESS reference、特征打分、磁盘序列化或排队。表的实际内存取独立 fit/draw 进程的 GNU time %M（KiB 转 MiB），不加上先前已结束的 donor 进程。simulation 的拟合、抽样、total 及峰值均先在各 seed 求值，再取 100-seed 中位数，四项均配 paired bootstrap CI。Boston/GSE 为单次实测。

以下是三项 seed 400 RAT 的秒数。baseline 一行是单 seed 核对值。表 1 的 VI 行采用 100-seed 中位数。

| Setting | 拟合扣除选点与恢复 | 选点评估+排名 | 恢复 | 拟合（含选点） | 抽样 5,000 | donor 拟合 | 总计 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 24.8874 | 0.4597 | 0.0025 | 25.3496 | 0.1900 | — | 25.5395 |
| p_gt_n | 2661.8872 | 35.3117 | 0.0534 | 2697.2524 | 1.6896 | 6.1508 | 2705.0929 |
| gse32448 | 25.4490 | 0.3541 | 0.0035 | 25.8066 | 5.0324 | 8.4687 | 39.3076 |

对 2,404 条正式拟合记录核对了计时分项，再对 28 个 setting × method 核对表 1–4 的拟合、抽样、total、RSS 四个显示指标。它们的未舍入点值均与实测记录的对应汇总一致。

正式 HPC 根目录为 `~/NFlow/camera_ready_100C/`。计时源为 `mh/<setting>/seed_400/summary.json`、对应的 `attempts/*/phases/mh.json`、`summaries/per_seed_timing.csv`、`summaries/per_phase_resources.csv`。本地保存于 `data/ratflow/camera_ready_hpc_tables/`。部署快照 `data/ratflow/camera_ready_hpc_deploy/20261209_seed400_frozen/snapshot/test/AAAI/camera_ready_hpc/` 的 `vi.py`、`summarize.py`、`worker.py`、`mh.py`、`mh_chain.R`、`mh_kernel.cpp`、`mh_diagnostics.py` 给出计时和收敛检查的边界。
