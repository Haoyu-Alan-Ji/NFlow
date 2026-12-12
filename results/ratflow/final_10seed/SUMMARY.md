# 八组实验的十 seed 正式重跑

**建议论文统一采用 HPC 结果。** 八个设置分别采用一套冻结配置，在本地和 HPC 上均为 10/10 个 seed 的 RAT Pairwise SKL 低于同 seed 的 Traditional MFVB-DSS。HPC 重新生成了每个 seed 的数据、MFVB 拟合和 R ReLU ESS 参考链。论文应说明选参和报告用的是同一组 400–409，因此此次重跑验证的是跨计算环境的复现性。

## Pairwise SKL

每个 seed 先取十个预定活跃变量对的 SKL 中位数，再对十个 seed 求算术平均。Δ 是同一 seed 的 RAT 减 MFVB。每个拟合和参考链均有 5,000 个保留样本，两个环境中所有预定变量对的分数均有效。

| 设置 | 本地 RAT | HPC RAT | 本地 MFVB | HPC MFVB | HPC 平均 Δ | HPC 中位 Δ | HPC 最大 Δ | 胜场（本地／HPC） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian baseline | 0.03705 | 0.03710 | 0.16067 | 0.16070 | −0.12361 | −0.11296 | −0.08959 | 10／10 |
| ρ = 0.25 | 0.04591 | 0.04588 | 0.19876 | 0.19852 | −0.15264 | −0.14023 | −0.08381 | 10／10 |
| ρ = 0.50 | 0.11106 | 0.11107 | 0.36756 | 0.36741 | −0.25634 | −0.18961 | −0.13508 | 10／10 |
| ρ = 0.75 | 0.47266 | 0.47252 | 1.75447 | 1.75396 | −1.28144 | −0.66877 | −0.23686 | 10／10 |
| Poisson | 0.14729 | 0.14729 | 0.63513 | 0.63513 | −0.48783 | −0.37717 | −0.22271 | 10／10 |
| Synthetic logistic | 1.33428 | 1.33428 | 9.91201 | 9.91201 | −8.57774 | −9.15677 | −4.60195 | 10／10 |
| Weak signal | 0.12942 | 0.12942 | 0.31544 | 0.31544 | −0.18602 | −0.11894 | −0.01916 | 10／10 |
| Low SNR | 0.12462 | 0.12462 | 0.31872 | 0.31872 | −0.19410 | −0.19895 | −0.05080 | 10／10 |

没有一个设置出现足以改变比较结论的环境差异。RAT 组均值差异最大的是 ρ=0.75（0.000139），单个 seed 的最大绝对差也出现在该组（seed 402，0.001049）。80 个 RAT 拟合选中的 checkpoint epoch 全部相同。两种方法最接近平局的是 Weak signal 的 seed 409，HPC 上 RAT 仍低 0.01916。

两个环境的 X、真系数和 train/validation/test 样本及顺序在 80 组中全部一致。59 组的 y 逐字节一致。其余 21 组（baseline 的 seed 400、全部 Weak signal 和 Low SNR）用相同随机噪声和单精度矩阵乘法的不同求和顺序可以逐字节重建 HPC 的 y，最大响应差为 1.91×10⁻⁶。

## 冻结的 RAT 配置

令同 seed 的 MFVB 提供初始 PIP $q$、条件 slab 均值 $m$ 和标准差 $s$。下表的 $(a,b,c,d)$ 表示 gate 初始概率为 $\operatorname{logit}^{-1}(a\operatorname{logit}(q)+b)$，slab 初始均值和标准差为 $cm,ds$。此后训练完整 RAT flow。所有设置均为固定训练温度、每步 64 个 ELBO 样本，最后从所选 checkpoint 硬解码。

| 设置 | $(a,b,c,d)$ | K | T | 初始 LR | Epochs | Checkpoint 选择 |
|---|---|---:|---:|---:|---:|---|
| Gaussian baseline | (1.25, 1.8, 0.995, 1.18) | 4 | 0.075 | 5×10⁻⁶ | 160 | LASSO score，epoch ≥25 |
| ρ = 0.25 | (1.15, 2.1, 0.995, 1.22) | 4 | 0.075 | 5×10⁻⁶ | 160 | LASSO score，epoch ≥25 |
| ρ = 0.50 | (1.02, 2.15, 0.995, 1.31) | 4 | 0.075 | 5×10⁻⁶ | 160 | LASSO score，epoch ≥25 |
| ρ = 0.75 | (0.9, 2.3, 1.02, 1.70) | 4 | 0.075 | 5×10⁻⁶ | 160 | LASSO score，epoch ≥25 |
| Poisson | (0.70, 0.30, 0.86, 1.10) | 4 | 0.075 | 5×10⁻⁶ | 160 | LASSO score，epoch ≥25 |
| Synthetic logistic | (0.65, 2, 2.5, 5) | 4 | 0.1 | 7.5×10⁻⁶ | 150 | 验证集预测 NLL，epoch ≥50 |
| Weak signal | (1, −0.45, 1.08, 1.15) | 8 | 0.05 | 2.5×10⁻⁶ | 150 | 平滑负 ELBO，epoch ≥100 |
| Low SNR | (1, 0, 1, 1.25) | 4 | 0.1 | 1.25×10⁻⁵ | 180 | LASSO score，epoch ≥25 |

MSI 作业数组 `9690447` 的完整后验、训练轨迹和所选 checkpoint 保存在 `~/NFlow/final_10seed_c4c23d16bf01c3fb/runs/`。[完整冻结配置](configs/final_config_10seed.csv) · [本地结果及原始路径](local/RESULTS.md) · [HPC 逐 seed、逐方法结果和计时](hpc/per_seed_scores.csv) · [本地与 HPC 的配对比较](summaries/paired_environments.csv) · [分组统计](summaries/local_vs_hpc.csv)

重写实验报告时，后验距离、变量选择、预测和运行时间可从同一份 [HPC 逐次得分表](hpc/per_seed_scores.csv) 按 setting 和 method 读取。要核对某个设置如何初始化、训练及评分，可查阅本次 MSI 作业使用的[配置入口](../../../test/AAAI/final_10seed/settings.json)和[计算脚本](../../../test/AAAI/final_10seed/compute.py)。
