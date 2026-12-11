# Boston Housing 与 GSE32448 · seed 400

| 数据集 | 方法 | Marginal SKL ↓ | Pairwise SKL ↓ | SW2 ↓ | 负对照误选数 / 总数 | 测试集预测 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Boston Housing | RAT-Flow | 0.356745 | 0.857126 | 0.023247 | 0/12 | MSE 0.308155 |
| Boston Housing | Traditional MFVB-DSS | 0.398869 | 0.918678 | 0.026157 | 0/12 | MSE 0.316370 |
| GSE32448 | RAT-Flow | 0.749127 | 1.551229 | 0.752093 | 0/30 | NLL 0.489270 |
| GSE32448 | Traditional MFVB-DSS | 5.061125 | 7.331328 | 1.221629 | 0/30 | NLL 0.613388 |

误选按人工负对照的 PIP 严格大于 0.5 计数。RAT 使用 5,000 次硬门控抽样的入选频率，MFVB 使用拟合的 Bernoulli 概率。[逐个负对照的 PIP 与计数](negative_control_pips.csv) · [完整精度结果](scores.csv)

四个拟合均沿用冻结配置、原拆分和原 R ESS 参考。Boston 的 RAT 使用第 125 步的权重，GSE 使用第 400 步的权重；GSE 仅用同一 seed 的 MFVB PIP 初始化门控，slab 沿用原初始化。两项 SKL、SW2 和预测指标均从原后验重新计算，与冻结表一致。

本地 `data/ratflow/camera_ready_realworld/sources.csv` 记录每行对应的完整拟合配置、数据与拆分、5,000 次后验抽样文件、参考链、运行时间及已测峰值内存。GSE 的 RAT 拟合没有留存峰值内存读数。
