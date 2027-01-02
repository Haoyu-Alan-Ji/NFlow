# DSS-LVR BNN 实验代码与研究记录

[研究总览](../../codex/PROJECT.md) · [当前状态](../../codex/STATE.md) · [理论与符号](../../codex/THEORY.md) · [决策依据](../../codex/DECISIONS.md) · [待讨论问题](../../codex/ONGOING.md) · [历史结果](../../codex/REPORT.md)

[同数据五启动](../../results/bnn/multistart550/README.md)在 11 种场景与方法组合上完成 550 次拟合。每份数据训练五次，按末轮含噪验证集 MSE 选择一次。此前的 [Smooth 四行消融](../../results/bnn/ablation4/README.md)在 100 份独立数据上每种方法各训练一次，跨五份数据择优。两轮的五选一回答不同问题。

| 实验 | 代码与读出 | 已发布结果 |
|---|---|---|
| X6 四场景十启动 | [执行说明](x6ten/README.md) · [配对设计](x6ten/design.py) · [选模](x6ten/selection.py) · [重放与复算](x6ten/pipeline.py) | [五次与十次比较](../../results/bnn/x6ten/README.md) · [完整报告](../../results/bnn/x6ten/x6ten_20270101_9919bc7_a/details.md) |
| 高维与高频的深度对照 | [实验矩阵](depth_tuning/design.py) · [训练](depth_tuning/engine.py) · [分支选型](depth_tuning/selection.py) · [诊断](depth_tuning/diagnostics.py) · [评分](depth_tuning/analysis.py) · [配对统计](depth_tuning/stats.py) | [独立确认与迁移](../../results/bnn/depth_tuning/README.md) · [完整报告](../../results/bnn/depth_tuning/depth_20261227_dd50bfa_a/report.md) |
| 同数据五启动 | [场景与种子](multistart550/protocol.py) · [生成与校准](multistart550/datasets.py) · [训练](multistart550/engine.py) · [诊断](multistart550/diagnostics.py) · [选择](multistart550/analysis.py) · [配对与汇总](multistart550/stats.py) | [11 组对照](../../results/bnn/multistart550/README.md) · [完整报告](../../results/bnn/multistart550/ms550_20261226_e3f2501_a/report.md) |
| Smooth 四行消融 | [四种模型](ablation4/models.py) · [训练](ablation4/engine.py) · [选择和统计](ablation4/analysis.py) · [托管与复算](ablation4/pipeline.py) | [报告](../../results/bnn/ablation4/ab4_20261226_5e9b8c6_a/report.md) · [摘要](../../results/bnn/ablation4/ab4_20261226_5e9b8c6_a/memory.md) |
| 联合 IAF 方案 A | [结构变换](iaf_group_a/flow.py) · [本机实验](iaf_group_a/control.py) | [11 组及失败分析](../../results/bnn/iaf_group_a/README.md) |
| 正弦交互精调 | [训练](finetune/engine.py) · [择优规则](finetune/selection.py) | [104 种配置](../../results/bnn/finetune/README.md) |
| MSI 多阶段对照 | [条件网络](msi_bnn/conditioners.py) · [阶段调度](msi_bnn/slurm.py) | [独立确认与迁移](../../results/bnn/msi_bnn/README.md) |
| 原门复现及宽度比较 | [原协议](gate_reproduction/protocol.py) · [宽度趋势](gate_reproduction/trend.py) | [复现与比较](../../results/bnn/gate_reproduction/README.md) |
| 固定输入与条件输出变换 | [训练](persistent_cp/training.py) · [方差分解](persistent_cp/decompose.py) | [研究说明](../../results/bnn/persistent_cp/研究说明.md) |

## 本地检查

通用模型位于 [Python/bnn](../../Python/bnn/)，模拟数据生成器见 [design.py](design.py)。从仓库根目录运行以下命令可以检查实现，不会提交 MSI 作业。

```shell
python -m pip install -r requirements.txt
python -m unittest discover -s test/bnn -t . -p "test_*.py"
```

部分回归测试会从 Git 历史读取固定版本，浅克隆可能缺失相应提交。硬件测试需要 CUDA 版 PyTorch 和可用显卡。未满足条件时，测试框架会列出跳过的检查。

## MSI 与历史批次

深度实验已完成并独立复算。用 `python -m unittest discover -s test/bnn -t . -p "test_depth*.py"` 运行这批测试。登录已部署的 MSI 环境后，`~/NFlow/depth-status --report` 显示完整报告。已配置批次的本机可用 [MSI-status.cmd](depth_tuning/MSI-status.cmd) 核验回传。详细的[阶段调度](depth_tuning/schedule.py)和[复算入口](depth_tuning/pipeline.py)使用同一份冻结名单。

同数据五启动批次已完成。可在仓库根目录用 `python -m unittest discover -s test/bnn -t . -p "test_multistart550*.py"` 运行本轮测试。已配置该批次的机器可用 [MSI-status.cmd](multistart550/MSI-status.cmd) 查询与核验回传。[MSI-recover.cmd](multistart550/MSI-recover.cmd) 只用于补缺，已完成的批次无需再次提交。

Windows 登录名从环境变量 `NFLOW_MSI_USER` 或本机的 `data/bnn/msi-user.txt` 读取，前者优先。文件只写一行用户名。密码和 Duo 确认通过 OpenSSH 输入。已有四行消融批次可用 [MSI-status.cmd](ablation4/MSI-status.cmd) 查询并收回核验过的轻量结果。[MSI-recover.cmd](ablation4/MSI-recover.cmd) 只用于作业终止后补缺，会提交作业。

调度入口绑定相应批次的运行号和配置。GitHub 提供实现、测试、报告和轻量表格。原始数据、联合抽样、检查点、站点配置和作业回执保留在运行环境内。完整复算或恢复已有作业须能访问该批次的原始档案。研究记录中的源码摘要对应运行时冻结的版本，登录配置和测试环境隔离在发布时做了调整。
