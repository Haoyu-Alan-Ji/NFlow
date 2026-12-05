# NFlow 项目迁移核验报告

2026-12-03 · 本地 Git `main` · 基线 commit `31fb5f3056c439b3b3e1e2246636fb0bb4fa69d0`

本次完成历史记忆、Git、代码、实验配置与已保存产物的对照。AAAI rebuttal 的多组草稿数值可追溯至同一 seed 的实际结果。BNN 的 20-replicate 主表、失败场景及浅层选图已有仓库证据，最终运行包和部分原始产物仍待确认。核验以本地可读资料为限，模型一致性结论来自静态阅读，结果来自落盘证据。

**2026-12-05 补记。** 以下六节记录 12 月 3 日的迁移现场及当时路径。五份更新包已补到。240-fit 包确认六个 n=5000 的 BNN 场景、561–580 seeds 和两种 DGP；浅层 v2 包确认 matched ESS 入口和选图规则。包内未附 HPC 核心模型文件与逐链输出。当前资料位置、保留结果和运行入口见[当前状态](codex/STATE.md)与[结果索引](codex/REPORT.md)。

## 1. 仓库与最新进度

- 根目录 `E:\positron\NFlow`，配置的 `origin` 是 `https://github.com/Haoyu-Alan-Ji/NFlow.git`。HEAD 与本地远端跟踪引用 `origin/main` 一致，无初始 staged 或 unstaged tracked diff。初始未跟踪项只有 `codex/PROJECT_MEMORY.md`，本地 ignored 实验位于 `data/`、`data2/`。本次使用本地 Git 元数据，远端实时状态和账号归属迁移不在核验结论内。
- 最新 commit 增补 rebuttal 比较表、R ESS reference、Boston/GSE 本地数据以及 runner/MFVB/Poisson 修改。12 个受保护源文件通过 SHA-256 核对，14 组现存 ESS gzip draws 均能读到 5,000 行，列数与对应的模型维度一致。根目录 grouped BNN 的核心代码最后变更为 `0810c56`，已保存的 20 次汇总最后触及于 `a723471`。判断依据为 path-level Git 历史、表格、配置和 notebook 的保存输出。
- 仓库现有代码分为根 `Python/`、`test/AAAI/` HPC/后处理、`test/` BNN notebook/tuning 和自含的 `AAAI27_rebuttal_verified/`。结果和图集中于包内 `results/`、根 `results/`、`figures/` 与本地 ignored 档案。已有 supplement、评审汇编、早期 BNN TeX 和各类历史说明，入口与日志位置见 [STATE](codex/STATE.md)。

## 2. 历史研究与仓库对照

| 历史项目 | 核验结论 |
| --- | --- |
| §1–3 / NF24 · DSS 连续潜表示与 RAT | 已对应标准正态潜变量、slab/activation/threshold、sigmoid 训练与 hard reporting、三角 coupling 及 PIP。有限温度优化目标、ReLU ESS 与 hard-DSS MH 各自有不同定义。旧 double-flow 确有运行记录，当前单 flow 仍保留 stagewise learned checkpoint。 |
| §5.5 / NF24 · Gaussian 原稿、controls 与恢复图 | 五环境、补充表及历史 per-seed/postprocess config 已确认。baseline RAT active SKL 0.3706、PIP RMSE 0.1100。generic affine 的 inactive JS 更低，thinner partition 的 PIP RMSE 略低。查看了 seed 429 RAT joint 图和对应的候选记录。 |
| §4.1、§5.5 / NF32 · AAAI rebuttal | Gaussian baseline、AR(1)、困难设置、depth、Poisson baseline、Boston 与 GSE32448 有实际 CSV；保存 notebook 有运行输出。草稿 0.0678/0.0793、0.1183/0.1405 与相关、低 SNR/高维的新 SKL 均可对应 seed 400 行。额外 Poisson 场景只有 ESS reference 的证据。比较的 posterior target 与 PIP event 有差异。 |
| §5.1 / NF28 · BNN shallow | 核对 seed 569 的 $x_1,x_4$ 联合密度 PDF，SKL 数值吻合。历史 gate、attention、spline、feature/unit 与 induced/independent edge ablations 有归档。历史论文报告的 20 次浅层 recovery 聚合及八链 MH 原始文件未找到。 |
| §5.2 / NF29 · 深 BNN 与 collapse | `final_mlp_summary.csv` 核验 baseline、paired product、low SNR、$p=4000$ 的各 20 次成功汇总和 baseline 六个 comparator。低 SNR/高维 signal $R^2$ 约 0.006/−0.001，paired product $R^2$ 约 0.895 而 TPR 0.400。Fan-in q0 初始化已实现，历史 pilot 的诊断与改善数值缺原始 provenance。 |
| §3.3–3.6、§5.4 / NF31 · 11 月数学修订 | HEAD 具备 role-aware affine IAF、exact-zero 两种 gate、feature/unit 双阈值特例、activation gating 与标准正态 prior。Forward 函数可解释为 outgoing，unit membership/strength 仍包括 incoming 与 bias。任意阈值 assignment、通用 overlap decoder、joint slab 与按层校准尚无完整实现。推导和假设保留于 [THEORY](codex/THEORY.md) 和 [ONGOING](codex/ONGOING.md)。 |
| §4、§5.3、§5.6 / NF30、NF33 · 投稿和交付 | 历史记忆确认 AAAI 已接收、ICLR 已投稿并收评审。本地有 AAAI 评审汇编与一份更早的 BNN TeX 草案，未找到最终决定或稿件原件来补齐 camera-ready、最终 author responses、ICLR 决定及参会状态。 |

## 3. 已过时或需要改用实际产物的描述

| 历史说法或易混记录 | 迁移后的读法 |
| --- | --- |
| AAAI low SNR $\sigma^2=4$、weak signal 0.1–0.8 | 当前原稿补充 manifest、生成脚本与 rebuttal 配置给 $\sigma^2=10$、幅度 0.1–0.5。$\sigma^2=4$ 出现在 BNN low-SNR 汇总中。 |
| K=64/68 原稿、318.1→30.26 s | 本地 seed-400 旧配置记 `64+4=68`、实际 double-flow。318.1 s 的逐 seed timing 指向 K=16 single-flow，30.26 s 是 K=8 的 seed-400 pilot。原 `7.3×` 使用八链累计。保留原指标和 timing 各自的来源。 |
| rebuttal K≥8 已达到普遍饱和，或 10 月草稿的新数为汇总效应 | Depth pilot 只存 4/8/16/32 的 seed 400；另一张 baseline pilot 的 K8 有不同时间和 reference 记录。困难配置用 16/32/64 与各自的训练预算；weak signal 并非表中 RAT 一项独优。 |
| Rebuttal notebook 默认 10,000/2,000，重复调用复用 cache，真实数据已有预测指标 | 当前 notebook 和参考协议记录 6,000/1,000；bridge 每次重新运行并写同一路径。Boston/GSE 的现存表有 posterior discrepancy 和 known-zero JS，test prediction/classification 列仍为空。 |
| BNN 11-05 附件就是 HEAD，playground 输出为空；moderate $p=50$ 完全没有结果 | HEAD 的 BNN path-level commit 是 09-21，多个实现特征和附件摘要吻合但无法对附件做字节核对。本地 playground 有已执行输出。$p=50$ 在汇总中有历史结果，是否纳入最终主表仍按稿件确认。 |
| 历史 runner、MCMC 和 draft 名称可以互换 | 根 `rebuttal27/runner.py` 缺同目录相对依赖，最新实跑以包内路径为据；历史 Slurm 引用旧文件位置。BNN 当前 matched ESS 与 20 次浅层稿件记载的 MH 分属不同协议。旧 attention/spline TeX 与当前 role-aware affine IAF 有明确版本差异。 |

## 4. 未解决的冲突与待用户确认

1. **AAAI 正式证据**。哪份源文件对应 accepted 稿、最终各条 author response 和 CRC？稿中引用的深度、posterior 表与 timing 分别采用哪些配置？本地已能定位近似数字与 seed-400 表，full rebuttal replicates、supplement 的最终版和 time protocol 尚有缺口。
2. **目标与指标**。AAAI 后续主张应保留现有 cross-target 比较还是已有独立的 matched hard-DSS 输出？BNN 的 smooth gate 是正式模型还是 hard target 的 surrogate？最终稿的 smoothing 条件、零点原子、SKL estimator、估计失败和 chain diagnostics 尚待相应来源。
3. **BNN 权威版本**。11 月附件和最后 simulator/外部 baseline adapters、20 次浅层诊断与 draws 放在哪里？以哪个提交/工作包连接正式投稿的函数、seed、split、汇总和图？`final_mlp_summary.csv` 保留 $p=50$，需确认其论文归属。
4. **BNN 科学决策**。最终用哪一种 incoming/outgoing/group prior 约定，以及参数、边或路径采用什么 density？低信息塌缩与 paired-product 的预测/选择落差仍悬而未决。ICLR 最终决定和修订方向须由用户确认。
5. **AAAI 交付**。接收信息有历史记忆支持。CRC/展示、注册、资助和志愿者工作需按用户掌握的通知和实际提交状态确认。

## 5. 后续继续的位置

**RAT-Flow** 从已有 accepted/CRC 源文件、最终作者回复和 [结果索引](codex/REPORT.md) 的逐表对应开始。重点先锁定 old posterior、K=16 timing 和 seed-400 rebuttal 的出处，再确定可写入稿件的主张。

**BNN** 从 [ONGOING](codex/ONGOING.md) 的 NF28/NF31 版本和 estimand 对齐开始。确认当前 prior、gate 与结构计数，同时找回浅层 MH 和 20 次 MLP 的原始包。已有结果可界定 NF29 的 collapse 和 paired-product 问题，用作下一次 Chat 讨论的证据。

## 6. 新建知识文件

| 文件 | 内容 |
| --- | --- |
| [AGENTS.md](AGENTS.md) | 用户的科研、代码、实验、写作规范及 Chat/Codex 分工。 |
| [codex/PROJECT.md](codex/PROJECT.md) | 背景、两条主线、历史演进和入口。 |
| [codex/THEORY.md](codex/THEORY.md) | 确定的数学基础、目标、关键公式与静态实现对照。 |
| [codex/STATE.md](codex/STATE.md) | 仓库证据、版本、配置、日志、稿件和缺口。 |
| [codex/ONGOING.md](codex/ONGOING.md) | 未决研究与交付议题、假设及讨论停留处。 |
| [codex/DECISIONS.md](codex/DECISIONS.md) | 保留的研究决策、缘由和适用范围。 |
| [codex/REPORT.md](codex/REPORT.md) | 已有结果、限制和具体证据索引。 |
| [RECONCILIATION_REPORT.md](RECONCILIATION_REPORT.md) | 迁移对照、待确认事项和续接点。 |

沿用原有 supplement、rebuttal 包说明、TeX 和历史结果作为一手资料。此次变更为以上八份 Markdown。原始 `PROJECT_MEMORY.md` 的 SHA-256 为 `C1270A26F2382E6B833D6241571D8117AEF6281C20D57C51472FB47AF59F292B`。未启动科研运行、修改现有代码、提交或连接远端。等待用户审查。
