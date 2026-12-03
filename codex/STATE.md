# 已核验的仓库状态

核验日期 2026-12-03。Git 根目录为 `E:\positron\NFlow`，分支 `main`，HEAD 为 `31fb5f3056c439b3b3e1e2246636fb0bb4fa69d0`（2026-12-02，`finish rebuttal`）。本地 `origin/main` 指向同一 commit。配置的 fetch/push URL 均为 `https://github.com/Haoyu-Alan-Ji/NFlow.git`，远端实时状态和账号迁移状态未查询。初始工作树只报告未跟踪的 `codex/PROJECT_MEMORY.md`，`data/`、`data2/` 是 ignored 的本地实验档案。最初未发现适用的 `AGENTS.md` 或同功能的长期知识库。

| Git 证据 | 可确认的状态 |
| --- | --- |
| `31fb5f3` | 增量集中在 `AAAI27_rebuttal_verified/` 的 runners、数据、notebook 与结果。该 commit 未更新根 `Python/` 研究模型。 |
| `95fdfae`、`a723471`（10-28） | AAAI MFVB 迭代。根目录 `final_mlp_summary.csv` 最后触及于 `a723471`。 |
| `83e0701`、`b5e815a`、`3d1af8c`、`1b3433e`（09-21 至 09-24） | 随后的落盘主要经实验材料、notebooks 和结果追踪。 |
| `0810c56`（09-21，`reproduce iaf`） | 根目录 `Python/model2.py`、`bnn_train.py`、`bnn_mcmc.py`、`bnn_metric.py` 的最后 Git 修改。HEAD 已见与 11 月记忆重合的实现特征，11 月附件的逐字一致性和是否有新提交仍需外部材料对照。 |
| `2dd7996`、`4c02663`（09-15、09-11） | 历史 BNN compact ablations 与 attention/spline 稿件的 Git 锚点。 |

## 入口与版本

| 范围 | 代码与证据入口 |
| --- | --- |
| RAT 标量 | [数据生成](../Python/make_data.py)、[`simfun1`](../Python/simfun.py)、[`build_flow_vi`](../Python/model.py)、[`simflow_stagewise`](../Python/framework.py)、[配置](../Python/config.py)、[checkpoint score](../Python/checkpoint_rule.py)、[指标](../Python/metric.py)、[产物保存](../Python/artifact.py)。 |
| AAAI 原始批处理 | [Python runner](../test/AAAI/run.py)、[R ESS](../test/AAAI/run.R)、[hard DSS MH](../test/AAAI/run_mh_hard_dss.R)、[Slurm 入口](../test/AAAI/last_array.sh)、[后处理](../test/AAAI/postprocess_tables.py)。历史 Slurm 内有 `test/run.py`、`test/last_array.sh` 等旧路径，与实际跟踪位置 `test/AAAI/` 有差异。 |
| AAAI rebuttal | 以 [本地任务 notebook](../AAAI27_rebuttal_verified/rebuttal_local_tasks.ipynb)、[CLI](../AAAI27_rebuttal_verified/run_rebuttal.py)、[包内 runner](../AAAI27_rebuttal_verified/rebuttal27/runner.py)、[数据](../AAAI27_rebuttal_verified/rebuttal27/data.py)、[R bridge](../AAAI27_rebuttal_verified/rebuttal27/r_bridge.py) 对照当前输出。[根目录旧 runner](../rebuttal27/runner.py) 的相对依赖在其目录中缺失，也早于新路径的若干配置。 |
| BNN | [模型](../Python/model2.py)、[训练](../Python/bnn_train.py)、[匹配 ESS](../Python/bnn_mcmc.py)、[指标](../Python/bnn_metric.py)、[实验工具](../Python/experiment_utils.py)、[非线性 playground](../test/dss_lvr_fast_nonlinear_playground.ipynb)、[IAF 排序诊断](../test/iaf_ordering_depth_test.ipynb)、[历史 group runner](../test/tuning/run_mlp_group_selection.py)。[通用 autoregressive 模块](../Python/autoregressive.py) 与 grouped 模型内的 IAF 定义都存在。 |

AAAI 包的 [SHA-256 清单](../AAAI27_rebuttal_verified/ORIGINAL_SOURCE_SHA256.json) 中 12 个受保护文件均与实际字节一致。抽查的根目录 RAT 模型、trainer、metric 和两个 R sampler 与打包副本的 Git blob 相同。这核对了当前快照与包内清单的自洽性。最终提交论文与这些文件的版本关系仍待确认。

两个静态入口细节也影响后续复现。Rebuttal CLI 默认仍是 10,000/2,000 和 `beta_eps=0.5`，与保存 notebook 的参数不同。直接调用 `run_poisson` 时，源码默认的 `('baseline')` 是字符串，循环按字符迭代。已保存的成功 notebook 调用显式传入 `settings=('baseline',)`。本次只记录差异。

## 配置、产物与日志

- **原稿及本地分支产物。** [三张补充表与伪代码](../RAT_Flow_CodeSupplement/code_data_supplement/README.md) 记录五种 Gaussian 环境、400–499 及 60/20/20 split。Low SNR 的 $\sigma^2=10$、weak signal 的幅度 0.1–0.5 与当前生成脚本一致。已读 `data/n160p100/n160p100_last_output/last_default/simple/seed_400/` 的 manifest、模型和训练配置。其 `K_q=64, K_g=4`，总深度 68，执行结构标为 double-flow，报告结构标为 single-flow。相应 `data2/n160p100/n160p100_rat_k16_output/rat_k16/simple/seed_400/` 明确是 16 cycles、48 transforms、single-flow，二者固定训练温度均为 0.8。目录中已有结果表、stage summaries 和训练 history，原始 timing 的逐 seed 路径见 [runtime_raw.csv](../results/runtime_raw.csv)。
- **本地 rebuttal。** 已有 7 张实验比较表和 1 张 MH projection 表，以及 14 个 seed-400 ESS 参考目录。现存参考协议均为 6,000 iterations、1,000 burn-in、thin 1、5,000 retained、`beta_eps=.05`、split seed 12345。Notebook 的执行输出与多数表一致。baseline 的多个任务共用 ESS 输出路径，当前 `baseline/reference_protocol.json` 的 72.01 秒与 MFVB baseline 表一致，depth pilot 表记录自己的 98.81 秒。当前 bridge 每次重新算 ESS 并写同路径，旧 README 中 cache/reuse 与 notebook 10,000/2,000 的说明需按当前 bridge、[fresh-run 说明](../AAAI27_rebuttal_verified/MCMC_FRESH_RUN.md) 与保存产物理解。
- **rebuttal 优化预算。** `paper_full` 默认 68 cycles，温度固定 0.8，warmup 200，五阶段各 500–1000，128 ELBO draws，最终 4,000 draws。`pilot` 为温度 0.5→0.1、warmup 100、六阶段各 40–100，32 ELBO draws，最终 600 draws。保存 notebook 的 baseline/correlation/Poisson/real-data 调用主要是 `pilot`/K=8，depth 表为 4/8/16/32，困难场景实跑记录为 K=16/32/64，flow 阶段预算逐场景覆盖，MFVB epoch 设置独立。真实数据管线有注入噪声对照与相应 ESS 参考，当前结果表的预测列为空。参数详见 [结果索引](REPORT.md)。
- **BNN。** `final_mlp_summary.csv` 是已追踪汇总，报告各 regime 的计划、成功和缺失数。根目录的 seed 569 PDF 有实际图面，与历史浅层 `x1,x4` 选例数值一致。未定位最终 09/24 完整 simulator、全部外部 baseline adapters、论文级浅层 20-seed draws 与 chain diagnostics。旧 `results/dss_lvr_highdim_pilot` 与 `results/mlp_group_selection` 目录未找到，但有 compact archive。playground 含已执行 cells，另一个 [诊断 notebook](../test/dss_lvr_iaf_regression_diagnostics.ipynb) 留有 `run_experiment` NameError。该错误对应保存的当时会话。
- **文件类型。** [figures/](../figures/) 含 RAT 的 posterior recovery、last recovery、PIP 与 local check PNG/PDF。[历史 BNN 图表](../results/legacy_results_compact/) 有六组 ablation 图。[早期 BNN/attention-spline TeX](../file/methid.tex) 含未完成的实验、纵向数据和附录段落，[`1dbnn.md`](../file/1dbnn.md) 是旧 direct-unit 说明，[`cite.md`](../file/cite.md) 保存 DSS-LVR 公式。仓库有 [AAAI 评审汇编 HTML](../aaai27_reviews.html) 与 code supplement ZIP，未定位接受信原件、最终回复全本、AAAI 主稿/CRC 或 ICLR 正式投稿 PDF。可读 logs 主要是历史 notebook stdout/error、`history.csv` 与 chain summaries，本次未发现可供比对的独立 `.log`/`.out`/`.err` 文件。
