# 研究决策与理由

| 决策 | 理由与适用范围 |
| --- | --- |
| 在连续 augmented space 拟合 flow，再 pushforward | 连续双射提供可计算密度，阈值映射在系数空间保留 DSS 零点质量。 |
| 将 slab、activation、threshold 分角色 | 各自的统计语义不同。共享阈值控制结构比例，transport 学习更一般的后验耦合。 |
| 保留 RAT-Flow 与 DSS-LVR BNN 两条论文 | 数学表示有继承关系，现用的 coupling/IAF、参考采样器和科学主张各有对应证据。 |
| 一个 primitive node state 对应一个门控 | 硬模型用幂等性化简，随后采用一次连续化。Node gates 可由联合 draws 推得诱导 edges 和 paths，历史独立 edge 另作对照。 |
| 保留一般 group family，等待确认参数约定 | 11 月理论允许 overlaps、任意共享阈值及 joint slab。Incoming/outgoing 的最终论文选型及参数/密度报告口径待用户和合作者确认。 |
| 传统 MFVB-DSS 与 latent mean-field 同时保留 | Bernoulli–Gaussian mixture 基线与同一潜模型中的独立 Gaussian 近似回答不同问题。 |
| 分开报告后验保真、支持集、函数与压缩 | 联合与边际都有意义。有效近零网络、失败环境、joint/PIP 差异和类不平衡都影响解释。用户偏好有明确对象的 KL/SKL、JS 等指标。 |
| 优先浅层 matched MCMC | 深 BNN 的 multimodality、label switching 和链混合会影响 reference。跨目标结果可以作为描述性比较，需注明 gate 与 PIP 定义。 |
| 以实际数据、配置和产物为实验锚点 | 保存 seed、split、参数和 source；以小型 matched pilot 定位失败，再讨论扩大规模。早期被替换的方案和现有结果作为历史记录。 |
| 保留计时协议和不利结果 | 明确测量范围、设备、chain 数、预算、累计或 wall time。K=68/16/8 和 MH/ESS/projection 各按自身证据引用。 |
| 当前 RAT 用一个可逆 flow、一个共享阈值 | 分角色 coupling 在同一 flow 内组合。保留原稿与历史实验的独立配置记录。 |
| DSS-LVR 实验入口仅保留本方法 | 用户决定以后重新选择外部对照。含历史对照的混合结果表仍可支持稿件核对。 |
| 科研方向由人确认 | Chat 用于推理和研究讨论，Codex 执行授权的技术工作。形成结论后再更新理论、状态与结果文档。 |

决策依据见 项目记忆 §6–7 (Git `02f1b86:codex/PROJECT_MEMORY.md`)。本次迁移确认的例外、证据和待决项见 [核验报告](../RECONCILIATION_REPORT.md)。
