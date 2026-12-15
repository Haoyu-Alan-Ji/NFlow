# AAAI camera-ready · 主稿清理记录

[主稿](../papers/aaai/main.tex)沿用粘贴稿的图件和文献路径，可放回原 Overleaf 工程。原始附件、图件、正式结果和实验代码均未改动。

~~~text
Methodology modified: NO
Methodology diff: EMPTY
~~~

**文字。** 初次清理时，Method 外共 15 处 `LVR-DSS` 改为 `DSS-LVR`。按首次清理时的行号，摘要 L60–61 共 3 处，引言 L81、83、87、90、92、93、109 共 7 处，图 1 图注 L99 一处，贡献列表 L119、121、123 共 3 处，结论 L784 一处。未发现独立的 `LVRDSS`。实验段和表注无须替换。图 1 内原有的 `DSS LVR` 字样保持不变。

随后按作者确认的顺序调整引言 L91–93。每轮先更新幅度 U，再更新激活 V，最后更新阈值 τ。这三行的两处术语合并为 L91 一处。贡献列表、图 1 和正式实现已与此一致。Method 的式 (4) 及 L304 保持原文。

**注释。** 删除 62 行文字注释和一个行尾片段。包括原稿 L83–85、102–113 的旧引言与公式说明，L118–164 之间的合作者对话、旧架构及 MFVB 解释，L181–200 之间已替换的实验和贡献表述，以及 L811 的旧附表说明。保留模板 `DO NOT CHANGE THIS`、`DO NOT ADD OPTIONS`、submission 选项、清单提示、控制空白的 `%` 和非文字型注释。Method 全段和实验指标 L678–712 的彩色文字未动，`\chR`、`\chG`、`\chBL`、`\color`、表格底色及 Example 2 的原文脚注全部保留。

**宏包。** 全文扫描后去掉 `booktabs`、`multirow` 各一次重复加载。保留 `amsfonts` 供 `\mathbb` 使用，去掉未用其额外符号的 `amssymb`。`aaai2027.sty` 已加载 `placeins`。五个浮动体均为 `[!t]`，已去掉 `dblfloatfix`，旧 `fixltx2e` 警告随之消失。保留 `amsmath`、`bm`、`booktabs`、`multirow`、`xcolor[table]` 及其 `colortbl` 支持，所有模板必需包和原选项未改。与只保留原宏包组合的对照稿比较，8 页在 115 dpi 下逐页像素相同。

**编译。** 使用本机 AuthorKit27 原版 `aaai2027.sty`、`aaai2027.bst` 和仓库的 `intro.pdf`、`joint.pdf`，在临时目录以 pdfLaTeX 连跑三遍。主稿生成 8 页，无 LaTeX 错误、未定义命令、宏包、表格或图件错误。**完整文献编译未通过**，BibTeX 找不到 `aaai/references_rat.bib`，20 个不同引用键均未解析。未用旧库或占位文献替代。另有三处需留意。

- L734 的 `tab:selection` 没有定义，PDF 显示 Appendix Table ??。L282、437 的流密度公式引用误指 (2)。
- Method 中 L173、208、322、454、497 有 5 处公式超宽，最大约 24.6 pt。另有 3 处行内空白过宽警告。调整顺序后第 3 页另有一处纵向留白警告。对照稿有相同的排版警告。
- 图 2 图注 L523 仍为 `1`，实验指标 L686 红字中的 KL 定义停在 `\int \log`。两处均未改写。

[理论核对的 19 项结果](METHODOLOGY_CAMERA_READY_AUDIT.md)为 **Complete 2、Partial 10、Missing 5、Not verifiable 2**。Method 内仍需核对式 (4) L299、301 和 L304 的顺序，平滑系数的 U/V 与最终读出 L469、484、495。主稿的平滑段 L257–267 缺先验 CDF 比较、误差界和收敛推导，相关工作缺 Fallah–Rozell 和 Davies 等人的引用。完整 ELBO 推导和伪代码需对应版本的 Supplement 才能核实。
