"""Chinese report and standalone LaTeX tables from the same summary fields."""


def fmt(x, places=5, signed=False):
    if x is None:
        return "—"
    return format(x, ("+" if signed else "") + f".{places}f")


def table(headers, rows):
    def line(row):
        return "| " + " | ".join("—" if x is None else str(x) for x in row) + " |"
    return "\n".join([line(headers), line(["---"] + ["---:"] * (len(headers) - 1)),
                      *(line(r) for r in rows)])


def tabular(caption, heads, body):
    # Pure LaTeX. A single double-column float with no extra packages.
    def line(row):
        return " & ".join(str(x).replace("—", "--") for x in row) + r" \\"
    return "\n".join([r"\begin{table*}[t]", r"\centering\scriptsize",
                      r"\setlength{\tabcolsep}{3pt}", r"\caption{" + caption + "}",
                      r"\begin{tabular}{lllrrrrr}", r"\hline", line(heads), r"\hline",
                      *(line(row) for row in body), r"\hline", r"\end{tabular}", r"\end{table*}"])


def render(summary, pairs, bins):
    methods = summary["methods"]
    prefix = "预检样例 · 不计入正式拟合" if summary["pilot"] else "Smooth 正弦交互"
    md = [f"# DSS-LVR BNN 四行消融 · {prefix}"]
    tex = []
    denom = []
    heads = ("Model", "IAF ordering", "MADE mask", "R²_f", "TPR", "FPR", "Path sparsity (%)", "Time (s)")
    tex_heads = (*heads[:3], r"$R^2_f$", "TPR", "FPR", r"Path sparsity (\%)", "Time (s)")
    labels = (("best_", "五份独立数据按 A 择一", "Best of five independent datasets selected on A"),
              ("equal_raw_", "原始十份组均值", "Unfiltered means of complete ten-dataset groups"),
              ("equal_kept_", "联合筛选后的十份组均值", "Group means conditional on recovery and usable structure"))
    for key, title, caption in labels:
        body = []
        for r in methods:
            # The last two columns of the design identify the specific DSS-LVR variant.
            model = "Dense BNN" if r["method"] == 1 else "DSS-LVR"
            metrics = ("r2", "tpr", "fpr", "path_sparsity_pct")
            body.append([model, r["ordering"], r["mask"], *(fmt(r[key + k]) for k in metrics),
                         fmt(r["train_s"], 3)])
            counts = ["—" if r["method"] == 1 and k in ("tpr", "fpr")
                      else r[key + k + "_n"] for k in metrics]
            denom.append([r["method"], title, *counts])
        md.extend(["## " + title, table(heads, body)])
        tex.append(tabular(caption + ". Time is averaged over all full-budget fits.", tex_heads, body))
    agreement = summary["agreement"]
    md.extend([
        "[逐次结果](runs.csv) · [A 选择锁定](best5_selection.csv) · [五选一](best5.csv) · "
        "[十份组](groups10.csv) · [方法汇总](methods.csv) · [配对差](paired.csv) · [LaTeX 表](tables.tex)",
        "四行依次引入联合组门、角色循环排列及单通道角色边界掩码。相邻差值只对应这些给定组合。"
        "各行均为六层仿射 IAF。没有旧 coupling 对照，本表不能回答相对于旧变换的加速倍数。",
        "每个数据 seed 每种方法只拟合一次。五选一先用含噪 A 挑选，再读取留出 B 上的信号 R²。"
        "A 的预测标准差至少 0.0001 且相对训练均值基线的 Q_A 严格为正才通过验证。"
        "优先从通过者中选未舍入 Q_A 最大者，精确同分取较小 seed。若全组未通过，仍保留能评分者中 Q_A 最高的一次并标明。"
        "没有可评 A 时留空。任何 B 结果和结构判据均不触发递补。",
        "五份组包含五份独立数据。择优同时选择了数据难度和训练表现，不能由此估计随机数据的无条件表现。"
        f"四行都选出胜者的 {agreement['all_available']} 个组中，四行同选一个 seed 共 {agreement['all_same']} 组。"
        "不同方法可能选中不同数据。共同测试数据上的差值见下方逐 seed 对比。",
        "## A 胜者与 B 结果",
        table(("行", "五份组", "选出", "A 通过", "B 有分", "B≤0", "正分结构缺失", "正分全开",
               "其余正分断路", "联合保留", "胜者平均秒数"),
              ([r["method"], r["best_groups_n"], r["best_selected_n"], r["best_pass_A_n"],
                r["best_r2_n"], r["best_nonpositive_n"], r["best_missing_structure_n"],
                r["best_full_open_n"], r["best_no_route_n"], r["best_kept_n"],
                fmt(r["best_train_s"], 3)] for r in methods)),
        "## 原始结果与联合筛选",
        "原始十份组逐指标要求十份齐全，零和负分照计。缺项的组在相应指标上留空。"
        "清理时只保留 B 信号 R² 严格为正的拟合。稀疏三行另要求结构有效、三层未全部入选、至少一抽有完整通路。"
        "是否通过 A、是否入选五选一都不参与清理。清理前后的差值同时反映剔除及分母变化。",
        table(("行", "计划", "A 通过", "不可评分", "非正分", "正分结构缺失", "正分全开", "其余正分断路",
               "保留", "全部可评分均值", "保留合并均值", "原始缺组", "无保留组"),
              ([r["method"], r["planned_n"], r["pass_A_n"], r["unscorable_n"], r["nonpositive_n"],
                r["missing_structure_n"], r["full_open_n"], r["no_route_n"], r["kept_n"],
                fmt(r["scorable_r2"]), fmt(r["kept_r2"]), r["incomplete_groups"] or "无",
                r["empty_groups"] or "无"] for r in methods)),
        "本表的两项合并均值按实际记录等权，分母分别为计划数减不可评分数、保留数。"
        "下表展示同一方法内择优及事后筛选如何改变均值。五份组要求五份 B 成绩齐全且存在 A 胜者，"
        "十份组要求原始和清理均值都有定义。先在组内相减，再按组等权平均。这些差值不衡量方法间的收益。",
        table(("行", "五选一减同组原始均值", "五份组数", "清理减同组原始均值", "十份组数"),
              ([r["method"], fmt(r["best_minus_group_raw"], signed=True), r["best_minus_group_raw_n"],
                fmt(r["kept_minus_raw"], signed=True), r["kept_minus_raw_n"]] for r in methods)),
        "开头三张表按有值的组等权，下表列出各指标的实际组数。横杠表示不适用或无可用数值。",
        table(("行", "口径", "R²_f", "TPR", "FPR", "路径"), denom),
        "输入和两层隐藏节点分别按末轮 500 抽中门证据超过共享阈值的频率严格大于 0.5 入选。"
        "整网全开要求 200、20、20 个节点全部入选。完全断路要求每一抽都至少有一层没有开启节点。"
        "隐藏路径稀疏率为 100 × [1 − mean(H1 × H2)/400]，先在每抽内相乘，排除输入层。"
        "TPR 和 FPR 为比例，路径列为百分数。Dense 无输入选择、隐藏路径稀疏率固定为 0%。",
        "## 保留记录中的部分恢复",
        table(("行", "n", "最低", "下四分位", "中位", "均值", "(0,.1]", "(.1,.2]", "(.2,.3]",
               "(.3,.4]", "(.4,1]", "去最低一次增量"),
              ([r["method"], r["kept_n"], fmt(r["kept_min"]), fmt(r["kept_q25"]),
                fmt(r["kept_median"]), fmt(r["kept_r2"]), *(r[k] for k in bins),
                fmt(r["drop_min_gain"])] for r in methods)),
        "[保留记录](retained.csv)按方法与 R² 升序列出，标明方法和组内下四分位。"
        "区间仅供描述，低正分仍保留。最低一次的影响按（保留均值 − 最小值）/（保留数 − 1）计算，"
        "至少两次才有定义。不据此改排名，也不能从低分直接推断局部最优。"
        "[正分但结构未通过或缺失](excluded_positive.csv)单列，不进入部分恢复统计。",
        "## 同一数据上的配对差",
        table(("左减右", "样本", "共同数", "ΔR²_f", "95% 区间", "ΔTPR", "ΔFPR", "Δ路径百分点", "Δ秒"),
              ([r["contrast"], "双方可评" if r["sample"] == "scorable" else "双方保留",
                r["common_n"], fmt(r["delta_r2"], signed=True),
                f"[{fmt(r['r2_lo'])}, {fmt(r['r2_hi'])}]" if r["common_n"] else "—",
                *(fmt(r["delta_" + k], signed=True) for k in ("tpr", "fpr", "path_sparsity_pct", "train_s"))]
               for r in pairs)),
        f"同 seed 下左行减右行。按共同 seed 有放回抽样 {summary['bootstrap_replicates']:,} 次，"
        f"取均值差的 2.5% 与 97.5% 分位数，随机种子 {summary['bootstrap_seed']}。"
        "单对区间退化，无法反映跨数据波动。各指标的有效对数和区间见配对差表。"
        "双方保留仅限两行同时通过联合判据的记录。",
        "## 计算成本",
        table(("行", "完整预算次数", "数值失败", "完整训练均时 (s)", "终态训练合计 (s)", "尝试合计 (s)"),
              ([r["method"], r["complete_n"], r["numeric_failure_n"], fmt(r["train_s"], 3),
                fmt(r["total_train_s"], 3), fmt(r["total_attempt_s"], 3)] for r in methods)),
        "主表 Time 按完成全部更新的单次训练计时，含预热和实际发生的图捕获，排除排队、数据生成和末轮评分。"
        "尝试合计另计中断前记录的训练时间，末次心跳后的未记录耗时不在其中。"
        "逐次结果列出评分时间、显存、设备和作业编号。"
        "每组五次总训练时间及胜者实际时间见五选一表。",
    ])
    memory = [
        f"{prefix}四行消融，{summary['runs']} 条拟合，{summary['best5']} 个跨数据选择，"
        f"{summary['groups10']} 个十份组。每份数据各方法一次训练。按 A 锁定后评分全部可评 B。",
        "下列 R² 依次为跨数据五选一均值、原始十份组均值、按正分及有效结构保留后的十份组均值。"
        "Dense 仅按正分筛选。隐藏路径稀疏率不含输入。",
    ]
    for r in methods:
        memory.append(f"第 {r['method']} 行 {r['model']}，R² 为 {fmt(r['best_r2'])}、"
                      f"{fmt(r['equal_raw_r2'])}、{fmt(r['equal_kept_r2'])}，可评 {r['scorable_n']}/"
                      f"{r['planned_n']}，保留 {r['kept_n']}，胜者有分 {r['best_r2_n']}/{r['best_groups_n']}。")
    memory.append("双方可评时，同一 seed 上的平均 R² 差与对数为 " +
                  "，".join(f"{r['contrast']} {fmt(r['delta_r2'], signed=True)}（{r['common_n']} 对）"
                           for r in pairs if r["sample"] == "scorable") +
                  "。五选一包含数据难度的选择，方法可能选中不同数据。")
    return "\n\n".join(md), "\n\n".join(tex), "\n\n".join(memory)
