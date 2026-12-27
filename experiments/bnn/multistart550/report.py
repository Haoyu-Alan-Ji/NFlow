"""Chinese result narrative, compact TeX and deterministic vector plots."""
from .protocol import SMOOTH
from .stats import BOOT_SEED, BOOTSTRAPS, groups, mean


LABELS = {1: "Dense", 2: "Ordinary", 3: "Role-aware", 4: "Full"}


def fmt(x, digits=4, sign=False):
    if x is None:
        return "NA"
    if 0 < abs(x) < 10 ** -digits:
        return format(x, ("+" if sign else "") + ".2e")
    return format(x, ("+" if sign else "") + f".{digits}f")


def _name(row):
    if row["scenario"] == SMOOTH:
        return LABELS[row["method"]]
    if row["p"] != 200:
        return f"p={row['p']}"
    if row["rho"]:
        return f"ρ={row['rho']}"
    return "ω=2"


def _table(headers, rows):
    def line(row):
        return "| " + " | ".join(str(v) for v in row) + " |"
    return "\n".join([line(headers), line(["---"] + ["---:"] * (len(headers) - 1)),
                      *(line(row) for row in rows)])


def _write(path, value):
    path.write_text(value.rstrip() + "\n", encoding="utf8", newline="\n")


def _charts(rows):
    """Small multiples share units within each row. Missing observations break the line."""
    cols = [
        ("Smooth | ablation", lambda r: r["scenario"] == SMOOTH),
        ("Full | frequency, correlation", lambda r: r["method"] == 4 and r["p"] == 200),
        ("Full | additional inputs", lambda r: r["method"] == 4 and
         (r["scenario"] == SMOOTH or r["p"] != 200)),
    ]
    metrics = (("r2", "Signal R²"), ("failure_rate", "Failure rate"), ("missing_rate", "Missing rate"),
               ("fp", "False positives"), ("fn", "False negatives"), ("fdp", "False discovery proportion"),
               ("path_sparsity_pct", "Hidden path sparsity (%)"), ("wall_s", "Wall time (s)"))
    colors = ("#195DA7", "#DB510D", "#137C6A", "#782D9D", "#925916")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1210 1625" width="1210" height="1625">',
           '<title>Best of k starts, equal dataset weights</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" fill="#18334C" font-size="13">']
    for col, (heading, use) in enumerate(cols):
        x0 = 400 * col + 72
        lines = list(groups((r for r in rows if use(r)), "scenario", "method").values())
        svg.append(f'<text x="{x0-55}" y="30" font-size="18" font-weight="bold">{heading}</text>')
        for j, line in enumerate(lines):
            label = _name(line[0])
            x, y = x0 - 50 + 125 * (j % 3), 55 + (j // 3) * 22
            svg.append(f'<circle cx="{x}" cy="{y-4}" r="4" fill="{colors[j]}"/>'
                       f'<text x="{x+9}" y="{y}">{label}</text>')
        for i, (metric, label) in enumerate(metrics):
            base = 240 + i * 190
            values = [r[metric] for r in rows if r[metric] is not None]
            lo, hi = min(values, default=0), max(values, default=1)
            if hi == lo:
                lo, hi = min(0, lo), max(1, hi)
            svg.append(f'<text x="{x0-55}" y="{base-128}" font-weight="bold">{label}</text>')
            for tick in range(3):
                y, value = base - 53*tick, lo + tick*(hi-lo)/2
                svg.append(f'<path stroke="#D9E2EC" d="M{x0} {y}h296"/>'
                           f'<text x="{x0-7}" y="{y+4}" text-anchor="end">{value:.3g}</text>')
            for k in range(5):
                svg.append(f'<text x="{x0+k*74}" y="{base+21}" text-anchor="middle">{k+1}</text>')
            for j, line in enumerate(lines):
                last = None
                for r in line:
                    if r[metric] is None:
                        last = None
                        continue
                    x = x0 + 74 * (r["k"] - 1)
                    y = base - 106 * (r[metric] - lo) / (hi - lo)
                    if last:
                        svg.append(f'<path d="M{last} L{x} {y:.2f}" stroke="{colors[j]}" stroke-width="2"/>')
                    svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="3.1" fill="{colors[j]}">'
                               f'<title>{_name(r)} k={r["k"]}, {metric}={r[metric]:.6g}</title></circle>')
                    last = f"{x} {y:.2f}"
    return "\n".join([*svg, "</g></svg>"])


def _tex(rows, pilot):
    result = []
    for mode in ("single", "selected"):
        caption = ("Pilot" if pilot else "Single starts" if mode == "single" else
                   "Five starts per dataset, minimum noisy validation MSE")
        body = []
        for r in rows:
            if r["mode"] != mode:
                continue
            cells = [LABELS[r["method"]], r["p"], r["rho"], r["omega"],
                     f'{r["success_n"]}/{r["planned_n"]}', r["failure_n"], r["missing_n"],
                     fmt(r["strict_r2"]), *(fmt(r[m], 3) for m in ("tpr", "fpr", "fp", "fn", "fdp")),
                     fmt(r["path_sparsity_pct"], 1), fmt(r["wall_s"], 1)]
            body.append(" & ".join(map(str, cells)) + r" \\")
        result.append("\n".join([
            r"\begin{table*}[t]\centering\scriptsize\setlength{\tabcolsep}{2.4pt}",
            r"\caption{" + caption + r". Signal $R_f^2$ requires complete coverage. Other metrics use "
            r"available scores. Time sums all attempted starts per decision, including failures. "
            r"Ordinary and Role-aware denote DSS-LVR with uniform MADE masks. Full uses role boundaries.}",
            r"\begin{tabular}{l*{14}{r}}\hline",
            r"Model & $p$ & $\rho$ & $\omega$ & Success & Fail & NA & $R_f^2$ & TPR & FPR & FP & FN "
            r"& FDP & Sparse (\%) & Time (s) \\ \hline", *body, r"\hline\end{tabular}\end{table*}"]))
    return "\n\n".join(result)


def _main(rows):
    return _table(("方法", "p", "ρ", "ω", "成功/计划", "失败", "缺失", "R² n", "严格 R²", "可评 R² ± SD",
                   "结构 n", "TPR", "FPR", "FP", "FN", "FDP", "路径稀疏 %", "壁钟 s", "训练 s"),
                  ([LABELS[r["method"]], r["p"], r["rho"], r["omega"], f"{r['success_n']}/{r['planned_n']}",
                    r["failure_n"], r["missing_n"], r["r2_n"], fmt(r["strict_r2"]),
                    fmt(r["r2"]) + " ± " + fmt(r["r2_sd"]), r["tpr_n"] if r["method"] != 1 else "NA",
                    *(fmt(r[n]) for n in ("tpr", "fpr", "fp", "fn", "fdp")),
                    *(fmt(r[n], 2) for n in ("path_sparsity_pct", "wall_s", "train_s"))] for r in rows))


def _comparison(tables, pilot):
    metrics = tables["metrics"]
    single = [r for r in metrics if r["mode"] == "single"]
    selected = [r for r in metrics if r["mode"] == "selected"]
    decision = "预检单次" if pilot else "同数据五选一"
    mode = {"single": "单次", "selected": decision}
    md = ["# DSS-LVR BNN · " + ("独立 GPU 预检，排除在正式实验外" if pilot else "固定数据的五次独立启动"),
          "四行依次为 Dense BNN、普通 IAF 的 DSS-LVR、角色循环 IAF 的 DSS-LVR、再加单通道角色边界掩码的 Full。"
          "前三行使用均匀 MADE。下表单次成本以一次拟合计，选中成本合计候选的全部耗时，均含失败。"]
    for name, use in (("Smooth 四行消融", lambda r: r["scenario"] == SMOOTH),
                      ("Full 各场景", lambda r: r["method"] == 4)):
        md.extend(["## " + name, "### 单次启动", _main(filter(use, single)),
                   "### " + decision, _main(filter(use, selected))])
    md.extend([
        "信号 R² 在 B 上以真信号自身均值为基准。严格均值逐项要求所有记录有值。可评均值包含负分和零分，"
        "± 为样本标准差，单次按启动、入选按数据份。结构列仅用 B 有分且结构有效的记录。"
        "Dense 无输入选择，路径稀疏率为 0%。训练、诊断、末轮读出和总壁钟分别记录，排队时间不计。"
        "若有基础设施重试，attempt_s 另含此前心跳累计时间。",
        "[逐次记录](runs.csv) · [含噪 A 锁定](selection.csv) · [入选或空缺](best5.csv) · "
        "[各指标分母、均值和 SD](metrics.csv) · [论文表](tables.tex)",
        "## 失败及成功子集",
        "同一数据内按末轮含噪 A 的双精度 MSE 最小值选择，精确同分取较小 r。旧 Q_A 以训练响应均值为基准，"
        "仅在 Q_A>0 且预测 SD≥0.0001 时记 pass_A。它不改变选择。无可评分者保留空缺。锁定所有子集后"
        "才计算 B，胜者缺分或结构退化均不递补。信号 R² 严格为正且结构符合条件即成功，低正分也保留。",
        _table(("组合", "口径", "不可评", "非正", "正分缺结构", "正分全选", "其余正分断路", "成功", "R²",
                "TPR", "FPR", "FP", "FN", "FDP", "路径稀疏 %"),
               ([_name(r), mode[r["mode"]], *(r[n + "_n"] for n in (
                   "unscorable", "nonpositive", "missing_structure", "full_open", "no_route", "success")),
                 *(fmt(r["success_" + n]) for n in ("r2", "tpr", "fpr", "fp", "fn", "fdp", "path_sparsity_pct"))]
                for r in metrics)),
        "前六项互斥，右侧指标只用成功记录。主表将数值失败、非正分、正分全选或断路归为失败。"
        "A 空缺时，若候选全部数值失败则计失败，其余为缺失。B 评价缺项和正分结构未知也计缺失。"
        "三类合计为计划分母。结构按每抽 V>τ 开启，500 抽 PIP>0.5 才入选。三层同时全部入选才算全选，"
        "没有一抽从输入到两隐藏层都有开启节点才算断路。隐藏路径稀疏率为 100×[1−mean(H₁H₂)/400]，"
        "先同抽相乘，排除输入和偏置。FPR 分母为 p−10，FDP 分母为 max(1, TP+FP)。",
        "## 同数据多启动与选择稳定性",
        _table(("组合", "数值失败", "成功次数 0 / 1 / 2 / 3 / 4 / 5 各有几份", "曾成功", "有成功却选失败",
                "有成功但结果缺失", "A 无候选", "A MSE 组内 SD", "B R² 组内 SD", "Jaccard"),
               ([_name(a), a["numeric_n"], " / ".join(str(a[f"data_{j}_success"]) for j in range(6)),
                 b["any_success_n"], b["missed_success_n"], b["unknown_with_success_n"], b["empty_A_n"],
                 *(fmt(mean(t[key] for t in tables["stability"] if _name(t) == _name(a)))
                   for key in ("mse_a_sd", "r2_sd", "jaccard"))] for a, b in zip(single, selected, strict=True))),
        "0 次成功可能包括缺失。[逐份数据](stability.csv)中两组空选的 Jaccard 约定为 1，"
        "仅从有效结构两两比较，再按数据等权。逐列频率及 PIP 波动见 inclusion.csv。"
        "单次和选中两种口径均保留原始失败信息。"])
    return md


def _contrasts(tables, pilot):
    paired = tables["paired"]
    md = ["## 同数据配对差",
          _table(("左减右", "口径", "共同 R² 对/份", "ΔR²", "95% 区间", "Δ成功率", "ΔFP", "ΔFN", "ΔFDP",
                  "Δ路径百分点", "Δ壁钟 s", "共同成功对/份", "共同成功 ΔR²"),
                 ([r["contrast"], "单次" if r["mode"] == "single" else "入选", f"{r['r2_n']}/{r['r2_n_data']}",
                   fmt(r["delta_r2"], sign=True), f"[{fmt(r['r2_lo'])}, {fmt(r['r2_hi'])}]",
                   *(fmt(r["delta_" + name], sign=True) for name in (
                       "success", "fp", "fn", "fdp", "path_sparsity_pct", "wall_s")),
                   f"{r['common_success']}/{r['common_success_data']}", fmt(s["delta_r2"], sign=True)]
                  for r, s in zip(paired[::2], paired[1::2], strict=True))),
          "单次按同一 (d,r) 先配对，再在每份数据内求均值。入选比较各方法在同一 d 的 A 胜者。"
          "扩展场景对照同 d 的 Smooth Full，相关强度及维数另列相邻差。平均差只用双方均有值的记录，"
          "共同成功只用两端均成功的交集。成功率按全部计划数，成本包括失败。"
          f"固定种子 {BOOT_SEED}，按 d 成组重抽 {BOOTSTRAPS:,} 次，取 2.5% 和 97.5% 分位数。"
          "小样本区间仅作探索，单份区间退化。详见[逐份差](paired_by_data.csv)及[各指标区间](paired.csv)。"]
    if not pilot:
        md.extend(["## 启动预算",
                   "每份数据枚举所有 31 个非空子集，各按同一 A 规则选一次。每个 k 先在 d 内等权，再对可用 d 等权。"
                   "缺项另计，严格均值、有效子集及数据份数见表。k=1 对应单次按数据等权的均值（metrics.csv 的 equal_ 列），"
                   "覆盖不齐时可能与单次可评记录合并均值不同。k=5 为主选择。若仅 A 缺失而 B 可评，"
                   "该单次仍保留 B，单元素选择留空。重叠子集不构成独立重复。未模拟 k>5。",
                   "![恢复、失败、缺失、选择、路径和成本随启动数变化](best_of_k.svg)",
                   "### 从四次到五次的配对增量",
                   _table(("组合", "份数", "ΔR²", "95% 区间", "Δ失败率", "ΔFP", "ΔFN", "ΔFDP", "Δ路径百分点", "Δ壁钟 s"),
                          ([_name(r), r["r2_n_data"], fmt(r["delta_r2"], sign=True),
                            f"[{fmt(r['r2_lo'])}, {fmt(r['r2_hi'])}]",
                            *(fmt(r["delta_" + name], sign=True) for name in (
                                "failure_rate", "fp", "fn", "fdp", "path_sparsity_pct", "wall_s"))]
                           for r in tables["k_gain"] if r["k"] == 5)),
                   "[全部子集](best_of_k.csv) · [逐份](k_by_data.csv) · [同预算汇总](k_summary.csv) · "
                   "[各相邻预算差及区间](k_gain.csv)"])
    return md


def _diagnostics(t, pilot):
    switch, end = (8, 16) if pilot else (225, 2000)
    high = lambda r: r["method"] == 4 and (r["scenario"] == SMOOTH or r["p"] > 200)
    init = list(groups(filter(high, t["initialization"]), "scenario").values())
    start = list(groups(t["sensitivity"], "scenario", "method").values())
    final = [r for r in t["trajectories"] if r["step"] == end]

    def avg(block, *keys):
        return [fmt(mean(r.get(k) for r in block)) for k in keys]

    def count(block, k):
        vals = [r[k] for r in block if r[k] is not None]
        return f"{sum(vals)}/{len(vals)}" if vals else "NA"

    md = [
        "## 初始化尺度与 KL",
        "Full 独立输入。期望项按固定 jitter=0.05 和截断后首层权重 SD 计算。实测列先按节点再按启动平均。"
        "Xμ 方差只含位置，抽样项按实际输入方差预测并独立列出实测，偏置按抽样方差计。"
        "首层解析 KL 代入各次实际位置。下限列分别给原始 log-SD≤−5、<−5 的比例。",
        _table(("p", "D", "n", "目标 SD", "实际 SD", "≤下限", "<下限", "Xμ 期望", "Xμ 实测",
                "抽样预测", "抽样实测", "偏置", "全开 SD", "自然 SD"),
               ([b[0]["p"], 21*b[0]["p"]+503, sum(r["observed"] for r in b),
                 *(fmt(mean(r.get(k) for r in b), 6) for k in ("init_target_sd", "w1_sd")),
                 *avg(b, "w1_sd_le_floor", "w1_sd_lt_floor", "init_jitter_var", "init_xmu_var",
                      "init_sampling_var", "init_sampling_var_mc", "init_bias_var", "forced_pre1_sd", "pre1_sd")]
                for b in init)),
        _table(("p", "首层 KL/n 期望", "代入解析", "MC", "全模型解析", "全模型 MC", "梯度 K/L", "余弦",
                "首层位置 K/L", "首层 log-SD K/L", "组内 SD(Xμ 方差)", "组内相关(Xμ 方差, R²)", "失败率"),
               ([b[0]["p"], *avg(b, "init_expected_kl1_per_n", "init_kl1_per_n", "init_kl1_mc_per_n",
                                  "init_kl_per_n", "kl_per_n", "grad_k_over_l", "grad_cos",
                                  "w1_loc_grad_k_over_l", "w1_logsd_grad_k_over_l"),
                 *avg([r for r in t["sensitivity_by_data"] if r["scenario"] == b[0]["scenario"]
                       and r["method"] == 4 and r["measure"] == "init_xmu_var"], "sd", "correlation_r2"),
                 fmt(mean(r["failure"] for r in t["runs"] if high(r) and r["p"] == b[0]["p"]))] for b in init)),
        "组内相关先在相同 d 内计算再取可用均值，常数序列留空。多启动也改变排列、MADE 和抽样，"
        "无法单独识别位置扰动的因果效应。KL 数值本身不能判定梯度主导。"
        "训练后只解释联合 KL。详见[首层及初始化](initialization.csv)、[逐次敏感性](sensitivity.csv)"
        "和[同数据对照](sensitivity_by_data.csv)。",
        "## 门控切换",
        f"稀疏行到第 {switch} 步使用全开似然。同一状态对照全开和自然读出。后续步数保留自然门。",
        _table(("组合", "步", "n", "全开 A MSE", "自然 A MSE", "自然训练 MSE", "联合有路率", "全开率",
                "输入门幅", "隐藏一", "隐藏二"),
               ([_name(r), r["step"], r["observed_n"],
                 *(fmt(r[k]) for k in ("forced_a_mse", "a_mse", "train_mse", "path_rate",
                                        "all_open_rate", "x_amp", "h1_amp", "h2_amp"))]
                for r in t["trajectories"] if r["method"] != 1 and
                r["step"] in (switch, switch + 1, 250, 300, end))),
        "## 优化、MLP 与 MADE",
        _table(("组合", "全开已非正", "同状态转非正", "末步失路", "末段 Δ训练 MSE", "ΔA MSE",
                "A 反向", "ΔELBO/n", "末段裁剪率", "相对更新", "非有限终止"),
               ([_name(b[0]), *(count(b, k) for k in ("already_nonpositive", "lost_at_switch", "lost_route")),
                 *avg(b, "late_change_train_mse", "late_change_a_mse"), count(b, "late_reversal_a_mse"),
                 *avg(b, "late_change_elbo_per_n"), fmt(last["clip_rate"]), fmt(last["relative_update"], 6),
                 sum(bool(r["numeric_failure"]) for r in b)] for b, last in zip(start, final, strict=True))),
        "前三列分母为相应可用启动。分别检查预热末步全开 A 响应 R²≤0、同一状态全开为正而自然非正、"
        "以及预热末步自然有路而末步无路。这些迹象可并存。末段使用最后三个检查点，Δ 为末减首，"
        "A 反向指两段 MSE 变化异号。裁剪率只用最后一个区间，相对更新取末次 Adam 实际更新。"
        "训练和 A 同降支持继续观察训练长度，反向或持续裁剪才提供步长疑点，单次反向不能证明震荡。",
        _table(("组合", "末步有路率", "训练 MSE", "A MSE", "ReLU 秩 1", "秩 2", "零响应 1", "零响应 2",
                "MADE 秩", "零响应", "边界活动", "饱和率", "MADE 梯度 K/L"),
               ([_name(r), *(fmt(r[k]) for k in ("path_rate", "train_mse", "a_mse", "relu1_rank",
                   "relu2_rank", "relu1_dead", "relu2_dead", "made_rank", "made_dead", "made_boundary_active",
                   "made_saturation", "made_grad_k_over_l"))] for r in final)),
        "若高频条件下门和有路率稳定而训练与 A 同时停滞，可讨论 MLP 宽深对照。"
        "零响应是给定输入上的激活现象，结构关闭由门判定。跨启动不对齐隐藏节点。"
        "固定宽度 64 的 MADE 要结合秩、饱和、边界活动、梯度与首层尺度比较，单个秩值不能判定容量瓶颈。"
        "当前无改变步长、训练时长、网络宽度或初始化的对照。",
        "诊断使用固定独立的 64 抽，单块，训练 4000 行及 A 的 1000 行。响应 R² 使用各自样本均值。"
        "更新前全局梯度及区间裁剪来自训练，状态指标在更新后采集，0 表示初始化。L 为负期望对数似然，"
        "K 为联合 KL。探针对未归一化目标求梯度，按 n 归一化报告目标值，零分母留空。"
        "中心化激活矩阵按奇异值平方的归一化熵取指数，常数矩阵记 0。MLP 行为训练样本并跨抽平均，"
        "MADE 行为抽样，饱和定义为截断后 log-scale 绝对值≥2.85。"
        "[逐次检查点](checkpoints.csv)和[分组轨迹](trajectories.csv)列出主要指标，"
        "完整分层、分角色梯度、门、尺度和 MADE 明细保存在原始档案各次 diagnostics.json。"]
    if t["proxies"]:
        proxy = []
        for (rho,), block in groups(t["proxies"], "rho").items():
            for title, use in (("所有结构", block), ("入选", [x for x in block if x["selected"]])):
                fp = [r for r in t["fp_distance"] if r["rho"] == rho and (title == "所有结构" or r["selected"])]
                proxy.append([rho, title, len(use), *avg(use, "pip", "left_pip", "right_pip", "strongest_pip",
                                                       "missed", "replaced"),
                              sum(r["fp"] for r in fp if r["distance"] == 1), sum(r["fp"] for r in fp)])
        md.extend(["## 邻列代理竞争",
                   _table(("ρ", "口径", "真列×启动", "真 PIP", "左", "右", "较强邻列", "漏真率", "漏真且选邻率",
                           "距离 1 的 FP", "总 FP"), proxy),
                   "按有效结构统计，每次十列。相关场景真列为从 10 起每隔 20 列至 190，Smooth 真列为前十列。"
                   "优先比较三档相关强度。漏真且选邻率以所有真列为分母，邻列取左右相邻两列。"
                   "近邻替代仍计 FP/FN。[逐真列及邻列](proxies.csv)与[距最近真列的 FP 分布](fp_distance.csv)。"])
    md.extend(["## 适用范围", "本批观测行和误差独立，相关性仅在同一行的输入变量之间。"
               "尚未评价同一受试者多次测量之间的依赖。纵向生物数据中的 Transformer 是后续研究方向。"])
    return md


def render(out, tables, pilot):
    md = _comparison(tables, pilot) + _contrasts(tables, pilot) + _diagnostics(tables, pilot)
    _write(out / "report.md", "\n\n".join(md))
    _write(out / "tables.tex", _tex(tables["metrics"], pilot))
    if not pilot:
        _write(out / "best_of_k.svg", _charts(tables["k_summary"]))
    memory = ["GPU 预检，仅作运行核验。" if pilot else
              "同数据五启动 550 次，110 组。按含噪 A 最小 MSE 锁定全部子集，信号 R² 用 B。"
              "以下按单次、五选一列成功/计划、失败、缺失、可评 R² 与实际分母。"]
    for a, b in zip(*[filter(lambda r, mode=m: r["mode"] == mode, tables["metrics"])
                      for m in ("single", "selected")], strict=True):
        memory.append(_name(a) + "，" + "，".join(
            f"{r['success_n']}/{r['planned_n']} 成功、{r['failure_n']} 失败、{r['missing_n']} 缺失、"
            f"R² {fmt(r['r2'])}（n={r['r2_n']}）" for r in (a, b)) + "。")
    for mode, label in (("single", "单次"), ("selected", "入选")):
        memory.append("Smooth " + label + "配对 ΔR²，" + "，".join(
            f"{r['contrast']} {fmt(r['delta_r2'], sign=True)} [{fmt(r['r2_lo'])}, {fmt(r['r2_hi'])}]"
            for r in tables["paired"] if r["sample"] == "all" and r["mode"] == mode
            and len(r["contrast"]) == 3) + "。区间按数据份成组重抽，仅作探索。")
    memory.append("Full 独立输入的首层实测 Xμ 方差、首层解析 KL/n 和同状态由正转非正的次数依次为 " +
                  "，".join(f"p={p} {fmt(mean(r.get('init_xmu_var') for r in rows))}、"
                           f"{fmt(mean(r.get('init_kl1_per_n') for r in rows))}、"
                           f"{sum(bool(r['lost_at_switch']) for r in rows)}"
                           for (p,), rows in groups((r for r in tables["sensitivity"] if r["method"] == 4
                           and not r["rho"] and r["omega"] == 1), "p").items()) + "。多项随机来源同时变化，不能归因于初始化。")
    _write(out / "memory.md", "\n\n".join(memory))
