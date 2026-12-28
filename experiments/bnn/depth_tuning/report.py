"""Chinese result narrative generated from the locked cohort summaries."""
from . import stats
from .design import HIGH, OSC


SCENE = {HIGH: "高维", OSC: "高频"}
ROLE = dict(reference="原 20×20", matched2="原 20×40", matched3="原 20×20×20",
            best2="两层调优", best3="三层调优", prefix2="两层长程前缀", prefix3="三层长程前缀",
            long2="两层长程", long3="三层长程", transfer_reference="原配方", transfer_winner="高维迁移")


def f(v, digits=3):
    return f"{v:.{digits}f}" if stats.finite(v) else "—"


def line(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def heading(title):
    cols = title.split()
    return [line(*cols), line("---", *(["---:"]*(len(cols)-1)))]


def recipe(config):
    c = config
    text = "×".join(map(str, c["hidden"])) + f'，W={c["warmup"]}，'
    text += {"fixed":"全程", "made":"MADE", "window":"窗口"}[c["policy"]] + f' {c["lr"]:g}'
    for k, null in (("made", 64), ("delta", 2.25), ("scale_clip", 3.), ("clip", 40000), ("jitter", .05)):
        if c[k] != null:
            text += f"，{k}={c[k]:.6g}"
    return text


def _effect(c):
    if c["r2_n_data"] < 2:
        return "可配对数据不足，无法判断"
    if c["r2_lo"] > 0:
        return "本次配对支持三层提高总体恢复"
    if c["r2_hi"] < 0:
        return "本次配对支持两层提高总体恢复"
    return "区间含零，无法分清两种深度的总体表现"


def _mechanism_counts(tables, nets):
    """Direction counts across matched recipes, never pooled as independent replications."""
    high = [r for r in tables["paired"] if r["cohort"] == "dev" and r["scenario"] == HIGH
            and r["mode"] == "single" and r["sample"] == "all"]
    jitter = [r for r in high if r["contrast"] == "jitter-default" and
              all(stats.finite(r["delta_"+k]) for k in ("init_w1_xmu_var","w_w1_xmu_var","r2"))]
    slow = [r for r in high if r["contrast"] == "local-base" and nets[r["left"]]["warmup"] == 225
            and all(stats.finite(r["delta_"+k]) for k in ("w_w1_flow_draw_sd","w_grad_l_l2","r2"))]
    text = []
    if jitter:
        reduced = [r for r in jitter if r["delta_init_w1_xmu_var"] < 0]
        at_switch = [r for r in reduced if r["delta_w_w1_xmu_var"] < 0]
        text.append(f'高维 {len(jitter)} 组固定 W 的配对中，缩放 jitter 后 {len(reduced)} 组的首层位置方差'
                    f'在初始化时较低，{len(at_switch)} 组到切换时仍较低，其中 '
                    f'{sum(r["delta_r2"] > 0 for r in at_switch)} 组单次平均信号 R² 较高。')
    if slow:
        smaller = [r for r in slow if r["delta_w_w1_flow_draw_sd"] < 0]
        stronger = [r for r in smaller if r["delta_w_grad_l_l2"] > 0]
        text.append(f'W=225 的 {len(slow)} 组同网络配对中，单独减慢 MADE 后 {len(smaller)} 组切换时流后 SD'
                    f' 较小，其中 {len(stronger)} 组似然梯度范数较大，两项同时出现且单次平均信号 R² '
                    f'更高的有 {sum(r["delta_r2"] > 0 for r in stronger)} 组。')
    return text


def _paired_text(tables):
    rows = tables["paired"]
    out = []
    for row in rows:
        if row["cohort"] != "confirm" or row["mode"] != "best5" or row["sample"] != "all":
            continue
        x, y = row["contrast"].split("-")
        both = next(t for t in rows if t["contrast"] == row["contrast"] and t["cohort"] == "confirm"
                    and t["scenario"] == row["scenario"] and t["mode"] == "best5"
                    and t["sample"] == "both_success")
        label = SCENE[row["scenario"]] + "，" + ROLE[x]+" 减 "+ROLE[y]
        delta = (f'ΔR² {f(row["delta_r2"],4)} [{f(row["r2_lo"],4)}, {f(row["r2_hi"],4)}]'
                 f'（{row["r2_n_data"]}/{row["data_n"]} 份）')
        if row["contrast"] in ("matched3-matched2", "best3-best2"):
            single = next(t for t in rows if t["contrast"] == row["contrast"] and t["cohort"] == "confirm"
                          and t["scenario"] == row["scenario"] and t["mode"] == "single"
                          and t["sample"] == "all")
            out.append(f'- **{label}**。{delta}，{_effect(row)}。单次和五选一成功率差分别为 '
                       f'{f(single["delta_success"])}、{f(row["delta_success"])}。五选一共同成功 '
                       f'{row["common_success_data"]}/{row["data_n"]} 份，组内 ΔR² {f(both["delta_r2"],4)}。'
                       f'平均 FP 差 {f(row["delta_fp"],2)}，后六列召回差 {f(row["delta_recall6"])}。')
        elif x in ("long2", "long3") and y != "long2":
            out.append(f'- {label}。{delta}，五次累计尝试增加 {f(row["delta_attempt_s"],1)} 秒。')
    return out


def _confirmation(refs, metrics):
    out = heading("配置 端点 单次成功 单次R² 五选一成功 至少成功 A错过 未知 B可评 五选一R² 成功R² 5次总秒")
    for ref in refs:
        single, selected = [metrics[(*stats.key(ref, stats.DESIGN), mode)] for mode in ("single", "best5")]
        out.append(line(ROLE[ref["label"]], ref["endpoint"],
                        f'{single["success_n"]}/{single["planned_n"]}', f(single["r2"],4),
                        f'{selected["success_n"]}/{selected["planned_n"]}', selected["any_success_n"],
                        selected["missed_success_n"], selected["unknown_with_success_n"],
                        selected["r2_n_obs"], f(selected["r2"],4), f(selected["success_r2"],4),
                        f(selected["attempt_s"],1)))
    out += ["", *heading("五选一 TPR FPR FP FN FDP 前四 后六 有路率 平均路径 路径稀疏% 连接数")]
    for ref in refs:
        m = metrics[(*stats.key(ref, stats.DESIGN), "best5")]
        out.append(line(ROLE[ref["label"]], *(f(m[k], d) for k, d in (
            ("tpr",3), ("fpr",4), ("fp",2), ("fn",2), ("fdp",3), ("recall4",3),
            ("recall6",3), ("path_rate",3), ("path_mean",1), ("path_sparsity_pct",2),
            ("edges_pruned_mean",1)))))
    out += [""]
    for ref in refs:
        if ref["label"].startswith(("best", "long", "transfer_winner")):
            out.append(f'- {ROLE[ref["label"]]}用 {recipe(ref["config"])}，编号 `{ref["config_id"]}`。')
    return out


def _development(plan, tables, nets):
    out = ["## 开发数据与长度", "",
           "以下排序只用开发 A。三份数据各五次，均值含负分。表中候选数按实际物理配置去重。"
           "Q 用训练响应均值作基准，轨迹中的响应 R² 分别用训练或 A 自身的均值。",
           "", *heading("场景 深度 阶段 候选数 首名 覆盖 有效胜者 平均Q 有效启动")]
    labels = dict(s1="初筛", s2a="预热与门控", common="全部2000步", long="长端点")
    for r in plan.get("ranking", ()):
        if r["rank"] != 1 or r["scope"] not in labels:
            continue
        out.append(line(SCENE[r["scenario"]], r["depth"], labels[r["scope"]], r["candidates"],
                        r["config_id"] if r["coverage"] else "不可评",
                        f'{r["coverage"]}/{r["data_n"]}', f'{r["valid_winners"]}/{r["data_n"]}',
                        f(r["mean_q_a"],4), f'{r["valid_starts"]}/{r["planned"]}'))
    out += ["", "候选数随深度而异。调优差只描述给定搜索范围内的表现。"
            "长程与自身前缀比较可检查延长的增量，长程与共同预算首名可能同时改变配方。"
            "候选及三点训练和 A 的 MSE、晋级及跳过原因见 [开发记录](decisions.json)。"]
    for r in plan.get("blocked", ()):
        out.append(f'- {SCENE[r["scenario"]]} {r["depth"]} 层 {r["scope"]} 无可评分配置，未按 B 递补。')
    dev = [r for r in tables["paired"] if r["cohort"] == "dev" and r["sample"] == "all"]
    for scene in SCENE:
        cells = [r for r in dev if r["mode"] == "best5" and r["scenario"] == scene
                 and r["contrast"] == "matched3-matched2" and stats.finite(r["delta_r2"])]
        if cells:
            out.append(f'- {SCENE[scene]}按同一配方比较 20×20×20 与 20×40，'
                       f'{len(cells)} 组可评，三层五选一平均 R² 较高的有 '
                       f'{sum(r["delta_r2"]>0 for r in cells)} 组。这些比较共用三份开发数据。')
    out += ["", "### 高维的首层和切换", "",
            "每行先在固定 W、同一数据和启动上作差，再按数据等权。jitter 行比较缩放与原扰动。"
            "MADE 行比较初筛匹配网络在 W=225 时的单独降速与原速。表中 W 和 W+75 为自然读出，"
            "梯度对应当步训练目标。流后 SD 是逐坐标跨抽 SD 的均值。ΔL 是负期望对数似然梯度范数之差。",
            "", *heading("网络 差值 W Δ位置方差₀ Δ位置方差W Δ流后SD_W ΔL_W Δ流后SD_+75 ΔL_+75 Δ有路率_+75 ΔA响应R²_500 ΔB信号R²")]
    for r in sorted(dev, key=lambda t: (t["contrast"], nets[t["left"]]["hidden"],
                                        nets[t["left"]]["warmup"], nets[t["left"]]["lr"])):
        if r["scenario"] != HIGH or r["mode"] != "single":
            continue
        net = nets[r["left"]]
        if r["contrast"] == "jitter-default":
            text = "jitter"
        elif r["contrast"] == "local-base" and net["warmup"] == 225 and net["hidden"] in ("20x40","20x20x20"):
            text = f'MADE {net["lr"]:g}'
        else:
            continue
        out.append(line(net["hidden"], text, net["warmup"],
                        *(f(r["delta_"+k]) for k in ("init_w1_xmu_var", "w_w1_xmu_var", "w_w1_flow_draw_sd",
                                                     "w_grad_l_l2", "post_w1_flow_draw_sd", "post_grad_l_l2",
                                                     "post_path_rate", "s500_a_r2", "r2"))))
    out += ["", *_mechanism_counts(tables, nets), "", "方向计数限于能配对的开发配方，不能当成独立重复。"
            "各层与角色的 shift、log-scale、logdet、饱和和梯度留在 MSI 逐次档案。"
            "饱和按 |log-scale| ≥ 0.95c 计算。全程降速、局部降速、单因素对照和同总步数的配对量见"
            " [paired.csv](paired.csv)。仅凭 KL 与似然的梯度比无法判断两项变化的来源。"]
    return out


def _mechanism(tables, refs, metrics):
    out = ["## 独立确认中的失效类型", "",
           "下表按单次启动事后分层。关门指失败且所有隐藏层均无 PIP 入选。其余失败单列有路次数和"
           "验证减训练的 MSE 差。未取得结构的启动另列。差距来自末步独立 64 抽诊断，通路和变量来自正式 500 抽。",
           "", *heading("场景 配置 成功 关门 其余失败 结构未知 其余有路 其余输入 其余FP 其余FN 其余误差差距")]
    by = {stats.key(r, (*stats.DESIGN, "stratum")):r for r in tables["failure_types"] if r["mode"] == "single"}
    for ref in refs:
        s, h, o, u = [by[(*stats.key(ref, stats.DESIGN), k)] for k in
                      ("success","hidden_off","other_failure","unknown_structure")]
        out.append(line(SCENE[ref["scenario"]], ROLE[ref["label"]], s["n"], h["n"], o["n"],
                        u["n"], o["connected_n"], f(o["n_x"],1), f(o["fp"],1), f(o["fn"],1), f(o["end_gap"])))
    out += ["", "### 高频后六列", "",
            "按五选一统计每对两列都入选的比例。β 为 B 平均预测分别对乘总体校准系数的正弦项作含截距单变量回归的斜率。"
            "没有联合调整其余分量，PIP 入选和斜率均不能证明已学会该交互。",
            "", *heading("配置 5与6 7与8 9与10 β56 β78 β910 后六召回")]
    osc = [r for r in refs if r["scenario"] == OSC]
    for ref in osc:
        m = metrics[(*stats.key(ref, stats.DESIGN), "best5")]
        out.append(line(ROLE[ref["label"]], *(f(m[k]) for k in ("both_5_6","both_7_8","both_9_10",
                                                                "beta_5_6","beta_7_8","beta_9_10","recall6"))))
    osc_by_label = {r["label"]:stats.key(r, stats.DESIGN) for r in osc}
    for label in ("best2", "best3"):
        if label not in osc_by_label or "reference" not in osc_by_label:
            continue
        x, y = osc_by_label[label], osc_by_label["reference"]
        dh = by[(*x, "hidden_off")]["n"] - by[(*y, "hidden_off")]["n"]
        dc = by[(*x, "other_failure")]["connected_n"] - by[(*y, "other_failure")]["connected_n"]
        rx, ry = (metrics[(*k, "best5")]["recall6"] for k in (x, y))
        dr = rx-ry if stats.finite(rx) and stats.finite(ry) else None
        out.append(f'\n{ROLE[label]}相对原 20×20，关门失败变化 {dh:+d} 次，其余有路失败变化 {dc:+d} 次，'
                   f'五选一后六列召回差 {f(dr)}。'
                   + ("两类计数均减少。" if dh < 0 and dc < 0 else "两类计数未同时减少。"))
    out += ["", "有路失败还需结合训练与验证差距判断是否过拟合。"
            "近常数、空输入、隐藏层全空或部分空、有路率不足 10% 的交叉计数见 [flags.csv](flags.csv)。"
            "这些诊断不改变成功判据。"]
    return out


def _switch(tables, refs):
    blocks = stats.groups(tables["runs"], *stats.DESIGN)
    out = ["### 独立确认中的第三层", "",
           "单次启动均值。W 为末次强制开门后同状态自然读出，后两时点使用同一固定探针。"
           "无响应率指该抽该节点对所有训练行 ReLU 均为零。", "",
           *heading("场景 配置 W有路率 W+75有路率 末步有路率 W至末步断路 末步第三层入选数 末步第三层无响应率")]
    for ref in refs:
        if len(ref["config"]["hidden"]) != 3:
            continue
        runs = blocks[stats.key(ref, stats.DESIGN)]
        out.append(line(SCENE[ref["scenario"]], ROLE[ref["label"]],
                        *(f(stats.mean(t[k] for t in runs)) for k in (
                            "w_path_rate", "post_path_rate", "end_path_rate", "lost_after_w",
                            "end_h3_pip_count", "end_relu3_dead"))))
    out += ["", "上述路径来自固定 64 抽。正式末轮结构来自独立 500 抽。关门与 ReLU 无响应分别计数，"
            "按最终成败分层回看轨迹只能提供机制线索。"]
    return out


def render(out, tables, plans, summary):
    plan = stats.latest(plans)
    refs = plan.get("frozen", [])
    confirm = [r for r in refs if r["cohort"] == "confirm"]
    metrics = {stats.key(r, (*stats.DESIGN, "mode")):r for r in tables["metrics"]}
    nets = {t["config_id"]:t for t in tables["runs"]}
    pairs = _paired_text(tables)
    lines = ["# DSS-LVR BNN · 深度、学习率与门控切换", "", "## 独立确认", "",
             "按各配置末步含噪 A 的最小 MSE 在同一数据内选一次。B 信号 R² 保留所有可评分负值，"
             "成功均值仅指选中的成功者。A 错过指组内有成功者却选中已知失败者，无法判断的另列。"
             "五次总秒含诊断、读出、重放和已记录的中断尝试。", ""]
    for scene, title in SCENE.items():
        rows = [t for t in confirm if t["scenario"] == scene]
        if rows:
            lines += ["### "+title, "", *_confirmation(rows, metrics), ""]
    lines += ["### 两种深度的比较", "",
              "原配方 20×40 和 20×20×20 的潜维数只差 20，隐藏路径上限分别为 800 和 8,000。"
              "这一对还改变了宽度分配。调优对照允许各深度分别选型。相同物理配置和端点复用同一组训练。"
              "下列差值以数据份为单位，95% 区间来自 10,000 次成组重抽，只作探索。", "", *pairs, "",
              "[逐份入选](best5.csv)和[逐份差](paired_by_data.csv)保留每个数据种子。"
              "[配对汇总](paired.csv)同时给出同启动比较和共同成功子集覆盖，"
              "缺失时只比较双方可评的配对。各自成功均值可能来自不同数据。", "",
              *_mechanism(tables, confirm, metrics), "", *_switch(tables, confirm), "",
              *_development(plan, tables, nets), "", "## p=4000 规模检查", ""]
    transfer = [t for t in refs if t["cohort"] == "transfer"]
    if transfer:
        lines += ["两份数据只检查迁移，不再选型。", "", *_confirmation(transfer, metrics), ""]
    short = [t for t in tables["runs"] if t["cohort"] == "short"]
    if short:
        lines += ["独立一份数据的 300 步短探针。每个 W 五个启动，只报告诊断。", "",
                  *heading("W 全开训练R²_W 自然训练R²_W 自然A响应R²_W 有路率_W 有路率_W+75 有路率_300")]
        for (w,), group in sorted(stats.groups(short, "warmup").items()):
            lines.append(line(w, *(f(stats.mean(t[k] for t in group)) for k in (
                "w_forced_train_r2","w_train_r2","w_a_r2","w_path_rate","post_path_rate","end_path_rate"))))
    lines += ["", "## 计算成本与复核", "",
              "阶段行按新增工作记账，延长轨迹共享同一个启动。逐端点表另给从零开始至该端点的累计秒，"
              "不要跨端点重复求和。尝试秒已含重放，另加此前中断的最后心跳用时。", "",
              *heading("阶段 计划 唯一键 复用 续训 训练秒 诊断秒 读出秒 重放秒 尝试秒")]
    for rec in tables["costs"]:
        if rec["stage"] != "final":
            lines.append(line(rec["stage"], rec.get("logical","—"), rec["actual"], rec.get("reused","—"),
                              rec["extended"], *(f(rec[k],1) for k in (
                                  "train_s","diag_s","score_s","replay_s","attempt_s"))))
    lines += ["", "成功要求训练完整且可评分，B 信号 R² 正，结构有效，PIP 严格大于 0.5 的入选集未全开，"
              "且至少一抽从输入到输出有路。隐藏路径在同一抽内先乘各层开启数再平均，不含输入和偏置。"
              "连接数按相邻两端均保留的边统计，另列只按源门计的出边数。压缩比例不能单独说明恢复改善。", "",
              "- [逐次指标](runs.csv)和[汇总与分母](metrics.csv)包含分层保留比例、连接数和耗时。"
              "[阶段成本](costs.csv)和[诊断分层](failure_types.csv)保留失败消耗与类别。",
              "- [逐列 PIP](inclusion.csv.gz)每行按输入、各隐藏层顺序用空格分隔。"
              "[同数据稳定性](stability.csv)按输入入选集比较，两个空集的 Jaccard 记 1。",
              "- [初始化](initialization.csv)、[检查点](checkpoints.csv.gz)和[轨迹](trajectories.csv.gz)"
              "按绝对及相对 W 的步数对齐。轨迹含各指标的可用数、均值、中位数及第 10 百分位。",
              "- [确认启动预算](k_summary.csv)按每数据份等权，先枚举 31 个非空子集。"
              "这些子集共享训练，不能作为独立重复。", ""]
    (out/"report.md").write_text("\n".join(lines), encoding="utf8", newline="\n")
    run_id = summary["run_id"]
    memory = [f'[深度与门控切换报告](../results/bnn/depth_tuning/{run_id}/report.md) · '
              f'批次 `{run_id}`，源码摘要 `{summary["revision"]}`。'
              f'含短探针 {len(short)} 条在内共 {summary["trajectories"]} 条轨迹，'
              f'{summary["runs"]} 个端点记录，数值异常 {summary["numeric_failures"]} 个端点。', "",
              *pairs, ""]
    for ref in confirm:
        if ref["label"] not in ("reference", "best2", "best3"):
            continue
        s, b = [metrics[(*stats.key(ref, stats.DESIGN), m)] for m in ("single", "best5")]
        hist = [r for r in tables["failure_types"] if r["mode"] == "single"
                and stats.key(r,stats.DESIGN) == stats.key(ref,stats.DESIGN)]
        off = next(r for r in hist if r["stratum"] == "hidden_off")
        other = next(r for r in hist if r["stratum"] == "other_failure")
        memory.append(f'- {SCENE[ref["scenario"]]} {ROLE[ref["label"]]}，成功 {s["success_n"]}/{s["planned_n"]}，'
                      f'关门失败 {off["n"]}，其余有路失败 {other["connected_n"]}。'
                      f'五选一成功 {b["success_n"]}/{b["planned_n"]}，全体可评 R² {f(b["r2"],4)}，'
                      f'成功 R² {f(b["success_r2"],4)}，后六列召回 {f(b["recall6"])}。')
    memory += ["", *_mechanism_counts(tables, nets), "", "开发三份数据用于选型。确认按数据份配对，仅作探索。"
               "增宽与加深、训练状态与门控的影响仍需区分。未同步 GitHub。", ""]
    (out/"memory.md").write_text("\n".join(memory), encoding="utf8", newline="\n")


