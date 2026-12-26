"""Narrative derived from frozen results; all recommendations require new data."""
from statistics import median
from .selection import average, finite

PATTERN = {"Late gains": "后期仍有增长", "Plateau": "部分恢复后平缓",
           "Decline": "早期提升后回落", "Disconnected": "末轮抽样全部断路"}


def fmt(value, digits=3, signed=False):
    return (format(value, ("+" if signed else "")+f".{digits}f").replace("-", "−")
            if finite(value) else "—")


def arch(c):
    return "MLP "+"×".join(map(str, c["mlp"]))+f" · MADE {c['made']}×{c['made']}"


def recipe(c):
    return arch(c)+f"，G={c['G']:g}，预热 {c['warmup']} 步，学习率 {c['lr']:g}"


def table(head, rows):
    def line(row):
        return "| "+" | ".join(map(str, row))+" |"
    return "\n".join([line(head), line(["---"]+["---:"]*(len(head)-1)), *(line(r) for r in rows)])


def examples(rows):
    """Display rules for A trajectories. They do not touch B or the final selector."""
    candidates = {label:[] for label in PATTERN}
    for r in rows:
        points = {p["step"]:p for p in r["trajectory"]}
        if 2000 not in points:
            continue
        if points[2000].get("no_path")==1:
            candidates["Disconnected"].append((sum(p.get("no_path")==1 for p in points.values()), r))
        q = {s:p["q_a"] for s,p in points.items() if finite(p.get("q_a"))}
        if not {1000,1500,1750,2000} <= set(q):
            continue
        end = q[2000]
        late = [q[s] for s in (1000,1500,1750,2000)]
        peak = max(v for s,v in q.items() if s<2000)
        if end<.4 and end-q[1500]>=.03:
            candidates["Late gains"].append((end-q[1500],r))
        if .05<=end<.4 and max(late)-min(late)<=.025:
            candidates["Plateau"].append((end,r))
        if peak>=.05 and peak-end>=.08:
            candidates["Decline"].append((peak-end,r))
    samples = {}
    for label, pairs in candidates.items():
        if pairs:
            samples[label] = min(pairs, key=lambda pair:(-pair[0], pair[1]["key"]))[1]
    return samples


def _selection(choice, index):
    r = index[choice["method"]]
    flag = "。覆盖不足三份，证据有限" if r["coverage"]<3 and "证据有限" not in choice["reason"] else ""
    return (f"{choice['label']}选用 {recipe(r)}。成功 {r['n']}/20，覆盖 {r['coverage']}/5，"
            f"成功训练 R² 均值 {fmt(r['success_r2'])}，Best-of-4 均值 {fmt(r['best_r2'])}，"
            f"中位数 {fmt(r['best_median'])}。{choice['reason']}{flag}。")


def _describe_decision(decision, index):
    descriptions = [_selection(c,index) for c in decision["selected"]]
    descriptions += [problem+"。" for problem in decision["blocked"]]
    return "\n\n".join(descriptions)


def _recommend(decisions, data):
    candidate = decisions["s3"]["overall"]
    if candidate is None:
        return "第三阶段没有可评分的候选，无法推荐独立确认配方。此前各阶段的观察保留在下表。"
    winner = data[candidate["method"]]
    line = _selection(candidate, data)
    line += (f" 对应平均误选 {fmt(winner['best_fp'],2)}、漏选 {fmt(winner['best_fn'],2)}，"
             f"隐藏层合计开启 {fmt(winner['best_hidden_open'],2)} 个，"
             f"路径密度 {fmt(winner['best_path_density'],5)}。")
    anchor = next(r for r in data.values() if r["mlp"]==[20,20] and r["made"]==128
                  and r["G"]==5 and r["lr"]==.0003 and r["warmup"]==200)
    if anchor["method"]==winner["method"]:
        return line+" 该配置恰为上一批锁定的 SmoothStep 训练设置。"
    def scores(v):
        return {r["seed"]:r["r2"] for r in v["best_by_seed"]}
    a, b = scores(winner), scores(anchor)
    overlap = sorted(a.keys() & b.keys())
    diff = average(a[i]-b[i] if finite(a[i]) and finite(b[i]) else None for i in overlap)
    return (line+f" 与上一批锁定配置（{recipe(anchor)}）在本批共同覆盖 {len(overlap)}/5 份数据，"
            f"Best-of-4 平均配对差为 {fmt(diff, signed=True)}。")


def _grid(rows):
    return table(["MLP 与 MADE", "G", "预热", "学习率", "成功", "覆盖", "成功均值",
                  "择优均值", "择优中位", "FN", "FP", "开启总数", "训练秒"],
                 [(arch(r), f"{r['G']:g}", r["warmup"], f"{r['lr']:g}", f"{r['n']}/20",
                   f"{r['coverage']}/5", fmt(r["success_r2"]), fmt(r["best_r2"]), fmt(r["best_median"]),
                   fmt(r["best_fn"],2), fmt(r["best_fp"],2), fmt(r["best_hidden_open"],2),
                   fmt(r["train_s"],1)) for r in rows])


def _paired_leads(decisions, pairs):
    """Rescore both model depths and changes from the original settings on common data."""
    lookup = {(r["method"],r["reference"]):r for r in pairs}
    rows = []

    def contrast(label, left, right):
        a, b = left["method"], right["method"]
        if a == b:
            return
        sign = 1 if (a,b) in lookup else -1
        r = lookup[a,b] if sign==1 else lookup[b,a]
        fields = ("r2", "fn", "fp", "last6_recall", "hidden_open", "path_density")
        def signed(k):
            x = r["delta_"+k]
            return fmt(sign*x, 5 if k=="path_density" else 3, signed=True) if finite(x) else "—"
        rows.append([label, f"{r['common_n']}/5", *(signed(k) for k in fields)])

    for stage, title in (("s1","第一阶段"), ("s3","第三阶段")):
        leads = decisions[stage]["selected"]
        if len(leads)==2:
            contrast(title+"三层减两层", leads[1], leads[0])
    for lead in decisions["s3"]["selected"]:
        depth = len(lead["config"]["mlp"])
        baseline = next(r for r in decisions["s1"]["selected"] if len(r["config"]["mlp"])==depth)
        contrast(f"{depth} 层第三阶段减第一阶段", lead, baseline)
    if not rows:
        return "没有可作配对比较的不同入选配置。"
    return table(["入选配置的变化", "共同覆盖", "ΔR²", "ΔFN", "ΔFP", "Δ后六列召回",
                  "Δ开启数", "Δ路径密度"], rows)


def _by_data(choices, best):
    lines = []
    for choice in choices:
        for r in best:
            if r["method"]!=choice["method"]:
                continue
            lines.append([choice["label"], r["seed"], f"{r['successful_repeats']}/4",
                          r["rep"] or "—", fmt(r["q_a"]), fmt(r["r2"]), fmt(r["fn"],0),
                          fmt(r["fp"],0), fmt(r["first4_recall"]), fmt(r["last6_recall"]),
                          fmt(r["hidden_open"],2)])
    if not lines:
        return ""
    return table(["第三阶段入选配置", "数据种子", "成功", "重复编号", "A 上 Q", "R²", "FN", "FP",
                  "前四列召回", "后六列召回", "隐藏层开启数"], lines)


def _contrast(rows):
    labels = {"lr":"更低学习率相对 0.0003", "lr_high":"0.0004 相对 0.0003",
              "warmup":"更长预热相对 200 步", "clipping":"备选 G 相对 G=5",
              "clipping_x_lr":"备选 G 与 G=5 的学习率效应之差"}
    cells = []
    for label, text in labels.items():
        sub = [r for r in rows if r["contrast"] == ("lr" if label=="lr_high" else label)]
        if label in ("lr","lr_high"):
            sub = [r for r in sub if (r["lr"]>.0003)==(label=="lr_high")]
        scores = [r["delta_r2"] for r in sub if r["common_n"]>=3 and finite(r["delta_r2"])]
        cells.append((text, f"{len(scores)}/{len(sub)}", sum(v>0 for v in scores),
                      fmt(median(scores) if scores else None,signed=True),
                      fmt(min(scores,default=None),signed=True), fmt(max(scores,default=None),signed=True)))
    return table(["同一网络内的配对差", "共同覆盖 ≥3 的可评分对比 / 全部",
                  "正差个数", "差值中位数", "最小", "最大"], cells)


def _hidden(rows):
    def node(r, i):
        x, fraction = r[f"best_h{i}"], r[f"best_h{i}_rate"]
        return f"{x:.2f} / {100*fraction:.1f}%" if finite(x) and finite(fraction) else "—"
    return table(["MLP 与 MADE", "G", "覆盖", "R²", "第一层个数 / 比例", "第二层", "第三层",
                  "参数密度", "边密度", "路径密度", "断路比例"],
                 [(arch(r), f"{r['G']:g}", f"{r['coverage']}/5", fmt(r["best_r2"]), node(r,1),node(r,2),node(r,3),
                   *(fmt(r["best_"+k],5) for k in ("dparam","network_density","path_density","no_path")))
                  for r in rows])


def _clipping(rows):
    return table(["MLP 与 MADE", "G", "成功", "覆盖", "R²", "预热范数中位",
                  "自然门范数中位", "预热裁剪率", "自然门裁剪率", "尺度边界占比"],
                 [(arch(r), f"{r['G']:g}", f"{r['n']}/20", f"{r['coverage']}/5", fmt(r["best_r2"]),
                   fmt(r["warm_grad_norm_q50"],1), fmt(r["natural_grad_norm_q50"],1),
                   fmt(r["warm_clip_rate"]), fmt(r["natural_clip_rate"]), fmt(r["bound_fraction"]))
                  for r in rows])


def create(tables, decisions, samples, out):
    runs, summary = tables["runs"], tables["summary"]
    index = {r["method"]:r for r in summary}
    ranked = {r["method"]:r for r in decisions["s3"]["ranking"]}
    full = {k:dict(index[k],best_by_seed=v["best_by_seed"]) for k,v in ranked.items()}
    for v in decisions["s1"]["ranking"]:
        full.setdefault(v["method"],dict(index[v["method"]],best_by_seed=v["best_by_seed"]))
    lead = _recommend(decisions, full)
    sample_text = "\n\n".join(
        f"- {PATTERN[name]}（{name}）取 {recipe(samples[name])}，数据种子 {samples[name]['seed']}，"
        f"第 {samples[name]['rep']} 次训练。" for name in samples)
    not_seen = [label for name,label in PATTERN.items() if name not in samples]
    if not_seen:
        sample_text += "\n\n未找到符合以下描述的完整示例。" + "、".join(not_seen)+"。"
    n_success = sum(r["success"] for r in runs)
    n_error = sum(bool(r.get("b_error")) for r in runs)
    low = [r for r in summary if 0<r["coverage"]<3 and finite(r["best_r2"])]
    limited = ""
    if low:
        r = max(low, key=lambda x:x["best_r2"])
        limited = (f"低覆盖的 {len(low)} 种可评分配置中，{recipe(r)} 的 Best-of-4 均值最高，"
                   f"为 {fmt(r['best_r2'])}，仅覆盖 {r['coverage']}/5 份数据。")
    elapsed = [r["train_s"] for r in runs if finite(r.get("train_s"))]
    peak = max((r["peak_gpu_mb"] for r in runs if finite(r.get("peak_gpu_mb"))),default=None)
    mib = sum(p.stat().st_size for p in out.iterdir() if p.is_file()
              and p.suffix in (".csv", ".png")) / 2**20
    notes = (f"本次 {len(summary)} 种配置、{len(runs)} 次去重拟合。"
             f"A 成功 {n_success} 次，未成功 {len(runs)-n_success} 次，B 评分异常 {n_error} 次。"
             f"可计时的 {len(elapsed)} 次合计 {sum(elapsed)/3600:.2f} 个单卡训练小时，"
             f"记录的显存分配峰值 {fmt(peak,0)} MiB。"
             f"当前 CSV 与图合计 {mib:.2f} MiB。")
    report = f"""# DSS-LVR BNN 正弦交互开发精调

## 后续独立确认的候选

{lead}

只有五份共同开发数据，B 分数已经用于配置比较。最高分受重复选优和覆盖差异影响，后续需要在新数据上独立确认。若没有足够共同覆盖，不推断两个候选的优劣。{limited}

## 数据与评价

200 个输入独立服从区间 [−2.5, 2.5] 上的均匀分布。前 10 列两两成组，取组内和的正弦，再加上第 1 和 3 列之和的正弦及前两组的标准化乘积项。信号总体标准差 1.5，高斯噪声方差 1。每份 4,000 行训练，1,000 行独立含噪验证 A，1,000 行原留出信号 B。每个配置在每份数据上独立启动四次。

单通道边界 MADE 使用两层同宽条件网络，六层联合仿射 IAF 按角色循环。SmoothStep 宽 2.25，输入及全部隐藏层分别共享一个阈值。全批 Adam 固定 2,000 步，每步 256 抽，预热只在似然中全开门，保留 Adam 状态、原先验与完整 KL。末轮使用 500 个联合抽样。训练、参数、抽样和 A 预测均须有限，预测跨行标准差至少为 0.0001，且 A 的 SSE 严格低于以训练响应均值预测的 SSE。

表中“择优”指 Best-of-4。每份数据在成功重复中取 A 上 Q = 1 − SSE / 基准 SSE 最高者，同分取较小重复编号。随后计算该次 B 信号 R²，按有成功的数据集等权平均，保留负分。成功均值则按全部成功重复等权。两者使用不同的重复和数据权重，差值不能直接解释为多次启动的因果收益。择优后的 FN、FP、隐藏层开启数和密度均使用相同入选重复。模型成功与选择质量分开统计。若 A 入选的重复出现 B 异常，保留其结构结果并将相关 R² 均值标为缺失。无可用估计时显示“—”。

先考虑覆盖至少三份数据的配置，按未舍入择优均值排序。同分比较并列者共同覆盖数据的择优均值，无交集跳过。再依次考虑较少 FN、较少 FP、较少隐藏节点开启数、较低平均训练秒及固定顺序。分支覆盖不足时先比较正覆盖数，再按相同顺序选择。覆盖规则仅用于本次调度。第一阶段各容量先取两个 G 中较好的有效结果，第二阶段保留固定 G=5 及非基准备选，第三阶段比较不同学习率与预热，不按成功次数加分。

## 联合容量与隐藏结构

{_describe_decision(decisions["s1"], index)}

![两档 G 下的容量比较](capacity.png)

{_hidden([r for r in summary if r["stage"]=="s1"])}

每层开启数先按后验抽样平均，比例除以该层初始宽度。结构事件为 V 大于对应阈值，PIP 严格大于 0.5 才入选。参数密度按入选节点计层间可用边，边密度先逐抽计算再平均，分母使用实际架构并排除偏置。路径密度逐抽计算输入和各隐藏层开启比例之积。节点开启仍可能没有完整路径，存在完整路径也不能保证预测函数实际依赖该变量。

## 梯度裁剪

{_describe_decision(decisions["s2"], index)}

![梯度裁剪与恢复、覆盖](clipping.png)

{_clipping([index[k] for k in decisions_order(decisions, "s2")])}

前向尺度上限固定为 c=3。反向 G 控制累计完 256 抽后的裁剪前全局梯度范数，80,076 是沿用上一轮参考值的固定档位。本表的阶段梯度统计先逐次计算，再对可记录的训练取均值。尺度边界占比按 IAF 对数尺度绝对值至少达到 0.95 × 3 统计。各分位数、尺度边界比例及其可用分母见 [配置表](summary.csv)。

## 学习率、预热和裁剪

{_describe_decision(decisions["s3"], index)}

![学习率与预热组合](rates.png)

{_contrast(tables["contrasts"])}

每项差异在其共同覆盖数据上比较择优 R²。交互项在同一容量与预热下，计算相对学习率 0.0003 的变化，再用备选 G 的变化减去 G=5 的变化，取四组共同覆盖。各对比共享数据，正差个数和范围仅用于描述。条件覆盖不同，避免将零散高分解释为稳定提升。详见[匹配对比](contrasts.csv)。

## 恢复与变量选择

{_by_data(decisions["s3"]["selected"], tables["best_of_4"])}

{_paired_leads(decisions, tables["paired"])}

每个差值都取两配置在共同覆盖数据上的 Best-of-4 结果相减后平均。FN 表示漏选变量数，FP 表示误选变量数。两层和三层代表可有不同的 MADE 宽度与优化设置，二者的差异同时反映这些变化。各层深度在第一、三阶段选择相同设置时，省略自身对比。

![漏选、误选和开启节点数](sparsity.png)

## 代表性轨迹

![验证集和断路比例](trajectories.png)

轨迹中 ELBO 对应当前更新所用的门控方式，预热时另列自然门 ELBO。每个时点都按自然门计算 A 上的 Q。以下描述规则只用于选例。后期增长要求末轮 Q 低于 0.4 且相对第 1,500 步增加至少 0.03。平缓要求末轮 Q 在 [0.05, 0.4) 且第 1,000 步起记录点的极差不超过 0.025。回落要求早期峰值至少 0.05 且至末轮降低至少 0.08。断路要求末轮全部抽样均无完整路径。四类分别展示增长最多、平缓区间内末轮最高、回落最多、全断路时点最多的一例。后期增长可提示学习仍在继续，有限时点无法证明尚未收敛、陷入局部最优或延长预算会改善效果。

{sample_text}

## 全部配置与成本

{notes} 训练时间取去重后的更新计时，不含排队、恢复时重做的已丢失工作或调度开销。下表每个配置只在首次出现时列一次，各阶段复用关系见 [阶段排名](ranking.csv)。

{_grid(summary)}

[逐次结果](runs.csv) · [各数据集的择优选择](best_of_4.csv) · [共同覆盖的两两配对差](paired.csv) · [轨迹](trajectory.csv) · [失败与异常](failures.csv) · [选优决定](selection_record.json)
"""
    memory = f"""## DSS-LVR BNN 正弦开发精调

{notes}

{lead}

上述结果使用五份开发数据，待新数据独立确认。详见 report.md、summary.csv、best_of_4.csv 和 selection_record.json。回传时核对阶段是否存在跳过的分支，保留低覆盖和失败记录。
"""
    return report, memory


def decisions_order(decisions, stage):
    return [r["method"] for r in sorted(decisions[stage]["ranking"], key=lambda r:r["order"])]


MERGE = """# 后续核对

先校验回传包与成员摘要、运行标识、冻结种子、阶段完整性、选优和复用明细。把已核实的数字和报告路径增量写入项目研究记录，保留并行改动。

本批仅为开发精调，A 选择同数据的成功启动，B 已参与调参。正式确认必须另用新数据。G=5 是标准全局梯度范数上限，G=80076 是由历史参考值固定的较宽上限。两者均在反向累积后应用，IAF 前向尺度上限始终为 c=3。

未经用户明确授权不上传 GitHub，保留轻量报告和必要的配置、统计表。"""
