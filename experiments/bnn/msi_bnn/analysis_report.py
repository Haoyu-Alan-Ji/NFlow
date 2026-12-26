"""Generate the final Chinese report and the two memory handoff notes from verified outcomes."""
from .selection import RULE, EVALUATION

LABELS = {"old_requ": "原训练 · ReQU", "old_smooth": "原训练 · Smooth Step",
          "new_requ": "锁定训练 · ReQU", "new_smooth": "锁定训练 · Smooth Step"}
CONTRAST = {"primary": "锁定 Smooth Step 减原训练 ReQU",
            "gate_old": "原训练下换门", "gate_new": "锁定训练下换门",
            "training_requ": "ReQU 下换训练", "training_smooth": "Smooth Step 下换训练",
            "interaction": "换门差的训练间差异"}
NETWORK = {"uniform": "原均匀 MADE", "boundary": "单通道边界 MADE",
           "multi": "八通道边界 MADE", "nade": "NADE 式前缀网络"}


def fmt(value, digits=3, signed=False):
    if value is None:
        return "—"
    return format(value, ("+" if signed else "")+f".{digits}f").replace("-", "−")


def ci(row, key):
    val, lo, hi = [row[key+s] for s in ("", "_lo", "_hi")]
    if lo is None:
        return fmt(val)+" [—]"
    return f"{fmt(val)} [{fmt(lo)}, {fmt(hi)}]"


def recipe(cfg):
    mode = "重置" if cfg["reset"] else "沿用"
    clip = "不裁剪" if cfg["G"] is None else f"G={cfg['G']:.6g}"
    return (f"{NETWORK[cfg['network']]}，全开 {cfg['warmup']} 步，{mode} Adam，"
            f"每步 {cfg['mc']} 抽，c={cfg['c']:g}，{clip}，δ={cfg['gate_scale']:g}")


def count(row):
    return f"{row['n']}/{row['planned']}"


def _table(head, rows):
    def line(values):
        return "| "+" | ".join(map(str, values))+" |"
    return "\n".join([line(head), line(["---"]+["---:"]*(len(head)-1)), *(line(r) for r in rows)])


def contrast_rows(stats, stage):
    return {r["contrast"]: r for r in stats if r["stage"] == stage and r["metric"] == "r2"}


def _main(arms, diff, selected):
    old, new = arms["old_requ"], arms["new_smooth"]
    d = new["n"]-old["n"]
    lead = (f"正弦确认组中，原训练 ReQU 成功 {count(old)}，成功条件平均 R² 为 {fmt(old['r2'])}。"
            f"锁定训练 Smooth Step 成功 {count(new)}，均值为 {fmt(new['r2'])}。"
            f"两者各自成功集均值之差为 {ci(diff, 'own')}。共同成功 {diff['common_n']}/40 对，"
            f"配对差为 {ci(diff, 'common')}。")
    reasons = []
    if selected["fallback"]:
        reasons.append("开发阶段无合格 Smooth Step 方案，锁定行仅为预设参考")
    if any(r["b_error_count"] for r in arms.values()):
        reasons.append("有 B 评分异常，须先核验")
    if d < -RULE["formal_slack"]:
        reasons.append(f"成功次数下降 {-d}/40，超过预设的 5/40 警示线")
    if diff["own_coverage"] != "ok" or diff["common_coverage"] != "ok":
        reasons.append("成功数据集或共同成功覆盖过少")
    if diff["own"] is not None and diff["common"] is not None:
        if diff["own"]*diff["common"] < 0:
            reasons.append("各自成功与共同成功分析的方向相反")
        if any(diff[k+"_lo"] is not None and diff[k+"_lo"] <= 0 <= diff[k+"_hi"] for k in ("own", "common")):
            reasons.append("至少一个主对比区间包含零")
    else:
        reasons.append("主要对比无法完整估计")
    if reasons:
        judgement = "证据有限，保留原配方。" + "。".join(reasons)+"。"
    elif diff["own_lo"] > 0 and diff["common_lo"] > 0:
        judgement = "两个区间均位于零以上，支持成功条件测试 R² 提高。是否采用仍须结合误选、漏选及结构代价判断。"
    else:
        judgement = "没有观察到可靠的成功条件 R² 改善，保留原配方。"
    if d > 0 and (reasons or diff["own"] is None or diff["own"] <= 0):
        judgement += f"多成功 {d} 次只记录为运行表现变化。"
    return lead+"\n\n"+judgement


def _formal(stage, arms, effects):
    perf = _table(["设置", "成功", "覆盖数据", "成功条件 R² [95% 区间]", "SD", "中位数", "MSE",
                   "有效重抽", "B 异常"],
                  [(LABELS[m], count(r), f"{r['datasets']}/20", ci(r, "r2"), fmt(r["r2_sd"]),
                    fmt(r["r2_median"]), fmt(r["mse"]), r["bootstrap_valid"], r["b_error_count"])
                   for m, r in arms.items()])
    estimates = _table(["R² 对比", "各自成功集均值差", "有效重抽", "共同成功对", "共同数据集", "配对均值差", "有效重抽"],
                       [(CONTRAST[k], ci(d, "own"), d["own_valid"], f"{d['common_n']}/40", d["common_datasets"],
                         ci(d, "common"), d["common_valid"]) for k, d in effects.items()])
    sel = _table(["设置", "FP", "FN", "TPR", "FPR", "前四列召回", "后六列召回",
                  "隐层 1", "隐层 2", "参数密度", "边密度", "路径密度", "断路占比"],
                 [(LABELS[m], *[fmt(r[k], p) for k, p in (
                     ("fp", 2), ("fn", 2), ("tpr", 3), ("fpr", 3), ("first4_recall", 3), ("last6_recall", 3),
                     ("h1", 2), ("h2", 2), ("dparam", 5), ("network_density", 5), ("path_density", 5),
                     ("no_path", 4))]) for m, r in arms.items()])
    counts = _table(["设置", "全选 / 可观测", "全关 / 可观测", "A 近常数", "非有限", "B 负分", "等价训练秒", "峰值显存 MB"],
                    [(LABELS[m], f"{r['all_selected_count']}/{r['all_selected_n']}", f"{r['empty_count']}/{r['empty_n']}",
                      r["near_constant_count"], r["nonfinite_count"], r["negative_b_count"], fmt(r["train_s_mean"], 1),
                      fmt(r["peak_gpu_mb_max"], 1)) for m, r in arms.items()])
    old, new = arms["old_requ"], arms["new_smooth"]
    flags = [LABELS[m] for m, r in arms.items() if old["n"]-r["n"] > RULE["formal_slack"]]
    sparse = [LABELS[m] for m, r in arms.items() if r["coverage"] != "ok"]
    caution = []
    if flags:
        caution.append("成功比原训练 ReQU 少超过 5/40 的设置有" + "、".join(flags)+"。")
    if sparse:
        caution.append("以下设置的成功覆盖或评分不足，证据有限。" + "、".join(sparse)+"。")
    if any(r["b_error_count"] for r in arms.values()):
        caution.append("存在 B 评分异常，A 判定不变。查明前不根据该组形成完整结论。")
    if stage == "transfer":
        caution.append("乘积组前四列约解释 93.53% 的信号方差，需结合后六列召回率判断弱变量恢复。该组不参与选优。")
    if old["n"] and new["n"]:
        def delta(k, p):
            if new[k] is None or old[k] is None:
                return "—"
            return fmt(new[k]-old[k], p, signed=True)
        caution.append(f"锁定训练 Smooth Step 相对原训练 ReQU 的成功条件均值变化为误选 {delta('fp', 2)} 个、"
                       f"漏选 {delta('fn', 2)} 个、后六列召回 {delta('last6_recall', 3)}、"
                       f"两层开启数 {delta('h1', 2)} 和 {delta('h2', 2)}、路径密度 {delta('path_density', 5)}。")
    return "\n\n".join([perf, *caution, "成功条件下的选择与结构如下。", sel, "以下计数覆盖全部计划运行。", counts,
                        "换门差为 Smooth Step 减 ReQU，换训练差为锁定训练减原训练。交互差为锁定训练下的换门差减原训练下的换门差，"
                        "其共同成功要求四种方法在同一重复上均成功。", estimates])


def _development(decisions):
    chunks = [f"按固定锚点的完整自然门阶段梯度范数合并计算，G90={decisions['s1']['g90']:.9g}。"
              "阶段一固定锚点为均匀 MADE、300 步全开后继承 Adam、每步 256 抽、δ=2.78642、c=2、G=5。"]
    if decisions["s3"]["g90_duplicates_default"]:
        chunks.append("G90 恰与 5 相同，两标签共用同一配置的结果，不增加样本量。")
    for stage, title in (("s1", "训练抽数与参照"), ("s2", "条件网络与预热"),
                         ("s3", "两种裁剪"), ("s4", "门宽与训练抽数")):
        decision = decisions[stage]
        chunks.append(f"### {title}")
        if "branches" in decision:
            for branch, item in decision["branches"].items():
                name = "均匀 MADE 分支" if branch == "uniform" else "替代分支"
                chunks.append(f"{name}。{item['reason']}。{recipe(item['config'])}。")
        if "selected" in decision:
            item = decision["selected"]
            chunks.append(f"{item['reason']}。{recipe(item['config'])}。")
        ranking = []
        for rank in decision["ranking"]:
            gate = "ReQU" if rank["gate_type"] == "normalized_requ" else f"δ={rank['gate_scale']:g}"
            warm = str(rank["warmup"])+(" 重置" if rank["reset"] else " 继承")
            if not rank["warmup"]:
                warm = "无预热"
            if rank["warmup"] == 2000:
                warm = "全开 · "+("自然读出" if rank["readout"] == "natural" else "全开读出")
            g = "无" if rank["G"] is None else fmt(rank["G"], 4)
            ranking.append((rank["rank"], NETWORK[rank["network"]], warm, gate, rank["mc"],
                            f"{rank['c']:g} / {g}", count(rank), rank["datasets"], fmt(rank["r2"]),
                            rank["common_n"], fmt(rank["common_delta_r2"]), rank["reason"] or "符合"))
        chunks.append(_table(["原始序", "网络", "全开步数与 Adam", "门", "每步抽数", "c / G",
                              "成功", "覆盖数据", "条件 R²", "与锚点共同数", "配对差", "条件"], ranking))
    return "\n\n".join(chunks)


METHODS = """## 设计、评分与解释

正弦组用六个 sin(Xⱼ + Xₖ) 项（五个相邻变量对及第 1、3 列）和前两对的乘积项，按总体常数将信号标准差设为 1.5。乘积组保留五对混合项，以原 5,000 行的中心与尺度变换训练、验证和测试信号。两组均有 200 个独立 U[−2.5, 2.5] 输入，前 10 列有效，高斯噪声方差 1。每份数据按原随机流分出 4,000 行训练和 1,000 行测试 B，并另生成 1,000 行独立含噪验证集 A。8 份开发、20 份确认与 20 份迁移数据互不重叠。各数据均保留两个训练重复。

网络为 200→20→20→1，两层 ReLU、线性输出。200 个输入共用一个阈值，40 个隐藏节点共用另一个。采用独立标准正态先验和恒等 slab，联合仿射 IAF 六层，按三种角色排列循环并在角色内置换。四种条件器比较均匀 MADE、替换角色边界的 MADE、每个边界保留八个通道的 MADE 和严格前缀累加的 NADE 式条件网络。最后一种同时改变参数共享。边界调整和尺度折中是本项目设计，其作用须根据实验判断。

每次全批 Adam 更新 2,000 步，学习率 0.0003。完整高斯 ELBO 的 KL 权重为 1。全开只干预似然前向，先验与变分密度保持原定义。重置仅清 Adam 的两个矩和计步器。c 控制仿射流的对数尺度，G 为所有抽样分块累积之后的全局梯度范数上限。MC 重复按更新编号取 256 抽的相应前缀。全程全开训练的两个读出共用 500 抽，全开读出仅强制预测乘子为 1，结构计数与 PIP 仍依据潜在门事件。两种读出均不参与选优。

末轮另取 500 个联合抽样，逐个完整网络预测后平均。成功要求训练、末轮参数、抽样及 A 预测有限，A 上预测跨行标准差至少 0.0001，且对含噪响应的 SSE 严格小于用训练响应均值预测的 SSE。B 上 R² 用 1 减信号 MSE 除以无噪信号方差（ddof=0）。A 成功时保留所有有限负分。若成功行有 B 异常，不剔除该行后继续估计，涉及这些缺失值的相应统计留空。全选、漏选、隐藏门关闭均不作为额外剔除条件。历史非负 R² 口径只作附表。

以 V−τ>0 定义开启，PIP 严格大于 0.5 才入选。TPR、FPR 分母分别为 10、190。设三层开启数为 x、h₁、h₂。参数密度将边际 PIP 入选数代入 (xh₁+h₁h₂+h₂)/4420，边密度按联合抽样中的开启数算同式再平均，路径密度逐抽计算 xh₁h₂/80000。断路占比为任一层无开启节点的抽样比例。

每个成功重复权重相同。各自成功集差允许每个方法成功的重复不同。共同成功差只用同一数据、同一训练重复共同成功的单元。95% 区间按独立数据集整体有放回抽样 5,000 次，保留各方法及两个重复，取 2.5% 与 97.5% 分位数。空分母重抽无效，表内报告有效次数。少于 2 份独立数据不提供区间，少于 5 份成功或共同成功数据提示覆盖有限。SD 按单次成功运行计。统计单位不含 500 个内部后验抽样。

开发以 A 成功至少 8/16、覆盖至少 5 份数据、成功不比固定锚点少超过 2 次为可比条件。按成功条件均值 R² 降序，平局依次按较少 FN、FP、较低路径密度、较少等价训练时间、固定配置顺序。成功率只用于可比性判断。正式成功比原方法少超过 5/40 触发警示。工作阈值不具有统计非劣界含义。正式推断以正弦组锁定训练 Smooth Step 与原训练 ReQU 比较为主，开发排名和次要对比仅作辅助。

方法定位可见 [MADE](https://proceedings.mlr.press/v37/germain15.html)、[NADE](https://proceedings.mlr.press/v15/larochelle11a.html)、[IAF](https://arxiv.org/abs/1606.04934) 和 [Adam](https://arxiv.org/abs/1412.6980)。"""


def create(tables, decisions, out):
    arms = {s: {r["method"]: r for r in tables["summary"] if r["stage"] == s} for s in EVALUATION}
    effects = {s: contrast_rows(tables["bootstrap"], s) for s in EVALUATION}
    chosen = decisions["s4"]["selected"]
    headline = _main(arms["confirm"], effects["confirm"]["primary"], chosen)
    locked = recipe(chosen["config"])
    run = out.parent.resolve()
    report = "\n\n".join([
        "# DSS-LVR BNN 的成功条件恢复与结构选择",
        "## 独立正弦确认", headline,
        "原训练用均匀 MADE、300 步全开后继承 Adam、每步 32 抽、c=2、G=5。原门为 Normalized ReQU，ρ=1。"
        f"两个 Smooth Step 组共用锁定宽度。锁定配方为{locked}。{chosen['reason']}。",
        _formal("confirm", arms["confirm"], effects["confirm"]),
        "![主对比共同成功配对](paired.png)",
        "## 乘积混合迁移", _formal("transfer", arms["transfer"], effects["transfer"]),
        "![成功条件恢复、误选与路径密度](sparsity.png)",
        "图中 O 与 L 表示原训练与锁定训练，R 与 S 表示 ReQU 与 Smooth Step。分子为成功数，分母为计划运行数。"
        "图中点可能重叠。区间、有效重抽数和可用性以表格为准。",
        "## 开发阶段与锁定依据", _development(decisions),
        METHODS,
        "## 结果索引",
        "[逐次记录](runs.csv) · [汇总](summary.csv) · [共同成功配对](paired.csv) · [对比与区间](bootstrap.csv) · "
        "[结构选择](selection.csv) · [训练开销](resources.csv) · [异常原因](failures.csv) · [历史口径](historical_nonnegative.csv) · "
        "[开发排序](ranking.csv) · [完整选择记录](selection_record.json)",
        "汇总表的结构指标默认按成功行计算，observed_mean 列另给所有可观测行的均值和对应分母。等价训练时间按完整训练预算统计。"
        "资源表不重复列全开读出，跨阶段若共用拟合，核算实际耗时时还需按唯一拟合标识去重。所有表均保留逻辑方法标签。",
        f"MSI 运行目录为 §{run}§。环境见 §environment.txt§，协议与配置见 §protocol.json§ 和 §manifests/§，"
        "阶段核验见 §verified/§。每份拟合在 §fits/§ 下独立保存，预测和 PIP 见 §predictions.npz§，"
        "逐步梯度见 §trace.npz§。完整断点保留在 MSI，紧凑归档为 §compact.tar.gz§。"])
    memory = "\n\n".join([f"## MSI DSS-LVR BNN · {run.name}", f"原始目录 §{run}§。"
        "正式确认与迁移各 20 份独立数据，每份两个训练重复，按 A 判定成功、B 计算无噪信号恢复。"
        f"锁定配方为{locked}。{chosen['reason']}。", headline,
        f"乘积组锁定 Smooth Step 后六列成功条件召回为 {fmt(arms['transfer']['new_smooth']['last6_recall'])}，"
        f"原配方为 {fmt(arms['transfer']['old_requ']['last6_recall'])}。"
        "完整明细和区间见本批 §compact/report.md§、§compact/summary.csv§、§compact/bootstrap.csv§。"])
    merge = ("# 结果回传后的增量合并\n\n核对回传包校验和、运行编号、协议、各阶段核验记录和最终报告。"
             "如有 B 评分异常或计算缺件，先定位相应拟合与日志，保留记录并暂缓结论。"
             "比较最新 main 与本地并行改动，按实际归档路径更新 memory.md 中的引用。"
             "只将已核验的新数字和报告路径追加到 codex/REPORT.md，运行状态写入 codex/STATE.md，"
             "尚未解决的问题留在 codex/ONGOING.md。研究方向变更须由研究者确认。"
             "当前文件由 MSI 汇总作业生成，尚未自动回传、合并或同步 GitHub。")
    return {k: v.replace("§", chr(96)) for k, v in
            {"report.md": report, "memory.md": memory, "merge.md": merge}.items()}
