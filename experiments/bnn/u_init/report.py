"""Generate the Chinese report from the same locked estimands as the compact CSVs."""
from . import CPU
from .stats import finite, mean


def f(x, n=4):
    return f"{x:.{n}f}" if finite(x) else "—"


def table(labels):
    cols = labels.split()
    return ["", "| "+" | ".join(cols)+" |", "|---|"+"---:|"*(len(cols)-1)]


def line(*items):
    return "| "+" | ".join(map(str, items))+" |"


def delta(a,b):
    return a-b if finite(a) and finite(b) else None


def ci(t, k="r2"):
    return f'{f(t["delta_"+k])} [{f(t[k+"_lo"])}, {f(t[k+"_hi"])}]'


def counts(t):
    return f'{t["success_n"]}/{t["corrected_n"]}'


def result_tables(lines, names, obs):
    lines.extend(table("配方 单次100 前五10 枚举五选一% 十选一10 至少一次 A错过 未知 十选一R² 可评数 成功R²"))
    for name in names:
        s,b,e,w = (obs[name,m] for m in ("single","first5","enum5","best10"))
        lines.append(line(name, counts(s), counts(b),
                          f'{100*e["success_rate"]:.1f}/{100*e["corrected_rate"]:.1f}',
                          counts(w), counts_any(w), f'{w["missed_success_n"]}/{w["missed_corrected_n"]}',
                          w["unknown_n"], f(w["r2"]), w["r2_n_obs"],
                          f(w["success_r2"])+"/"+f(w["corrected_r2"])))
    lines.extend(table("十选一 TPR FPR FP FN FDP 前四 后六 完整对≥1 有路率 隐藏路径稀疏%"))
    for name in names:
        t = obs[name,"best10"]
        lines.append(line(name,*(f(t[k],3) for k in
            ("tpr","fpr","fp","fn","fdp","recall4","recall6","any_pair","path_rate","path_sparsity_pct"))))
    lines.extend(table("配方 单次R² 前五R² 枚举五选一R² 十选一R² 十选一成功有路率 十选一成功路径稀疏%"))
    for name in names:
        t = obs[name,"best10"]
        lines.append(line(name,*(f(obs[name,mode]["r2"]) for mode in ("single","first5","enum5","best10")),
                          f(t["success_path_rate"],3),f(t["success_path_sparsity_pct"],3)))


def counts_any(w):
    return f'{w["any_success_n"]}/{w["any_corrected_n"]}'


def cpu_summary(lines, memory, d, obs, pairs, summary):
    """Separate finding a useful start from selecting it without B."""
    scope = ("CPU 独立训练并按本批开发 A 选型。不同设备的同名种子可能产生不同的初值和抽样，"
             "本批衡量 CPU 环境内的方法差异，不检验与 GPU 的逐次等价性。")
    rule = ("下表按剔除近常数后的成功口径。单次统计 100 次启动。其余计数按 10 份数据计算。"
            "“至少一次”用锁定后的 B 和门记录判断十次中是否出现成功候选。"
            "实际使用时只凭 A 选一次。“漏选”仅计有成功候选却选到可判定失败者的情形，"
            "无法判定的胜者另列。十次启动不能保证每份新数据或每种环境都能成功。")
    rows = table("配方 单次成功/100 至少一次/10 A选中成功/10 漏选/10 A胜者未知/10 十次平均线程小时")
    for name, mode in sorted(obs):
        if mode != "best10":
            continue
        single, winner = obs[name,"single"], obs[name,mode]
        if winner["any_corrected_n"] != sum(winner[k] for k in
                ("corrected_n","missed_corrected_n","unknown_with_corrected_n")):
            raise ValueError("Unaccounted successful candidates in "+name)
        rows.append(line(name,single["corrected_n"],winner["any_corrected_n"],winner["corrected_n"],
                         winner["missed_corrected_n"],winner["unknown_n"],f(winner["attempt_thread_hours"],2)))
    lines.extend(["","### 十次启动能否找到并选中可用结果", "",scope,"",rule,*rows])
    memory.extend(["",scope,"",rule,*rows,""])
    lines.extend(["","### 同一数据上相对基准的改善","",
                  "高频按预先选定的 U★ 对照同调度 U0，高维按相同深度对照 H0。"
                  "各差值均为左减右。成功率用 10 份数据作分母，未知不记为成功。"
                  "全体 ΔR² 包含负分，只在双方可评分的数据上求差。共同成功 ΔR² 另限于双方都选中成功者。"
                  "区间为按数据份配对重抽的探索性 95% 区间。"])
    lines.extend(table("对照 Δ至少一次率 Δ选中成功率 新增成功 失去成功 未知 全体ΔR² 可评对数 共同成功 共同成功ΔR²"))
    contrasts = [(d["u_star"]+"-"+s,"U0-"+s) for s in ("L0", d["l_star"])]
    contrasts.extend((h+"-"+s,h+"-H0") for h in ("20x40","20x20x20") for s in ("H1","H2"))
    for left, right in contrasts:
        p = next(t for t in pairs if t["contrast"]==left+" vs "+right
                 and t["mode"]==t["reference_mode"]=="best10")
        label = left+" − "+right
        lines.append(line(label,ci(p,"any_corrected"),ci(p,"corrected"),p["corrected_rescued"],
                          p["corrected_lost"],p["corrected_unknown"],ci(p),p["r2_n_data"],
                          p["corrected_common"],f(p["delta_corrected_common_r2"])))
        memory.append(f'{label} 在十选一修正口径下新增成功 {p["corrected_rescued"]} 份，'
                      f'失去 {p["corrected_lost"]} 份，未知 {p["corrected_unknown"]} 份。'
                      f'可评 {p["r2_n_data"]} 对的 ΔR² 为 {ci(p)}，'
                      f'共同成功 {p["corrected_common"]} 对的 ΔR² 为 {f(p["delta_corrected_common_r2"])}。')
    cost = (f'CPU 正式拟合累计约 {f(summary["attempt_thread_hours"],2)} 线程小时，'
            '按每次尝试耗时乘以训练线程数估算。中断尝试只计至最后一次进度记录。'
            '每行十次成本按数据份取平均，均不含排队、预检和独立汇总，实际完成时间还取决于并行度。')
    lines.extend(["",cost+" 详见[分阶段成本](costs.csv)及[配对差](paired.csv)。"])
    memory.append(cost)


def decisions_text(d):
    lines = [f'五份开发数据按 A 确定 {d["u4"]}（α={d["alpha"]}）、{d["u_star"]} 和共同调度 {d["l_star"]}。'
             '先比较五选一可评分覆盖，再比较有效胜者数、全部可评胜者平均 Q 和有效启动数。'
             '完全同分按预先编号。对照不参与竞选。'
             '参见[完整排序](decisions.json)和[配置](configurations.json)。']
    lines.extend(table("阶段 配方 可评/5 A有效/5 平均Q 有效启动/25"))
    for key,title in (("u4","方向强度"),("u_star","初始化"),("l_star","新调度")):
        win = d["rankings"][key][0]
        for row in d["rankings"][key]:
            lines.append(line(title, row["label"], row["coverage"], row["valid_winners"],
                              f(row["mean_q_a"]), row["valid_starts"]))
        if key != "u4":
            ref = d["rankings_baselines"]["U0" if key=="u_star" else "L0"]
            lines.append(line(title+"对照",ref["label"],ref["coverage"],ref["valid_winners"],
                              f(ref["mean_q_a"]),ref["valid_starts"]))
            lines.append(line("入选减对照",win["label"]+"−"+ref["label"],
                              *(win[k]-ref[k] for k in ("coverage","valid_winners")),
                              f(delta(win["mean_q_a"],ref["mean_q_a"])),
                              win["valid_starts"]-ref["valid_starts"]))
    return lines


def evidence(lines, memory, d, obs, pairs, tables, summary):
    u4,star,sched = (d[k] for k in ("u4","u_star","l_star"))
    lines.extend(["", "### 训练样本能否发现候选对", "",
                  "只使用训练 X 和 Y。每份独立估计，五次随机等分，交叉内积保留符号。主实验固定八箱。"
                  "下表为各箱数平均命中数，后六有三对，真实正弦项共六对。"
                  "覆盖率和真实排名只在锁定后回看。"])
    lines.extend(table("批次 分箱 数据份 后六Top5 后六Top10 后六Top20 真对Top10 分半Top10重合 丢失权重"))
    scores = summary.get("candidate_scores") or {}
    for cohort in ("dev","confirm"):
        for k,item in sorted(scores.get(cohort,{}).items(),key=lambda t:int(t[0])):
            lines.append(line(cohort,k,item["n"],*(f(item[x],3) for x in
                ("top5_tail","top10_tail","top20_tail","top10_true","mean_overlap","mean_lost"))))
    if "8" in scores.get("confirm",{}):
        score = scores["confirm"]["8"]
        found = round(score["n"]*score["top10_tail"])
        memory.append(f'确认时八箱前十候选中，后六变量的真实配对命中 {found}/{3*score["n"]} 个。')
        lines.extend(["",memory[-1]+" [候选边](candidate_edges.csv) · [真变量与真对](rankings.csv) · "
                      "[分布](score_distributions.csv) · [分半稳定性](score_stability.csv)。"])
    trajectory = {(r["name"],r["step"]):r for r in tables["diagnostics.csv"] if r["cohort"]=="confirm"}
    def probe(name, step, key):
        return trajectory.get((name,step),{}).get(key)
    lines.extend(["", "### 初始化信息在自然门阶段还剩多少", "",
                  "在同一候选、相同节点和符号上，追踪流后均值在指定方向上的行能量占比 E。"
                  "共同载荷取每对在同一节点上的较小绝对权重，跨节点取最大值，再对候选取平均。"
                  "逐抽结果、基底位置、随机边和打乱边见[诊断表](diagnostics.csv)。"
                  "W=300 仍强制全开，301 恢复自然门。"])
    lines.extend(table("配方 E₀ E₃₀₀ E₃₀₁ E₃₇₅ E₂₀₀₀ 共同载荷₀ 共同载荷₃₇₅ 随机载荷₃₇₅"))
    for u in ("U0","U1","U2","U3",u4,"U5","U6","U7"):
        name = u+"-L0"
        lines.append(line(name,*(f(probe(name,t,"flow_energy")) for t in (0,300,301,375,2000)),
                          f(probe(name,0,"flow_load")), f(probe(name,375,"flow_load")),
                          f(probe(name,375,"flow_random_load"))))
    def diff(method, metric):
        return "、".join(f(delta(probe(method+"-L0",s,metric),probe("U0-L0",s,metric)),5)
                        for s in (0,300,375,2000))
    statement = (f'初始化、切换、切换后 75 步和末步，{u4} 相对 U0 的流后均值投影能量差依次为 '
                 f'{diff(u4,"flow_energy")}，U3 的共同载荷差为 {diff("U3","flow_load")}。')
    memory.append(statement)
    shuffle = [t.get("overlap") for t in tables["initialization.csv"]
               if t["cohort"]=="confirm" and t["name"]=="U5-L0"]
    lines.extend(["",statement+f' U5 相对原图平均重合率 {f(mean(shuffle))}。'
                  "U7 共用 U5 的打乱图，偶然与候选重合的槽位也保留。"])
    lines.extend(["","### 后六变量是否进入预测", "",
                  "对三列已校准的真实正弦项分别作含截距单变量回归，斜率为 β。用 SVD 将 B 真值和误差投到三列"
                  "中心化正弦项的共同空间，两者投影平方和之差除以 B 总离差平方和得到 C_H。保留负值。"
                  "R²−C_H 是其余方向的改善，不能直接解释为前四列贡献。"
                  "下表采用十选一，括号中的条件均值仅在历史口径的成功胜者中计算。"])
    lines.extend(table("配方 至少一对/10 成功中至少一对 后六召回(成功) β56 β78 β9₋10 C_H(成功) R²−C_H"))
    for name in sorted(k[0] for k in obs if k[1]=="best10" and k[0].startswith("U")):
        t = obs[name,"best10"]
        won = [r for r in tables["winners.csv"] if r["name"]==name and r["mode"]=="best10"]
        lines.append(line(name, sum(bool(r.get("any_pair")) for r in won),
                          f'{sum(bool(r.get("any_pair")) for r in won if r["success"])}/{t["success_n"]}',
                          f'{f(t["recall6"],3)} ({f(t["success_recall6"],3)})',
                          *(f(t["beta_"+s]) for s in ("5_6","7_8","9_10")),
                          f'{f(t["c_h"])} ({f(t["success_c_h"])})',f(t["r2_minus_c_h"])))
    lines.extend(["", "### 按份配对的十选一差值", "",
                  "差中差按 (U★−U0) 新调度减 (U★−U0) L0 计算，共同成功要求四格都成功。"
                  "区间按独立数据份配对重抽 10,000 次，共同成功差只描述子集。"])
    lines.extend(table("对照 ΔR²及95%区间 ΔC_H及95%区间 Δ完整对≥1 Δ成功率 共同成功 共同成功ΔR²"))
    for t in pairs:
        if t["mode"]!="best10" or t["reference_mode"]!="best10" or not t["contrast"].startswith("U"):
            continue
        lines.append(line("差中差" if t["difference_in_differences"] else t["contrast"].replace(" vs "," − "),
                          ci(t),ci(t,"c_h"),f(t["delta_any_pair"],3),f(t["delta_success"],3),
                          t["success_common"],f(t["delta_success_common_r2"])))
    for schedule in ("L0",sched):
        name = star+"-"+schedule
        t = obs[name,"best10"]
        pair = next(v for v in pairs if v["contrast"]==f"{name} vs U0-{schedule}" and v["mode"]=="best10")
        bounds = pair["c_h_lo"],pair["c_h_hi"]
        verdict = ("缺少足够的配对数值" if not all(map(finite,bounds)) else
                   "配对区间支持这三个方向的误差改善" if bounds[0]>0 else
                   "配对区间显示这三个方向的误差增大" if bounds[1]<0 else
                   "差值区间含零，尚难分清后六交互的恢复变化")
        memory.append(f'{name} 十选一历史成功 {t["success_n"]}/10，R² {f(t["r2"])}。'
                      f'相对同调度 U0 的 ΔC_H 为 {ci(pair,"c_h")}，{verdict}。')
        lines.extend(["",memory[-1]])


def high_dim(lines,memory,obs,pairs):
    lines.extend(["","### 高维的尺度、位置和泛化", "",
                  "H0 的 MADE 速率为 2×10⁻⁵。H1 和 H2 分别将首层权重对应的尺度头和位置头行更新减半。"
                  "下表 W=225 的首层流后逐坐标 SD、XU 方差、自然门预激活方差和末步 SD 均按全部启动汇总。"
                  "每份固定训练 X，先在每行、每个节点内跨联合抽样求方差，再对行和节点平均。"
                  "全输入失败只统计选入全部输入且未通过历史成功判据的启动。"])
    lines.extend(table("配方 SD_W Var(XU)_W 自然方差_W SD末步 有路率 全输入失败 十选一R² ΔR²相对H0及95%区间"))
    interpretation = []
    for h in ("20x40","20x20x20"):
        for schedule in ("H0","H1","H2"):
            name = h+"-"+schedule
            s,w = obs[name,"single"],obs[name,"best10"]
            interval = "—"
            if schedule!="H0":
                p = next(t for t in pairs if t["contrast"]==f"{name} vs {h}-H0" and t["mode"]=="best10")
                interval = ci(p)
                if schedule=="H1":
                    ref = obs[h+"-H0","single"]
                    diff = delta(s["w_w1_flow_draw_sd"],ref["w_w1_flow_draw_sd"])
                    gains = (diff,p["delta_r2"])
                    reading = ("两项缺少可比数值" if not all(map(finite,gains)) else
                               "观察到波动降低和十选一恢复提高同时出现" if diff<0 and p["delta_r2"]>0
                               else "未观察到波动降低和十选一恢复提高同时出现")
                    msg = (f'{h} 相对 H0，H1 在 W 的流后 SD 差为 {f(diff)}，'
                           f'十选一 ΔR² 为 {interval}。{reading}。')
                    memory.append(msg)
                    interpretation.append(msg)
            lines.append(line(name,*(f(s[k]) for k in ("w_w1_flow_draw_sd","w_xw1_var",
                              "w_natural_pre1_var","end_w1_flow_draw_sd","path_rate")),
                              s["input_failures"],f(w["r2"]),interval))
    lines.extend(["",*interpretation,"", "这些是样本中的方向。尺度头、位置头共用隐藏网络，"
                  "须结合 H2、逐层输出和实际预激活波动解释。","","### 额外五次启动的收益与代价", "",
                  "固定前五为 r=0 至 4。增为从失败转成功，失为从成功转失败，依次列历史与修正口径。"
                  "未知不归为失败。枚举五选一按同份数据 252 个等权子集取平均，十选一与每个子集配对。"
                  "额外秒数为每份数据平均增加的五次尝试总用时。"])
    lines.extend(table("配方 固定前五→十增 失 未知 ΔR²及95%区间 十减枚举五ΔR²及95%区间 额外秒"))
    for t in pairs:
        if t["mode"]!="best10" or t["reference_mode"]!="first5":
            continue
        name = t["contrast"].split(" vs ")[0]
        q = next(r for r in pairs if r["contrast"]==t["contrast"] and r["reference_mode"]=="enum5")
        lines.append(line(name,f'{t["success_rescued"]}/{t["corrected_rescued"]}',
                          f'{t["success_lost"]}/{t["corrected_lost"]}',t["success_unknown"],
                          ci(t),ci(q),f(t["delta_attempt_s"],1)))
        if name.endswith("H0"):
            memory.append(f'{name} 十选一相对前五在历史口径救回 {t["success_rescued"]} 份，'
                          f'失去 {t["success_lost"]} 份，平均每份多用 {f(t["delta_attempt_s"],1)} 秒。')


def render(out,tables,decisions,summary):
    runs = tables["runs.csv"]
    lines = ["# DSS-LVR BNN · 首层 U 初始化与高维十启动", "",
             f'批次 `{summary["run_id"]}`，共 {summary["runs"]} 次启动，'
             f'数值失败 {summary["numeric_failures"]} 次。']
    memory = [f'批次 `{summary["run_id"]}` 的 {summary["runs"]} 次启动已独立汇总，'
              f'数值失败 {summary["numeric_failures"]} 次，历史成功改判 {summary["changed"]} 次。']
    if decisions:
        u4,star,sched = (decisions[k] for k in ("u4","u_star","l_star"))
        memory.append(f'开发 A 锁定 {u4}（α={decisions["alpha"]}）、{star} 和 {sched}。')
        lines.extend(["","## 独立确认", "",
                      f'开发 A 预先锁定 {u4}、{star}、{sched}。确认只在同配置同数据内按 A 末轮 MSE 选启动。'
                      '独立重复为 10 份数据。每行单次成功数以 100 为分母，固定前五和十选一成功数以 10 为分母。'
                      '枚举五选一列给百分比，每份数据内 252 个子集等权。'
                      '斜线左为历史口径，右为再剔除 B 预测跨行 SD 小于 10⁻⁴ 的修正口径。'
                      'R² 保留负值，全体均值按可评分数据份等权。至少一次、A 错过和未知均针对十选一。'])
        obs = {(t["name"],t["mode"]):dict(t) for t in tables["overview.csv"] if t["cohort"]=="confirm"}
        for name,mode in obs:
            obs[name,mode]["input_failures"] = sum(bool(t.get("all_inputs")) and not t["success"]
                        for t in runs if t["cohort"]=="confirm" and t["name"]==name)
        pairs = tables["paired.csv"]
        if CPU:
            cpu_summary(lines,memory,decisions,obs,pairs,summary)
        lines.extend(["","### 高频交互"])
        result_tables(lines,sorted(name for name,m in obs if name.startswith("U") and m=="single"),obs)
        evidence(lines,memory,decisions,obs,pairs,tables,summary)
        lines.extend(["","### 高维确认"])
        result_tables(lines,sorted(name for name,m in obs if not name.startswith("U") and m=="single"),obs)
        high_dim(lines,memory,obs,pairs)
        lines.extend(["","### 失败对误选和表面召回的影响", "",
                      "以下列出十选一失败且贡献误选或后六召回的数据，按“种子(误选数，后六真阳性数)”标记。"
                      "影响配对平均差的逐份结果见[逐数据差](paired_by_data.csv.gz)。"])
        lines.extend(table("配方 历史失败且贡献误选或召回的胜者"))
        for name,mode in sorted(obs):
            if mode!="best10":
                continue
            failures = [r for r in tables["winners.csv"] if r["name"]==name and r["mode"]==mode
                        and not r["success"] and (r.get("fp") or r.get("recall6"))]
            desc = "、".join(f'{r["data_seed"]}({r["fp"]}，{round(r["recall6"]*6)})' for r in failures)
            lines.append(line(name,desc or "无"))
        lines.extend(["","## 开发选型", "",*decisions_text(decisions), "",
                      "## 计算与复核", "",
                      f'两个场景共 160 组十启动，{summary["subsets"]:,} 个非空确认子集。'
                      '单个启动按实际表现统计。所有子集用训练完整且含噪 A 可评分者的未舍入 MSE 择优，同分取更小 r。'
                      '全组无可评者记缺失，不用 B 递补。子集重叠，仅以数据份为重复单位。'
                      '主对比区间为 10,000 次按数据份配对重抽的百分位数，不代表因果关系。'])
        lines.extend(table("阶段 启动 数值失败 训练秒 诊断秒 评分秒 尝试总秒"+
                           (" 线程数 线程小时 单次最大RSS(MiB)" if CPU else "")))
        for c in summary["costs"]:
            extra = (c["cpu_threads"],f(c["attempt_thread_hours"],2),f(c["peak_rss_mb"],1)) if CPU else ()
            lines.append(line(c["stage"],c["n"],c["numeric_n"],*(f(c[k],1) for k in
                              ("train_s","diag_s","score_s","attempt_s")),*extra))
        lines.extend(["", "历史成功要求完整可评，R² 正，结构可核验，输入与所有隐藏层没有同时全选，"
                      "且 500 个联合抽样中至少一次有完整通路。PIP 严格大于 0.5 才入选。隐藏路径先在每抽内乘各层开启数。"
                      "全输入失败中另标末端探针训练响应 R² 正而 A 响应 R² 非正的子集。"
                      "0<R²<0.001 仅作极弱正分标记。"
                      f'近常数修正共改判 {summary["changed"]} 次，见[逐项记录](reclassified.csv)。', "",
                      "- [逐次结果](runs.csv) · [前五与十选一胜者](winners.csv) · [A 锁定](selection.csv.gz) · [失败分型](failure_types.csv)",
                      "- [全部与成功子集](overview.csv) · [逐数据预算](k_by_data.csv.gz) · [预算曲线](k_summary.csv) · [配对区间](paired.csv)",
                      "- [初始不变量](initialization.csv) · [流与梯度轨迹](checkpoints.csv.gz) · [逐列 PIP](inclusion.csv.gz) · [同抽配对](interaction.csv.gz)",
                      "", "初始化表中原始边、行和排列均从 0 编号，真对与诊断列名从 1 编号。"
                      "逐列 PIP 按输入、各隐藏层顺序给出。64 抽轨迹与独立 500 抽末轮分列。"
                      "成功子集按有可评分成功者的数据份等权。样本仅 10 份，需同时检查单份影响和共同成功覆盖。"])
        memory.append("以上仅为 10 份独立确认下的探索。完整配对入选、同抽开门和方向上的函数改善分别解释。")
    else:
        lines.append("预检结果不参与开发或独立确认。")
    for name,content in (("report",lines),("memory",memory)):
        (out/(name+".md")).write_text("\n".join(content)+"\n",encoding="utf8",newline="\n")
