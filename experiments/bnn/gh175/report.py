"""GH175 report from locked choices and recalculated development scores."""
from math import fsum
from ..gh103.plots import fmt
from ..gh425.report import _sgn, _table
from ..u_init.stats import PAIRS
from . import RUN, design as d, stats as s, plots


def _overview(lines,rows):
    lines.extend(('## 十二组配对结果','',
                  '每组五个池依次为 9300、9310、9320、9330、9340。单次成功分母为 25。'
                  'A 损失含噪，B 信号分为五份 A 胜者的等权 R²。H 是平均隐藏路径数。'))
    _table(lines,('配置','初值','比值','门槛','各池成功','成功','成功子集 B','胜者成功','A MSE','B 信号分','可评','可评子集 B','H','稀疏率'),
           ((r['name'],'A5' if r['init_rule']=='abs_shift' else '原始',fmt(r['ratio'],0),fmt(r['cutoff']),
             r['per_data_success'],r['corrected'],fmt(r['success_r2'],4),r['chosen_corrected'],
             fmt(r['chosen_mse_a_mean'],4),fmt(r['chosen_r2_mean'],5),r['chosen_r2_n'],
             fmt(r['available_r2_mean'],5),fmt(r['chosen_hidden_paths_mean']),fmt(r['chosen_hidden_sparsity_mean'],3))
            for r in rows))
    available=[x for x in rows if x['complete']]
    if not available:
        lines.extend(('没有任何配置能评齐五份，无法按预定主指标排序。',''))
        return None
    top=max(x['chosen_r2_mean'] for x in available)
    leaders=[x for x in available if x['chosen_r2_mean']==top]
    best=leaders[0]
    lines.extend((f"在 {len(available)} 个五份齐全的配置中，"
                  f"**{'、'.join(v['name'] for v in leaders)} 的 B 信号分最高，为 {top:.5f}**。"
                  f"相对 L1 为 {_sgn(best['delta_r2'],5)}。",''))
    for r in leaders:
        lines.extend((f"{r['name']} 单次成功 {r['corrected']}/25，胜者成功 {r['chosen_corrected']}/5。"
                      f"胜者 H 为 {fmt(r['chosen_hidden_paths_mean'])}，相对 L1 变化 "
                      f"{_sgn(s.diff(r['chosen_hidden_paths_mean'],rows[0]['chosen_hidden_paths_mean']),2)}。"
                      f"平均 FP、FN 分别为 {fmt(r['chosen_fp_mean'])}、{fmt(r['chosen_fn_mean'])}。",''))
    return best['name']


def _direction(lines,contrasts,details):
    lines.extend(('### 是否保留门槛，10 与 12 如何取舍',''))
    for a,b in (('X2','X7'),('X1','X6')):
        r=contrasts[a,b]
        delta=r['chosen_delta_r2']
        wins=sum((v['delta_r2'] or 0)>0 for v in details[a,b])
        if delta is None:
            advice='五份未齐，暂不能判断是否保留门槛'
        elif delta>0:
            advice=f'按主指标保留 +0.05，采用 {b}'
        elif delta<0:
            advice=f'按主指标保留零门槛，采用 {a}'
        else:
            advice='主指标持平，未见增加门槛的收益'
        lines.extend((f"**{a}→{b}** 的胜者差为 {_sgn(delta,5)}，{wins}/{r['chosen_n']} 份上升。"
                      f"单次新增 {r['gained']}，损失 {r['lost']}，胜者 ΔH 为 {_sgn(r['chosen_delta_hidden_paths'],2)}。"
                      f"{advice}。",''))
    comparisons=[(a,b) for _,a,b in s.SCALES]
    deltas=[contrasts[x]['chosen_delta_r2'] for x in comparisons]
    if any(v is None for v in deltas):
        text='部分设置不满五份，不能在四种背景下一致比较'
    elif min(deltas)>0 or max(deltas)<0:
        text=f"四种背景的均值都更偏向比值 {12 if min(deltas)>0 else 10}"
    elif min(deltas)<0<max(deltas):
        text='平均差随初始化或门槛改变方向，无法统一判定 10 或 12 更好'
    else:
        text='至少一种设置的平均差为零，未见统一的严格排序'
    lines.extend((f'{text}。下表均为 12 减 10，保留每份数据的反例。',''))
    _table(lines,('对照',*map(str,d.CONFIRM),'等权均差','成功净增'),
           ((a+'→'+b,*(_sgn(x['delta_r2'],5) for x in details[a,b]),_sgn(r['chosen_delta_r2'],5),
             r['gained']-r['lost']) for a,b in comparisons for r in [contrasts[a,b]]))
    lines.extend(('这些差异只用于本开发集的描述和取舍。五份数据在多轮使用，每份的五次启动共享数据，'
                  '不能把 25 次启动当作 25 个独立样本，仍需独立确认。','',
                  '![各份 B 信号分](factorial.svg)',''))


def _retention(lines,tables):
    records=tables['cohorts.csv']
    lines.extend(('## 哪些启动得到保留','',
                  '固定 L1 的 13 个成功、A5 新增的 10 个成功和其余 2 个启动。每组使用相同编号。'
                  '新增组均值包含该组在当前配置下所有可评结果，即使变为失败也保留。'))
    def cohort(n):
        groups=[[r for r in records if r['name']==n and r['cohort_history']==g]
                for g in ('original','rescued','remaining')]
        rescued=groups[1]
        return (n,*(s.count(v,'corrected') for v in groups),fmt(s.avg(rescued,'r2'),4),fmt(s.avg(rescued,'K')),
                sum(s.finite(r['r2']) for r in rescued),sum(s.finite(r['K']) for r in rescued),
                _sgn(s.avg(rescued,'delta_A5_r2')),_sgn(s.avg(rescued,'delta_A5_K'),2))
    _table(lines,('配置','原 13','新增 10','其余 2','新增组 B','新增组 K','B 分母','K 分母','较 A5 ΔB','较 A5 ΔK'),
           map(cohort,d.ALL))
    preserved=[n for n in ('X1','X2','X3','X6','X7') if cohort(n)[1:3]==(13,10)]
    lines.extend((('完整保留这 23 个启动的组合有 '+ '、'.join(preserved)+'。' if preserved
                  else '含 A5 的五个新配置均未完整保留这 23 个启动。'),
                  '逐个编号的得分、交互数与差值见 [固定分组](cohorts.csv)。','',
                  '![固定编号的主成功与 K](retention.svg)',''))


def _pairs(lines,contrasts):
    lines.extend(('## 逐启动和逐池的配对差','',
                  '差值均为后者减前者。增、损、双成、双败和缺失互斥。'
                  '同号 ΔB 覆盖同编号可评配对，双成 ΔB 仅取共同成功者，成功子集构成会随对照变化。'
                  '胜者 ΔB 保留所有可评分数，包括负分。换选列为五份中编号不同的次数。',''))
    for title,pairs in (('仅改变初始化',s.INIT),('仅改变学习率',s.RATE),('仅改变门槛',s.GATE)):
        lines.extend(('### '+title,''))
        _table(lines,('对照','增','损','双成','双败','缺失','同号可评','同号 ΔB','双成 ΔB','换选','胜者 ΔB','固定号','换选项','胜者 ΔH'),
               ((a+'→'+b,*(r[k] for k in ('gained','lost','both','neither','missing_pair','scored_pairs')),
                 _sgn(r['delta_r2']),_sgn(r['both_delta_r2']),r['switched'],_sgn(r['chosen_delta_r2'],5),
                 _sgn(r['chosen_fixed_r2']),_sgn(r['chosen_switch_r2']),_sgn(r['chosen_delta_hidden_paths'],2))
                for a,b in pairs for r in [contrasts[a,b]]))
    lines.extend(('同一份数据上，固定号项是原胜者编号在新配置中的变化，换选项是新配置内从原号换到新胜者的变化。'
                  '两项之和等于胜者差，H 也作相同分解。无法观察到的项留缺。'
                  '详见 [逐启动](paired.csv)、[逐份胜者与全部贡献](by_data.csv) 及 [配对汇总](paired_summary.csv)。',''))


def _factorial(lines,records):
    lines.extend(('## 正向初值是否改变门槛和学习率的收益','',
                  '每行均为 A5 背景下的变化减原始初值下的变化。前三行依次控制比值 15、10、12。'
                  '后四行在零门槛和 +0.05 下分别对照比值 10、12 相对 15 的变化。'))
    blocks=[([r for r in records if r['effect']==label],f'({e}−{c})−({b}−{a})')
            for label,a,b,c,e in s.EFFECTS]
    for k,title in (('r2','A 胜者的 B 信号分'),('pool_success_rate','池内单次成功比例')):
        lines.extend(('','### '+title))
        _table(lines,('交叉差',*map(str,d.CONFIRM),'均差','原始下变化','A5 下变化'),
               ((formula,*(_sgn(v['did_'+k]) for v in block[1:]),_sgn(block[0]['did_'+k],5),
                 _sgn(block[0]['raw_delta_'+k]),_sgn(block[0]['a5_delta_'+k])) for block,formula in blocks))
    for block,formula in blocks[:3]:
        raw,moved=block[0]['raw_delta_r2'],block[0]['a5_delta_r2']
        if not (s.finite(raw) and s.finite(moved)):
            text='五份未齐'
        elif raw*moved<0:
            text='门槛效应随初值反转'
        elif raw==moved:
            text='两种初值下门槛作用相同'
        else:
            text=f"改为 A5 后，门槛的平均增量{'上升' if moved>raw else '下降'}"
        lines.extend((f'{formula} 显示{text}。',''))
    lines.extend(('逐份原始差与双重差见 [交叉效应](factorial.csv)。',''))


def _attribution(lines,details,best):
    lines.extend(('## 收益来自哪里','',
                  '每份贡献为该份胜者 ΔB 除以 5，五份相加得到主指标差。'
                  '下列对照列出贡献绝对值最大的一份，及其同份交互与结构变化。其余数据同权保留。'
                  '三对交互列为对应四角分的变化，不能相加得到整体 ΔB。'))
    rows=[]
    for a,b in (*s.INIT,*s.GATE,*s.RATE):
        valid=[r for r in details[a,b] if s.finite(r['contribution'])]
        if not valid:
            continue
        r=max(valid,key=lambda v:abs(v['contribution']))
        rows.append((a+'→'+b,r['data_seed'],f"{r['old_run_seed']}→{r['run_seed']}",_sgn(r['contribution'],5),
                     *(_sgn(r['delta_r2_int_'+p],3) for p in PAIRS),
                     _sgn(r['delta_hidden_paths'],2),_sgn(r['delta_fp'],0),_sgn(r['delta_fn'],0)))
    _table(lines,('对照','数据','胜者','贡献','5–6','7–8','9–10','ΔH','ΔFP','ΔFN'),rows)
    focus=[('X1','X6'),('X2','X7')]
    if best and best!='L1':
        focus.insert(0,('L1',best))
    lines.extend(('### 逐份换选和路径代价',''))
    _table(lines,('对照','数据','贡献','固定 ΔB','换选 ΔB','固定 ΔH','换选 ΔH','恢复对变化'),
           ((a+'→'+b,r['data_seed'],_sgn(r['contribution'],5),_sgn(r['fixed_r2']),_sgn(r['switch_r2']),
             _sgn(r['fixed_hidden_paths'],2),_sgn(r['switch_hidden_paths'],2),_changes(r))
            for a,b in focus for r in details[a,b]))


def _changes(r):
    if not (s.finite(r.get('K')) and s.finite(r.get('old_K'))):
        return '—'
    return '、'.join(('新增' if r['recovered_'+p] else '失去')+p.replace('_','–')
                    for p in PAIRS if r['recovered_'+p]!=r['old_recovered_'+p]) or '不变'


def _diagnostics(lines,tables):
    lines.extend(('## 交互、结构与单次失败','',
                  '三对变量为 5–6、7–8、9–10。每对四角使用相同后验抽样，各角先求均值再差分。'
                  '未中心化真差分平方和为零时记缺失，三对均可评才计算 K。四角分严格大于 0.5 计恢复。'
                  '每格为池内至少有一个符合的池数 / A 选中符合模型的池数。联合要求同一模型 B ≥ 0.90 且 K = 3。'
                  '变量选齐与恢复列为五个胜者中各对的次数。'))
    _table(lines,('配置','K ≥ 2','K = 3','联合','选齐 5–6/7–8/9–10','恢复 5–6/7–8/9–10','胜者 K 可评','精确支持','FP','FN'),
           ((r['name'],*(f"{r['pool_any_'+x]} / {r['chosen_'+x]}" for x in ('k2','k3','joint')),
             *('/'.join(str(r['chosen_'+x+p]) for p in PAIRS) for x in ('both_','recovered_')),
             r['chosen_K_n'],r['chosen_exact'],fmt(r['chosen_fp_mean']),fmt(r['chosen_fn_mean']))
            for r in tables['overview.csv']))
    lines.extend(('H 先逐抽将两层活跃数相乘再取均值，稀疏率为 1 − H/400。'
                  '单次主成功要求训练完整、B 信号分为正、结构可核实、整网没有同时全开，'
                  '至少一抽连通且 B 均值预测的行间总体标准差 ≥ 0.0001。'
                  '以下各列可重叠，未知与未完成保留在 25 次分母中。',''))
    _table(lines,('配置','非正分','未完成','近常数','全输入','全隐藏','整网全开','空层','隐藏空层','断路','未知','数值故障'),
           ((r['name'],*(r[k] for k in s.DIAGNOSTICS)) for r in tables['failures.csv'] if r['subset']=='all'))


def _cost(lines,tables,q):
    lines.extend(('## 计算成本与复核','',
                  f"批次 `{RUN}` 共 {q['runs']} 个候选。复用 {q['history_runs']} 个旧终点，"
                  f"核对 {q['history_decisions']} 个旧选择。新终点 {q['new_runs']} 个，"
                  f"锁定 {q['new_decisions']} 个新选择，空池 {q['missing_pools']} 个。"
                  f"正式计划 {q['planned_updates']:,} 次更新，实际 {q['updates']:,} 次。",'',
                  '历史终点不重复计费。没有可直接恢复的历史优化器状态，前缀均从初始模板运行。'
                  '50 个 X1/X6、X2/X7 共享前缀各计一次，75 个对应 A5、B2、B3 的前缀分别用于 X3、X4、X5。'
                  '表中小时数为各任务时长相加，前缀和续训分列，预检、排队和未完成尝试时间不计入正式训练时间。'))
    def cost(n,rows):
        def total(k):
            return fsum(r.get(k) or 0 for r in rows)
        return (n,len(rows),int(total('planned_updates')),int(total('updates')),s.count(rows,'numeric_failure'),
                int(total('prior_attempts')),int(total('replay_prior_attempts')),
                *(fmt(total(k)/3600) for k in ('train_s','diag_s','score_s','replay_s')))
    _table(lines,('阶段','任务','计划步','实际步','数值故障','拟合重试','重放重试','训练 h','诊断 h','末评 h','重放 h'),
           [cost('前缀',tables['prefixes.csv']),cost('续训',tables['resources.csv'])])
    lines.extend(('每份数据单独五选一。完整 2,000 步、无数值故障、A 预测和损失有限才入选。'
                  '使用独立 500 抽自然门均值，按未舍入 float64 MSE 与原始 r 升序锁定。'
                  '所有新选择锁定后再评 B 和真支持，整网过密或低分不换选。','',
                  '验证 A 含方差 1 的噪声。固定预测器在独立新样本上的期望 MSE 等于 1 加信号误差。'
                  '实际 A 参与选择，不能减一推算 B 误差，MSE 大于 1 也不判失败。'
                  'mse_a_constant 与 a_r2 使用 A 样本均值，q_a 使用训练均值。'
                  'B 逐份以真实函数的离均差平方和归一，空池或不可评时完整五份均值留缺。','',
                  '[总表](overview.csv) · [候选](candidates.csv) · [选择](choices.csv) · [逐次结果](runs.csv) · '
                  '[失败明细](failures.csv) · [前缀](prefixes.csv) · [续训](resources.csv) · '
                  '[四角](interactions.csv.gz) · [轨迹](dynamics.csv.gz)','',
                  '原始预测和断点留在 MSI。逐次结果的 prediction_path 相对 `~/NFlow/msi_bnn/`，'
                  '可按每个编号定位 a.npz、arrays.npz 等文件。'))


def render(out,tables,summary,pilot=False):
    plots.render(out,tables,pilot)
    if pilot:
        lines=['# GH175 非正式预检','',
               f"压缩步数，{summary['prefixes']} 个前缀、{summary['new_runs']} 个分支，仅核验接续和读出。"]
    else:
        lines=['# GH175 · DSS-LVR 初值、学习率与输入门槛的交叉比较','']
        rows=tables['overview.csv']
        best=_overview(lines,rows)
        contrasts={(r['baseline'],r['name']):r for r in tables['paired_summary.csv'] if r['data_seed'] is None}
        details={k:[r for r in tables['by_data.csv'] if (r['baseline'],r['name'])==k] for k in s.CONTRASTS}
        _direction(lines,contrasts,details)
        _retention(lines,tables)
        _pairs(lines,contrasts)
        _factorial(lines,tables['factorial.csv'])
        _attribution(lines,details,best)
        _diagnostics(lines,tables)
        _cost(lines,tables,summary)
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
