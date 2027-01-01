"""Chinese GH425 report generated from post-lock tables only."""
from math import fsum
from ..gh103.plots import fmt
from ..gh103.stats import selected
from ..u_init.stats import PAIRS
from . import plots, design as d
from .stats import avg, count, finite, diff


def _sgn(v,n=4):
    return f'{v:+.{n}f}' if finite(v) else '—'


def _table(lines,header,rows):
    lines.extend(('', '| '+' | '.join(header)+' |','|:---|'+'---:|'*(len(header)-1)))
    lines.extend('| '+' | '.join('—' if x is None else str(x) for x in row)+' |' for row in rows)
    lines.append('')


def _setting(r):
    if r['group']=='A':
        return {'A1':'abs(m)','A2':'m + 0.05','A3':'m + 0.10','A4':'m + 0.15','A5':'abs(m) + 0.05'}[r['name']]
    if r['group']=='B':
        return f"Base {r['base_lr']:g}，MADE {r['made_lr']:g}"
    if r['group']=='C':
        return 'b = '+_sgn(r['cutoff'],2)
    return '原始 L1'


def _advice(lines,rows,base):
    for group,title in (('A','初始化'),('B','学习率'),('C','输入门槛')):
        available=[r for r in rows if r['group']==group and finite(r['delta_r2'])]
        best=max(available,key=lambda r:r['delta_r2'],default=None)
        start=f"- **{group}　{title}**　"
        if not best:
            lines.append(start+'缺少可与 L1 完整配对的五份结果，暂保留 L1。')
            continue
        name=best['name']
        if best['delta_r2']>0:
            action=f'建议保留 {name}（{_setting(best)}）供后续确认'
        else:
            action=f'建议沿用 L1。改动中均值最高的 {name}（{_setting(best)}）未超过基准'
        note={'A1':'A1 为历史事后重组。','C5':'C5 是此前已观察过的 2B。'}.get(name,'')
        lines.append(start+action+f"。五选一平均 R² 为 {fmt(best['chosen_r2_mean'],4)}"
                     f"（{_sgn(best['delta_r2'])}），单次成功 {best['corrected']}/25"
                     f"（新增 {best['gained']}、损失 {best['lost']}），"
                     f"胜者 K=3 有 {best['chosen_k3']}/5，平均隐藏路径变化 "
                     f"{_sgn(diff(best['chosen_hidden_paths_mean'],base['chosen_hidden_paths_mean']),1)}。"+note)
    lines.extend(('',f"同一 L1 的五选一均值为 {fmt(base['chosen_r2_mean'],4)}，单次成功 {base['corrected']}/25，"
                  f"胜者 K=3 有 {base['chosen_k3']}/5，平均隐藏路径 {fmt(base['chosen_hidden_paths_mean'])}。"
                  '建议依据五份完整均值，差异限于反复使用的开发数据。各方向单独训练，联合效果仍未知。',''))


def _overview(lines,rows):
    lines.extend(('## 同一基准下的配置比较','',
        '每份数据用独立 500 抽自然门预测的未舍入验证 A 均方误差选一条完整轨迹，平局取较小原编号。'
        '锁定后分别计算测试 B 的信号 R²，再给五份数据相同权重。负分和失败胜者照计。'
        '空池或不可评时五份均值留空，另列已评分子集。','',
        'L1 用原始 m、Base 3×10⁻⁴、MADE 2×10⁻⁵ 和零门槛。每行只改“变动”所列参数。'
        '“成功均值”仅限单次成功子集。胜者联合达标要求同一模型 R² ≥ 0.90 且 K = 3。'))
    _table(lines,('配置','变动','来源','单次成功','成功均值','胜者成功','可评','五份均值','Δ L1','≥.8','K≥2','K=3','联合','路径','稀疏率'),
           ((r['name'],_setting(r),{'L1':'GH500','A1':'历史重组','C5':'旧 2B'}.get(r['name'],'续训' if r['group']=='C' else '从头'),
             f"{r['corrected']}/{r['planned']}",fmt(r['success_r2'],4),f"{r['chosen_corrected']}/{r['planned_choices']}",
             f"{r['chosen_r2_n']}/{r['planned_choices']}",fmt(r['chosen_r2_mean'],4),_sgn(r['delta_r2']),
             r['chosen_r80'],r['chosen_k2'],r['chosen_k3'],r['chosen_joint'],fmt(r['chosen_hidden_paths_mean']),
             f"{r['chosen_hidden_sparsity_mean']:.1%}" if finite(r['chosen_hidden_sparsity_mean']) else '—') for r in rows))
    for r in rows:
        if not r['complete']:
            lines.append(f"- {r['name']} 可评均值 {fmt(r['available_r2_mean'],4)}，有效 {r['chosen_r2_n']}/5，"
                         f"空池 {r['missing_pools']}。")
    lines.extend(('', '主成功要求完整可评、R² > 0、结构可核实、整网未同时全选、至少一抽有完整通路，'
                  '且 B 预测均值在行间的总体标准差 ≥ 10⁻⁴。隐藏路径先逐抽相乘两个隐藏层开启数再平均，'
                  '容量 400。四角预测先按抽样求均值再差分，每对用未中心化真差分平方和归一。'
                  '三对分数均可评才统计 K，严格大于 0.5 才计恢复。','',
                  '[总表](overview.csv) 同时列出全体、池内曾出现、A 选中的阈值达标数，'
                  '并区分交互两列选齐与实际恢复。[每个启动](runs.csv) 保留 TP、FP、FN、精确支持与层宽。',''))


def _contrast(rows,b,a):
    return diff(rows[b]['chosen_r2_mean'],rows[a]['chosen_r2_mean'])


def _initialization(lines,rows,contrasts):
    lines.extend(('## A　正移是否更容易学到有效函数','',
                  '![输入阈值初值及表现](initialization.svg)','',
                  'A1 先按原始符号选取 11 条 GH500 正端和 14 条 GH103 翻转正端，随后在每份数据内重新五选一。'
                  '它与 L1 共享 11 条轨迹。初始变分均值的变动保留了原先验和抽样方差。'))
    _table(lines,('设置','初值均值 ± SD','正值','输入全选','输入全关','断路','平均 FN','胜者 K≥2','胜者精确支持'),
           ((n,fmt(rows[n]['tau0_mean'],3)+' ± '+fmt(rows[n]['tau0_sd'],3),rows[n]['positive'],
             *(rows[n][k] for k in ('all_input','empty','no_route')),fmt(rows[n]['fn_mean']),
             rows[n]['chosen_k2'],rows[n]['chosen_exact']) for n in ('L1',*d.INIT)))
    lines.append('逐项对照同时列出 25 次启动中改变成功状态的数量与选模后的均值差。A3 和 A5 的位置与离散度均会变化。')
    def changes(a,b):
        row=contrasts[a,b]
        return (a+' → '+b,row['gained'],row['lost'],row['both'],_sgn(row['both_delta_r2']),_sgn(_contrast(rows,b,a)))
    _table(lines,('对照','新增成功','损失成功','双成功','双成功 ΔR²','五选一 ΔR²'),
           (changes(a,b) for a,b in (('L1','A1'),('L1','A2'),('A2','A3'),('A3','A4'),('A1','A5'),('A3','A5'))))


def _rates(lines,rows,dynamics):
    lines.extend(('## B　相对速度与绝对步长','',
                  '![比值、两种 MADE 步长与更新](learning_rates.svg)',''))
    v1,v2=_contrast(rows,'B5','L1'),_contrast(rows,'B7','B6')
    direction=('两种尺度方向相同' if v1*v2>0 else '两种尺度未呈现相同的非零方向') if finite(v1) and finite(v2) else '配对不完整'
    lines.extend((f'比值 15 → 30 时，MADE 为 2×10⁻⁵ 的 L1 → B5 改变 {_sgn(v1)}，'
                  f'为 1×10⁻⁵ 的 B6 → B7 改变 {_sgn(v2)}，{direction}。'
                  f'比值不变而两组步长减半时，L1 → B6 改变 {_sgn(_contrast(rows,"B6","L1"))}，'
                  f'B5 → B7 改变 {_sgn(_contrast(rows,"B7","B5"))}。固定 Base 的 L1 → B7 改变 '
                  f'{_sgn(_contrast(rows,"B7","L1"))}。这些差异限于相同的 2,000 步预算。','',
                  '下表按 4,096 抽列出各时点的 Base 位置、Flow 位置和 Flow 减 Base。'
                  '位置取输入 V 均值减共享阈值。该分解无法单独测量每组梯度的贡献。'
                  'L1 仅使用逐抽门与 GH500 一致的 GH103 原始前缀探针，旧档缺项标为 —。'))
    names=('B1','B2','B3','L1','B4','B5','B6','B7')
    by={}
    for z in dynamics:
        if z['draws']==64:
            by.setdefault((z['name'],z['step']),[]).append(z)
    at=lambda n,s:by.get((n,s),[])
    def position(n,s):
        return ' / '.join(fmt(avg(at(n,s),'high_x_'+key),3) for key in ('base_c','flow_c','flow_drift'))
    _table(lines,('设置','比值','0','225','375','400','375 → 400 全选','400 平均 PIP','400 平均幅度','400 通路率'),
           ((n,fmt(rows[n]['ratio'],0),*(position(n,s) for s in (0,225,375,400)),
             ' → '.join(f"{sum(r['x_pip_n']==200 for r in at(n,s))}/{len(at(n,s))}" for s in (375,400)),
             *(fmt(avg(at(n,400),k),3) for k in ('x_pip_mean','x_amp','path_rate'))) for n in names))
    lines.append('下表为同一 64 抽自然门口径的训练 / 验证 A 平均误差。比较第 1,000 到 2,000 步的同一启动，'
                 '分别列出两者均降、训练降且验证升、以及第 400 步已全选且末步仍全选的次数。')
    def late(n):
        metrics=[]
        for s in (1000,1500,1750,2000):
            metrics.append(' / '.join(fmt(avg(at(n,s),k),3) for k in ('train_mse','a_mse')))
        full={r['run_seed'] for r in at(n,400) if r['x_pip_n']==200}
        early={r['run_seed']:r for r in at(n,1000)}
        both=gap=complete=persist=0
        for v in at(n,2000):
            persist+=v['run_seed'] in full and v['x_pip_n']==200
            prev=early.get(v['run_seed'],{})
            train,a=(diff(v.get(k),prev.get(k)) for k in ('train_mse','a_mse'))
            if finite(train) and finite(a):
                complete+=1
                both+=train<0 and a<0
                gap+=train<0 and a>0
        return (n,*metrics,f'{both}/{complete}',f'{gap}/{complete}',persist,fmt(rows[n]['corrected'],0))
    _table(lines,('设置','1,000','1,500','1,750','2,000','两者均降','训练降验证升','两时点全选','单次成功'),map(late,names))
    lines.extend(('首步、225/226、375/376 与末步的实际两组步长、W₁ 半步位移、裁剪前梯度与区间裁剪率见'
                  '[探针](dynamics.csv.gz)。B6 和 B7 的 W₁ shift 名义步长为 5×10⁻⁶。'
                  '末评 500 抽与诊断 64 抽分列。',''))


def _cutoffs(lines,rows,release,contrasts):
    lines.extend(('## C　输入门槛与函数恢复','',
                  '![有符号门槛与各数据集表现](cutoffs.svg)','',
                  '第 375 步在同一批 64 抽上比较自然门，训练前向仍强制输入开。'
                  '输入事件逐抽要求 V − τ > b，幅度取 SmoothStep(V − τ − b)。'
                  '即时差与随后 1,625 次更新后的差异分列。C5 取 GH103 旧 2B。'))
    def rec(n):
        r=rows[n]
        imm=selected(release,name=n,available=True)
        z=contrasts['L1',n]
        return (n,_sgn(r['cutoff'],2),len(imm),*(_sgn(avg(imm,'delta_'+k),4) for k in
               ('pip','x_amp','x_pip_n','path_rate','hidden_paths')),fmt(r['fn_mean']),
               _sgn(z['delta_r2']),_sgn(z['both_delta_r2']),_sgn(r['delta_r2']),r['switched'])
    _table(lines,('配置','b','同抽','ΔPIP','Δ幅度','Δ入选','Δ通路率','Δ隐藏路径','末步 FN','同号 ΔR²','双成功 ΔR²','胜者 ΔR²','换选'),
           map(rec,d.CUTOFFS))
    for label,names in (('负向',('C1','C2')),('小幅正移',('C3','C4','C5')),('较大正移',('C6','C7'))):
        complete=[rows[n] for n in names if rows[n]['complete']]
        if complete:
            v=max(complete,key=lambda r:r['chosen_r2_mean'])
            lines.append(f"- {label}中均值最高为 {v['name']}，相对 L1 {_sgn(v['delta_r2'])}，"
                         f"胜者平均漏选数变化 {_sgn(diff(v['chosen_fn_mean'],rows['L1']['chosen_fn_mean']),2)}。")
    lines.append('')


def _winners(lines,rows,details,contrasts):
    lines.extend(('## 平均分改变在哪里','',
                  '以下每行比较相同编号的全部启动、双成功子集和五选一胜者。'
                  '固定项把改动作用于原胜者，换选项在改动后的配置内比较新旧胜者编号。'
                  '两项在同一数据内相加得到实际变化。任一项缺失时仍保留可评的总体差。'))
    def row(n):
        z=contrasts['L1',n]
        data=selected(details,name=n)
        def complete(k):
            return avg(data,k) if len(data)==5 and all(finite(x[k]) for x in data) else None
        return (n,z['gained'],z['lost'],z['both'],z['scored_pairs'],_sgn(z['delta_r2']),_sgn(z['both_delta_r2']),
                rows[n]['switched'],_sgn(complete('fixed_r2')),_sgn(complete('switch_r2')),_sgn(rows[n]['delta_r2']),
                _sgn(complete('fixed_hidden_paths'),1),_sgn(complete('switch_hidden_paths'),1))
    _table(lines,('配置','获','失','双成功','可评对','同号 ΔR²','双成功 ΔR²','换选','固定 ΔR²','换选 ΔR²','总 ΔR²','固定 Δ路径','换选 Δ路径'),
           (row(n) for n in d.ALL if n!='L1'))
    lines.extend(('下表按数据列出五份贡献。每项等于该份胜者 R² 差除以 5，未按改善份数修正。'
                  '最后两列分别显示该份中绝对贡献最大的变化所涉及的启动，以及同一新胜者编号相对 L1 的交互恢复变化。',''))
    def explain(z):
        if not z or not finite(z['new_id_delta_K']):
            return '—'
        changes=[]
        for p in PAIRS:
            old=z.get('old_at_new_recovered_'+p)
            new=z.get('recovered_'+p)
            if old!=new:
                changes.append(('+' if new else '−')+p.replace('_','–'))
        return '、'.join(changes) or '相同'
    def contribution(n):
        values=sorted(selected(details,name=n),key=lambda z:z['data_seed'])
        z=max((r for r in values if finite(r['contribution'])),key=lambda r:abs(r['contribution']),default={})
        label=f"{z['old_run_seed']} → {z['run_seed']}" if z else '—'
        return (n,*(_sgn(r['contribution'],5) for r in values),label,explain(z))
    _table(lines,('配置',*map(str,d.CONFIRM),'最大绝对贡献对应启动','新编号同号比较'),
           (contribution(n) for n in d.ALL if n!='L1'))
    lines.extend(('[逐份对照](by_data.csv) 并列原胜者、新胜者及交叉读取相同编号的两条候选，'
                  '含信号分、恢复对数、每对交互与隐藏路径。[逐启动](paired.csv) 和 [配对汇总](paired_summary.csv) '
                  '保留双成功条件与完整可评对的差别。',''))


def render(out,tables,summary,pilot=False):
    plots.render(out,tables)
    lines=['# GH425　DSS-LVR 单因素实验','']
    if pilot:
        lines.append(f"非正式预检，共 {summary['runs']} 条压缩预算轨迹，数值失败 {summary['numeric_failures']}。"
                     '独立种子不进入正式分析。')
    else:
        overview=tables['overview.csv']
        rows={r['name']:r for r in overview}
        contrasts={(v['baseline'],v['name']):v for v in tables['paired_summary.csv'] if v['data_seed'] is None}
        _advice(lines,overview,rows['L1'])
        _overview(lines,overview)
        _initialization(lines,rows,contrasts)
        _rates(lines,rows,tables['dynamics.csv.gz'])
        _cutoffs(lines,rows,tables['immediate.csv'],contrasts)
        _winners(lines,rows,tables['by_data.csv'],contrasts)
        costs=tables['resources.csv']
        lines.extend(('## 执行与复核','',
            f"共 {summary['runs']} 个候选位置、{summary['physical_runs']} 条不同轨迹，其中复用 {summary['history_runs']} 条。"
            f"验证 A 决定 {summary['decisions']} 个，含 {summary['new_decisions']} 个新增、"
            f"{summary['history_decisions']} 个旧锁和 {summary['recombined_decisions']} 个历史重组，"
            f"空池 {summary['missing_pools']} 个。历史三行逐一核对成功数、胜者编号、平均分及平均隐藏路径。",'',
            f"新增 {summary['new_runs']} 条，计划更新 {summary['planned_updates']:,} 次，实际 {summary['updates']:,} 次，"
            f"数值失败 {summary['numeric_failures']} 条。资源表只计新轨迹，时间为各任务耗时之和。"))
        def cost(group):
            records=selected(costs,group=group)
            total=lambda k:fsum(r.get(k) or 0 for r in records)
            return (group,len(records),int(total('planned_updates')),int(total('updates')),count(records,'numeric_failure'),
                    int(total('prior_attempts')),int(total('replay_prior_attempts')),
                    *(fmt(total(k)/3600) for k in ('train_s','diag_s','score_s','replay_s')))
        _table(lines,('方向','新增','计划','实际','数值失败','拟合重试','重放重试','训练 h','诊断 h','末评 h','重放 h'),map(cost,d.GROUPS))
        lines.extend(('[候选及排序](candidates.csv) · [选择决定](choices.csv) · [失败与结构标志](failures.csv) · '
                      '[成本](resources.csv) · [门槛即时差](immediate.csv) · [四角得分](interactions.csv.gz)','',
                      '五份数据是重复使用的开发样本，每份的五次启动共享同一数据。'
                      '本轮配置间比较不能替代独立泛化验证。'))
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
