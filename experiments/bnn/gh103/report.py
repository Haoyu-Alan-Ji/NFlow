"""Chinese research note generated from the same rows as the returned CSVs and SVGs."""
from . import plots
from .stats import aggregate, count, finite, mean, selected, transitions


def fmt(x,n=4):
    return f'{x:.{n}f}' if finite(x) else '—'


def table(lines, header, rows):
    lines.append('| '+' | '.join(header.split())+' |')
    lines.append('|'+'---|'*len(header.split()))
    for row in rows:
        lines.append('| '+' | '.join('—' if x is None or x=='' else str(x) for x in row)+' |')
    lines.append('')


def outcomes(lines, groups):
    def summary(label, block):
        s = aggregate(block)
        return (label,s['planned'],s['scorable'],s['missing'],s['corrected'],fmt(s['r2_mean']),
                s['r70'],s['r80'],s['r90'],s['K_n'],' / '.join(str(s[f'K_eq_{i}']) for i in range(4)),
                s['k2'],s['k3'],s['joint'],s['failure_reasons'])
    table(lines,'样本 计划 可评 缺失 成功 R² ≥.70 ≥.80 ≥.90 K可评 K为0/1/2/3 K≥2 K=3 联合 主失败原因',
          [summary(*pair) for pair in groups])


def transition_table(lines, blocks):
    def result(label, data, sign):
        a = transitions(data, sign)
        prefix = 'pos_minus_neg_' if sign else 'delta_'
        return (label, a['planned'], a['paired'], a['unmatched'], a['gain'], a['loss'], a['both'],
                a['neither'], fmt(a['effect']), a[prefix+'r2_n'], fmt(a[prefix+'r2_mean']),
                fmt(a[prefix+'c375_mean']))
    table(lines,'比较 计划 配对 排除 败→胜 胜→败 双胜 双败 成功率差 分数配对 ΔR² Δc₃₇₅',
          [result(*block) for block in blocks])


def pair_line(label,rows,sign=False):
    r = transitions(rows,sign)
    return (f"{label}为 {r['both']+r['loss']}→{r['both']+r['gain']}（配对 {r['paired']}/{r['planned']}，"
            f"新增 {r['gain']}，失去 {r['loss']}）")


def seeds(rows):
    return '、'.join(str(r['run_seed']) for r in rows) or '无'


def original(lines, past, pairs, dynamics):
    lines.extend(['## 初始阈值与成功频率',''])
    groups = []
    for label, key, predicate in (('初值正','tau0',lambda v:v>0),('初值负','tau0',lambda v:v<0),
                                  ('375 步入选 0–1','inputs375',lambda v:v<=1),
                                  ('375 步入选 157–200','inputs375',lambda v:v>=157)):
        group = [r for r in past if finite(r.get(key)) and predicate(r[key])]
        groups.append((label, group))
    lines.append('旧 L1 用真实基底均值和旧档自然门 64 抽重算。精确初值取自原始流重建，375 步高精度读出仅附在与旧档一致的前缀上。')
    lines.append('')
    outcomes(lines,groups)
    extrema = []
    for s in sorted({r['target_data_seed'] for r in past}):
        block = selected(past,target_data_seed=s)
        valid = sorted((r for r in block if finite(r.get('tau0'))),key=lambda r:r['tau0'])
        def cell(r):
            return f"{r['run_seed']} / {fmt(r['tau0'])} / {int(r['corrected'])}"
        if valid:
            extrema.append((s,len(valid),cell(valid[0]),cell(valid[-1])))
    table(lines,'数据 初值可核 最低端（流/初值/成功） 最高端（流/初值/成功）', extrema)
    lines.extend([f"初值为正仍失败的启动有 {seeds(selected(groups[0][1],corrected=False))}，"
                  f"初值为负仍成功的有 {seeds(selected(groups[1][1],corrected=True))}。"
                  f"低入选组失败 {seeds(selected(groups[2][1],corrected=False))}，"
                  f"高入选组成功 {seeds(selected(groups[3][1],corrected=True))}。"
                  "每份数据的极值也是事后比较，初值相关性不能确定临界点。",''])
    datasets = sorted({p['target_data_seed'] for p in pairs})
    blocks = [('原批→取反',pairs,False),('负→正',pairs,True)]
    blocks += [(str(s)+' 负→正',selected(pairs,target_data_seed=s),True) for s in datasets]
    transition_table(lines,blocks)
    zero = selected(pairs,original_sign='zero')
    lines.extend([f"正负比较的分母只含实际有方向且已配对的启动。原值恰为零 {len(zero)} 次。"
                  f"正端独胜 {seeds(selected(pairs,sign_transition='0→1'))}，"
                  f"负端独胜 {seeds(selected(pairs,sign_transition='1→0'))}。"
                  "初值独立等方差时，阈值占共同初值方差 200/201，这一比例不能解释失败率。",'',
                  '![初值与成败、共同偏移及恢复高度](thresholds.svg)','',
                  '### 共同方向从何时开始分化','',
                  '下表按最终成败回看原前缀和取反组。c 为 64 抽均值，括号内为 4,096 抽均值。'
                  '基底与 Flow 的差取平移前的值。旧终点无高精度 400 步，保留缺口。',''])
    values = []
    for g,label in (('prefix','原前缀'),('1','初值取反')):
        block = selected(dynamics,group=g,readout='natural',draws=64)
        for step in (0,100,225,300,375,376,400):
            rows = selected(block,step=step)
            if not rows:
                continue
            for status in (True,False):
                subset = selected(rows,corrected=status)
                def value(key):
                    return fmt(mean(r.get(key) for r in subset))
                values.append((label,step,'成功' if status else '失败',len(subset),
                               value('x_base_c'),value('x_flow_drift'),
                               value('x_c')+' ('+value('high_x_c')+')',value('x_c_z'),
                               value('x_local_sd'),value('x_pip_mean'),value('x_pip_n'),value('high_x_selected'),
                               value('signal_pip'),value('noise_pip')))
    table(lines,'组 步 终点 n 基底 Flow减基底 c（高精度） c/s 局部SD PIP 入选 高精度入选 真列PIP 噪声PIP',values)
    mc = selected(dynamics,group='prefix',readout='natural',draws=64,step=375)
    valid = [r for r in mc if finite(r.get('mc_gap_selected'))]
    discordant = [r for r in valid if r['x_c']*r['high_x_c'] < 0]
    lines.extend([f"原前缀 375 步的两档抽样可比 {len(valid)}/{len(past)}，共同均值异号 {len(discordant)} 次。"
                  f"入选计数不同 {sum(r['mc_gap_selected']!=0 for r in valid)} 次，"
                  f"平均绝对差 {fmt(mean(abs(r['mc_gap_selected']) for r in valid),2)} 列。"
                  "连续变化经 PIP 严格过半后可能放大，64 抽和高精度的差异含 MC 波动。"
                  "强制输入期的似然不依赖最终输入潜变量，独立先验下该部分的精确目标仍为先验。"
                  "Flow 和基底分布的差异不能直接归给特定参数梯度。",'',
                  '![按启动分列的共同方向](common.svg)',''])


def release(lines, pairs, immediate):
    lines.extend(['## 输入释放前的两个干预','',
                  '2A 在最后一层 Flow 后加固定平移，门槛仍为零。2B 保留原分布，'
                  '每抽以 m > 0.05 决定开启，连续幅度用 g(m−0.05)。隐藏门不变，两项干预独立。',''])
    blocks = []
    for g in ('2A','2B'):
        rows = selected(pairs,group=g)
        blocks.append((g,rows,False))
        if g=='2A':
            for label,direction in (('正','positive'),('负','negative'),('零','zero'),('缺失','missing')):
                block = selected(rows, original_c_direction=direction)
                if block:
                    blocks.append((g+' 原 c '+label,block,False))
        for s in sorted({p['target_data_seed'] for p in rows}):
            blocks.append((g+' '+str(s),selected(rows,target_data_seed=s),False))
    transition_table(lines,blocks)
    for g in ('2A','2B'):
        block = selected(pairs,group=g)
        lines.extend([f"{g} 从失败转成功的流为 {seeds(selected(block,transition='0→1'))}，"
                      f"从成功转失败的流为 {seeds(selected(block,transition='1→0'))}。"
                      f"分数降低 {sum(finite(p.get('delta_r2')) and p['delta_r2']<0 for p in block)} 次。",''])
    checks = [r for r in immediate if finite(r.get('c_hat'))]
    def maxerr(key):
        return fmt(max((abs(r[key]) for r in checks if finite(r.get(key))),default=None),8)
    lines.extend([f"2A 的方向分层按原状态 4,096 抽 c 的符号，平移量按另一路 16,384 抽估计。"
                  f"已核验 {len(checks)} 次，估计值距零不超过两个标准误 {count(checks,'near_zero')} 次。"
                  f"独立同抽核验的最大绝对反号残差 {maxerr('flip_residual')}，"
                  f"局部差异、中心化波动、协方差和强制预测最大误差依次为 "
                  f"{maxerr('local_error')}、{maxerr('centered_error')}、{maxerr('covariance_error')} 和 {maxerr('forced_error')}。"
                  "精确均值下，标准正态先验期望二次项和释放前期望 ELBO 不变。"
                  "有限抽样的先验差和标准误见 [即时表](immediate.csv)。配对变化不能证明完全中介。",''])
    rows = selected(immediate, group='2B', available=True)
    def avg(k):
        return fmt(mean(r.get(k) for r in rows))
    lines.extend([f"2B 在继续训练前有 {len(rows)} 个同抽对照。平均 PIP {avg('before_pip')}→{avg('after_pip')}，"
                  f"入选数 {avg('before_x_pip_n')}→{avg('after_x_pip_n')}，"
                  f"幅度 {avg('before_x_amp')}→{avg('after_x_amp')}，"
                  f"通路比例 {avg('before_path_rate')}→{avg('after_path_rate')}，"
                  f"B 预测差的均方根均值为 {avg('pred_rmse')}。"
                  "即时变化与后续 1,625 次更新的结果分开解释，入选数下降本身不足以说明优化改善。",'',
                  '![同抽门与末步结构代价](release.svg)',''])


def transfer(lines, runs, old, pairs):
    lines.extend(['## H2 的高恢复能否迁移','',
                  '3A 每条训练流从头在 9320 训练。3B 让两个历史高分流分别迁往其余四份数据。'
                  '原 9320 的五条只用于参照。方向为原数据到新数据。',''])
    blocks, summaries = [], []
    for g in ('3A','3B'):
        pp = selected(pairs,group=g)
        block = selected(runs,group=g)
        key = 'source_data_seed' if g=='3A' else 'run_seed'
        blocks.append((g,pp,False))
        for s in sorted({r[key] for r in pp}):
            blocks.append((g+' '+str(s),selected(pp,**{key:s}),False))
        by_seed = {r['run_seed']:r for r in old}
        for side in ('原端','新端'):
            sample = [by_seed[r['run_seed']] if side=='原端' else r for r in block]
            both = [r for r,p in zip(sample,pp,strict=True) if p['transition']=='1→1']
            for label,rows in (('全体',sample),('成功',selected(sample,corrected=True)),('双胜',both)):
                summaries.append((g+' '+side+' '+label,rows))
    transition_table(lines,blocks)
    lines.extend(['3B 的原端按配对重复列示，来自两条历史流。双胜要求两端均成功，成功子集只要求本端成功。',''])
    outcomes(lines,summaries)
    metrics = []
    for label,rows in summaries:
        a = aggregate(rows)
        metrics.append((label,a['planned'],a['K_n'],*(fmt(a[k+'_mean'],3) for k in
                         ('K','worst_int','r2_int_5_6','r2_int_7_8','r2_int_9_10')),a['exact'],
                        *(f"{a['both_recovered_'+k]}/{a['both_scored_'+k]}" for k in ('5_6','7_8','9_10'))))
    table(lines,'样本 条数 K可评 K 最弱 5–6 7–8 9–10 精确支持 选齐且恢复/选齐可评5–6 7–8 9–10',metrics)
    for g in ('3A','3B'):
        sample = selected(runs,group=g)
        hits = [r for r in sample if r.get('both_7_8') and finite(r.get('r2_int_7_8'))]
        miss = [r for r in hits if r['r2_int_7_8']<=.5]
        detail = '、'.join(f"{r['run_seed']}→{r['target_data_seed']}" for r in miss) or '无'
        lines.extend([f"{g} 选齐 7、8 且可评的 {len(hits)} 条中，恢复 {len(hits)-len(miss)} 条。"
                      f"选齐仍未恢复的流与目标数据为 {detail}。",''])
    lines.extend(['![迁移双向配对和原五次参照](transfer.svg)','',
                  '跨数据时，训练、验证 A、测试 B、真值和替代列一起变化，分差含测试样本波动。'
                  '迁移的是包括训练 MC 的整套随机条件，未拆分随机源。9325、9329 由历史高分选出，'
                  '不能据此估计任意新启动的成功概率。L1 与 H2 的网络和 GH 窗口都不同。',''])


def render(out,tables,summary,pilot=False):
    plots.render(out,tables)
    lines = ['# DSS-LVR BNN 共享阈值与 9320 高恢复案例','']
    runs, past, pairs = tables['runs.csv'],tables['reference.csv'],tables['paired.csv']
    l1,h2 = selected(past,group='L1'),selected(past,group='H2')
    if pilot:
        lines.extend(['独立压缩步数预检。每组一条非正式轨迹，不用于研究判断。',''])
    else:
        p1,pa,pb = (selected(pairs,group=g) for g in ('1','2A','2B'))
        a,b = selected(runs,group='3A'),selected(runs,group='3B')
        reference_a = [r for r in h2 if r['target_data_seed'] != 9320]
        a_hits,b_hits = count(a,'joint'),count(b,'joint')
        lines.extend(['## 哪些干预改变了成功次数','',
                      f"历史 L1 主成功 {count(l1,'corrected')}/{len(l1)}。"
                      + '，'.join([pair_line('初值从负端变到正端',p1,True),
                                  pair_line('释放前翻转共同均值',pa),pair_line('逐抽门槛提高至 0.05',pb)])+'。','',
                      '## 9320 的高恢复能否随数据或启动迁移','',
                      f"以同一模型 R² ≥ 0.90 且三对全部恢复为联合达标。迁入 9320 的新流达标 {a_hits}/{len(a)}，"
                      f"这些流在原数据上达标 {count(reference_a,'joint')}/{len(reference_a)}。"
                      f"两条高分流迁出后达标 {b_hits}/{len(b)}，"
                      + '、'.join(f"{s} 为 {count(selected(b,run_seed=s),'joint')}/4" for s in (9325,9329))+'。'
                      + ('新流也能在 9320 达到高恢复。' if a_hits else '本轮新流未在 9320 复现联合达标。')
                      + ('原高分流在其他数据上也出现过高恢复。' if b_hits else '迁出后未观察到联合达标。')
                      + '数据与训练流的匹配仍可能起作用。只有五份开发数据，重复使用同一流或 9320 不能增加独立数据数。',''])
    lines.extend(['## 单次结果与验证 A 的实际选择','',
                  '信号分包含负值，均值仅用可评分数。主成功要求完整可评、R² 严格为正、结构已核实、'
                  '未整网全选、至少一抽有完整路径且 B 预测跨样本总体标准差不低于 0.0001。'
                  'K 统计四角差分分数严格大于 0.5 的对数，任一对分母为零则 K 缺失。'
                  '缺失显示为横线，成功次数始终以计划为分母，配对变化另列可配数。',''])
    combined = past+runs
    outcomes(lines,[(s['group'],selected(combined,group=s['group'])) for s in tables['overview.csv']])
    table(lines,'组 结构可评 全输入 全隐藏 整网全选 输入空选 隐藏空层 断路 近常数 负分 数值失败',
          [[s[k] for k in ('group','structure_valid','all_input','all_hidden','full_open','empty','any_hidden_zero',
                           'no_route','b_near_constant','negative','numeric_failure')] for s in tables['overview.csv']])
    table(lines,'组 池 有胜者 胜者可评 胜者成功 胜者R² 曾有联合达标 实选联合达标',
          [(s['group'],s['pools'],s['chosen'],s['chosen_scorable'],s['chosen_corrected'],fmt(s['chosen_r2']),
            s['any_joint'],s['chosen_joint']) for s in tables['overview.csv'] if s['pools']])
    if not pilot:
        lines.extend(['原锁和新池分开。验证 A 用 500 抽自然门预测均值，按未舍入 MSE 和来源编号选最小者，'
                      '资格和排序均不读 B、支持或交互。3A 四个来源分池，3B 不选模。',''])
        original(lines,l1,p1,tables['dynamics.csv.gz'])
        release(lines,pairs,tables['immediate.csv'])
        transfer(lines,runs,h2,pairs)
    costs = tables['resources.csv']
    lines.extend(['## 复查入口','',
                  f"新增 {summary['runs']} 条，历史参照 {summary['history_runs']} 条。"
                  f"实际更新 {summary['updates']:,}/{summary['planned_updates']:,} 步。共享前缀只计一次。"
                  f"训练 {fmt(sum(r.get('train_s') or 0 for r in costs),1)} 秒，"
                  f"探针 {fmt(sum(r.get('diag_s') or 0 for r in costs),1)} 秒，"
                  f"四角重放 {fmt(sum(r.get('replay_s') or 0 for r in costs),1)} 秒，均按任务累加。"
                  "预检、基础设施重试和独立复算不属于新增轨迹。",'',
                  '[新增逐次](runs.csv) · [历史对照](reference.csv) · [配对](paired.csv) · [分层变化](paired_summary.csv) · '
                  '[候选](candidates.csv) · [选模锁](choices.csv) · [总体](overview.csv) · [耗时](resources.csv)','',
                  '[动态探针](dynamics.csv.gz) · [逐列 PIP 和幅度](inclusion.csv.gz) · [四角差分](interactions.csv.gz) · '
                  '[释放前同抽](immediate.csv)','',
                  '动态表按 full、training、natural 区分三种预测策略，结构事件始终取自然门。'
                  '潜变量、逐抽计数与 high_ 高精度列仅写在 natural 行。prefix 为共享原门状态，'
                  '2A 与 2B 从各自干预后开始记录。旧档未记录的量留空。每对交互先平均预测，再作四角差分，'
                  '分母为未中心化的真实差分平方和。',''])
    (out/'report.md').write_text('\n'.join(lines),encoding='utf8',newline='\n')
