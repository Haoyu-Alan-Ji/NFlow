"""Deterministic post-lock X6 report. Compare budgets within the same five datasets."""
from . import RUN, design as d
from . import selection
from .stats import CONTRASTS, _mean
from ..depth_tuning.stats import finite

NAMES = {'W1':'常规', 'W2':'中等振荡', 'W3':'强振荡', 'P1000':'高维'}
MODES = {'five_plain':'五次普通', 'five_sparse':'五次换选', 'ten_plain':'十次普通',
         'ten_sparse':'十次换选', 'ten_majority':'十次多数'}
REASONS = {'already_nonfull':'第一名非全入', 'switched':'换选', 'no_nonfull':'没有非全入',
           'outside_tolerance':'超过容差', 'empty':'空池'}


def fmt(x, digits=4, signed=False):
    return '—' if not finite(x) else format(x, ('+' if signed else '')+'.'+str(digits)+'f')


def pct(x):
    return '—' if not finite(x) else f'{100*x:.1f}%'


def cell(x):
    return '—' if x is None else str(x)


def table(lines, heading, rows):
    lines.extend(('', '| '+' | '.join(heading)+' |', '|:--|'+'--:|'*(len(heading)-1)))
    for row in rows:
        if len(row)!=len(heading):
            raise ValueError('Wrong table width')
        lines.append('| '+' | '.join(map(cell,row))+' |')
    lines.append('')


def _overview(lines,tables):
    lines.extend(('## 四个场景的主结果','',
        'X6 固定为正向初值、Base/MADE 步长比 10、输入门槛 0.05。'
        'W1、W2、W3 的输入维度均为 200，频率依次为 1、2、3。P1000 将维度扩展到 1,000，频率为 1。'
        '主方法在十个候选中先按未舍入的带噪 A MSE 排序，平局取原始编号 r 较小者。'
        '若首名的 40 个隐藏节点 PIP 均严格大于 0.5，则选择首个有节点未入选且损失不超过最低值 1.10 倍的候选。'
        '无符合条件者就保留第一名。所有决定均在新模型 B 评分前锁定。','',
        '单次主成功要求完整可评、无噪 B 的信号 R² 为正、结构有效、未整网全入，'
        '至少一抽存在完整路径且预测行间标准差不低于 0.0001。'
        'H 为同抽两层激活数之积的均值，隐藏路径稀疏率为 1 − H/400。'))
    main = [r for r in tables['overview.csv'] if r['mode']==selection.MAIN]
    table(lines,['场景','单次成功 /50','各池成功 /10','胜者成功 /5','换选 /5','非全入 /5','A MSE',
                 'B R²','可评份数','可评子集均值','H','稀疏率'],
          [(r['name'],r['corrected'],'/'.join(str(c['pool_success']) for c in tables['pools.csv']
              if c['name']==r['name'] and c['budget']==10),r['chosen_corrected'],r['switched'],r['chosen_nonfull'],
            fmt(r['chosen_mse_a_mean']),fmt(r['chosen_r2_mean'],5),r['chosen_r2_n'],
            fmt(r['chosen_available_r2_mean'],5),fmt(r['chosen_hidden_paths_mean'],2),
            pct(r['chosen_hidden_sparsity_mean'])) for r in main])
    lines.append('B 分数取各份数据单独归一后的等权平均，保留所有可评负分。'
                 '若空池或缺分，完整均值留缺。10% 只约束 A，不能保证 B 的损失比例。')
    lines.extend(('', '## 交互能否恢复', '',
                  '每个数字对按“十启动池内至少一次出现 / 主方法实际选中”排列，分母都是五份数据。'
                  '选齐指两个输入的 PIP 均超过 0.5。恢复要求同抽四角差分的信号分严格超过 0.5。'
                  '三对均可评时才计算恢复数 K。'))
    cols = ['both_5_6','recovered_5_6','both_7_8','recovered_7_8','both_9_10','recovered_9_10','k2','k3']
    table(lines,['场景','5–6 选齐','5–6 恢复','7–8 选齐','7–8 恢复','9–10 选齐','9–10 恢复','K≥2','K=3','K 可评份数'],
          [(r['name'],*(str(r['pool_any_'+k])+'/'+str(r['chosen_'+k]) for k in cols),r['chosen_K_n']) for r in main])
    table(lines,['场景','5–6 平均分','7–8 平均分','9–10 平均分','平均 K','H1 入选','H2 入选','FP','FN','支持精确 /5'],
          [(r['name'],*(fmt(r['chosen_'+k+'_mean'],4 if k.startswith('r2') else 2)
              for k in ('r2_int_5_6','r2_int_7_8','r2_int_9_10','K','n_h1','n_h2','fp','fn')),r['chosen_exact']) for r in main])


def _compare(lines,tables):
    lines.extend(('## 相同启动池的五种选法','',
        '固定五次继承 GH175 的原编号。十次包含这五个启动。普通规则只取 A 第一名。'
        '多数规则额外要求合格候选中非全入者超过一半，正好一半不换选。'))
    table(lines,['场景','选法','空池','换选','非全入','成功','A MSE','B R²','K≥2','K=3','H','稀疏率','FP','FN','精确支持'],
          [(r['name'],MODES[r['mode']],r['missing_pools'],r['switched'],r['chosen_nonfull'],
            r['chosen_corrected'],fmt(r['chosen_mse_a_mean']),fmt(r['chosen_r2_mean'],5),r['chosen_k2'],
            r['chosen_k3'],fmt(r['chosen_hidden_paths_mean'],2),pct(r['chosen_hidden_sparsity_mean']),
            fmt(r['chosen_fp_mean'],2),fmt(r['chosen_fn_mean'],2),r['chosen_exact']) for r in tables['overview.csv']])
    lines.extend(('差值取后者减前者，先逐份配对，再对五份等权平均。'
                  'Δ非全入与 Δ成功为五份中的净增数。逐份变化见[配对表](paired.csv)。',''))
    rows = []
    for name in d.ALL:
        for a,b in CONTRASTS:
            group = [r for r in tables['paired.csv'] if (r['name'],r['baseline'],r['mode'])==(name,a,b)]
            def delta(k):
                return _mean(r['delta_'+k] for r in group)
            rows.append((name,MODES[a]+'→'+MODES[b],sum(bool(r['changed']) for r in group),
                         sum(finite(r['delta_r2']) for r in group),
                         *(fmt(delta(k),digits,True) for k,digits in [('mse_a',4),('r2',5),('K',2),('hidden_paths',2)]),
                         *(sum(r['delta_'+k] for r in group) if finite(delta(k)) else None for k in ('nonfull','corrected'))))
    table(lines,['场景','比较','换号','配对可评','ΔA','ΔB','ΔK','ΔH','Δ非全入','Δ成功'],rows)


def _availability(lines,tables):
    lines.extend(('## 从五次到十次，非全入候选够不够好','',
        '下表并列两个预算的最低损失、10% 上限及首个非全入者。人数列为合格 / 非全入 / 容差内非全入。'
        '相对损失为首个非全入者相对本池最低 MSE 的增幅。扩大启动池可能同时降低最低损失与容差上界。'))
    table(lines,['场景','数据','预算','人数','最低 MSE','上限','首个非全入','名次','相对损失','第一名','换选后','原因'],
          [(r['name'],r['data_seed'],r['budget'],f"{r['n_valid']}/{r['n_nonfull']}/{r['n_nonfull_within']}",
            fmt(r['mse_min'],5),fmt(r['limit'],5),r['first_nonfull_run_seed'],r['first_nonfull_rank'],
            pct(r['first_nonfull_relative_loss']),r['first_run_seed'],r['run_seed'],REASONS[r['reason']])
           for r in tables['pools.csv']])
    w = [r for r in tables['pools.csv'] if r['name']=='W1' and r['data_seed']==9310]
    lines.append('W1 的 9310 池中，固定五次与十次的判断分别为'+
                 '、'.join(REASONS[r['reason']]+'（'+cell(r['run_seed'])+'）' for r in w)+'。该份权重与其余四份相同。')
    lines.extend(('', '## 五启动的波动', '',
        '每池枚举 252 个五启动子集，按子集内最低损失重新计算容差。'
        '每列先在各份数据内对可评子集计算，再对五份等权平均，包括四分位数。'
        '每份分母和缺失见[子集汇总](subset_summary.csv)，重叠子集不作独立样本。'))
    table(lines,['场景','选法','B 可评 /1260','B 均值','B 中位数','B 四分位区间','K 均值','H 均值','稀疏率','非全入比例'],
          [(r['name'],'普通' if r['rule']=='ordinary' else '换选',r['r2_n'],fmt(r['r2_mean'],5),
            fmt(r['r2_median'],5),fmt(r['r2_q25'])+' 至 '+fmt(r['r2_q75']),fmt(r['K_mean'],2),
            fmt(r['hidden_paths_mean'],2),pct(r['hidden_sparsity_mean']),pct(r['nonfull_rate']))
           for r in tables['subset_summary.csv'] if r['data_seed'] is None])


def _budget(lines,tables,summary):
    lines.extend(('## 预算与判断','',
        '五次、十次为同一批候选在相应预算下的累计拟合小时，含沿用的历史拟合。'
        '新增列只计本轮实际训练，累计时长不等于并行等待时间。'))
    table(lines,['场景','历史数','新增数','五次 h','十次 h','多五次 h','历史 h','新增 h','新增更新数'],
          [(r['name'],r['history_runs'],r['new_runs'],*(fmt(r[k+'_wall_s']/3600,2)
            for k in ('five','ten','extra','history','new')),r['new_updates']) for r in tables['cost.csv']])
    lines.append(f"共 {summary['candidates']} 个候选，复用 {summary['history_runs']}，新增 {summary['new_runs']}。"
                 f"数值故障 {summary['numeric_failures']}，十次换选空池 {summary['missing_pools']}。"
                 "以下均比较同一换选规则下从五次到十次的变化。")
    paired = [r for r in tables['paired.csv'] if r['baseline']=='five_sparse' and r['mode']=='ten_sparse']
    for name in d.ALL:
        block = [r for r in paired if r['name']==name]
        def direction(k):
            q = [r['delta_'+k] for r in block if finite(r['delta_'+k])]
            return f"{sum(x>0 for x in q)}/{sum(x<0 for x in q)}/{len(q)}"
        lines.append(f"\n- {name}（{NAMES[name]}）的平均 B 变化为 {fmt(_mean(r['delta_r2'] for r in block),5,True)}。"
                     f"按增加 / 减少 / 可比份数列示，K 为 {direction('K')}，"
                     f"非全入为 {direction('nonfull')}，胜者成功为 {direction('corrected')}。")
    hard = [r for r in paired if r['name']!='W1']
    if not all(finite(r['delta_K']) and finite(r['delta_nonfull']) and finite(r['delta_r2']) for r in paired):
        decision = '存在未能完整配对的指标，需要先核查缺失，暂缓确定统一启动次数。'
    elif any(r['delta_K']>0 or r['delta_nonfull']>0 or r['delta_corrected']>0 for r in hard):
        decision = '困难场景出现额外的交互、非全入或成功收益。应对照上表的反向变化及耗时，再决定是否统一采用十次。'
    else:
        decision = '困难场景未观察到额外的交互对数、非全入或成功收益。若上表的信号恢复差距可接受，优先采用成本较低的五次。'
    lines.extend(('', decision+'五份数据已重复用于开发，正式 benchmark 仍需独立重复。','',
        '[总表](overview.csv) · [全部决定](choices.csv) · [候选](candidates.csv) · [逐次结果](runs.csv) · '
        '[逐池诊断](pools.csv) · [子集决定](subsets.csv.gz) · [成本](cost.csv) · [四角交互](interactions.csv.gz) · [资源](resources.csv)'))


def render(out,tables,summary,pilot=False):
    lines = ['# DSS-LVR · 固定 X6 的四场景十启动实验', '', f'批次 `{RUN}`。','']
    if pilot:
        lines.append('非正式全形状预检。每个场景仅用于验证训练、选模和重放流程。')
    else:
        _overview(lines,tables)
        _compare(lines,tables)
        _availability(lines,tables)
        _budget(lines,tables,summary)
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
