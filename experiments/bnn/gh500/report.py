"""Chinese report of prespecified GH comparisons on development data only."""
from ..activation600.report import table, f, shift
from ..depth_tuning.stats import finite, groups, mean
from . import design as d, PRIOR, RUN


def names(rows):
    return '、'.join(r['name'] for r in rows) or '无'


def ratio(r,k):
    return f"{r['single_'+k+'_n']} / {r[k+'_coverage_n']} / {r['gh5_'+k+'_n']}"


def score(row):
    return f(row.get('r2'))+' / '+str(row['K'] if row.get('K') is not None else '—')


def _main(lines,t,summary):
    over = t['overview.csv']
    new = [r for r in over if r['origin']=='new']
    winners = [r for r in t['choices.csv'] if r['origin']=='new']
    promising = [r for r in new if r['single_joint_n']]
    successful = [r for r in new if r['gh5_joint_n']]
    outside = [w for w in winners if w.get('joint') and w['data_seed']!=9320]
    lines += ['# GH 训练、网络容量与交互恢复','',
              '常规交互，200 列，ω = 1。S 为 SiLU，G 为精确 GELU。主成功衡量能否得到可用预测。'
              '更高的联合目标要求同一个模型的信号 R² ≥ 0.90，且后三对的交互差分 R² 均严格大于 0.5。'
              'K 表示严格超过该阈值的对数。两种判定分开统计。','',
              '## 开发目标','',
              f"二十个新增组合中，单次主成功达到 20/25 的有 {names(r for r in new if r['twenty_of_25'])}。"
              f"在 500 次新增拟合中，{sum(r['single_joint_n'] for r in new)} 次达到联合目标，涉及 {len(promising)} 个组合、"
              f"{sum(r['joint_coverage_n'] for r in new)}/100 个池。"
              f"按带噪 A 五选一后，{sum(r['gh5_joint_n'] for r in new)}/100 个池保留了这样的模型，"
              f"其中 {len(outside)} 个来自 9320 以外的数据。"
              f"至少一个五选一胜者达标的组合为 {names(successful)}。",'',
              f"新旧合计 {summary['runs']} 次，其中数值失败 {summary['numeric_failures']} 次。"
              f"锁定 {summary['decisions']} 个池，空池 {sum(r['gh5_missing_n'] for r in over)} 个。"
              '每个组合复用相同的五份开发数据，汇总池数仅作描述。独立重复单位仍为数据份。'
              '按 B 分数横向比较后，仍需在独立数据上确认。','',
              '## 24 组概览','',
              '每组单次分母 25，达四次指五个池中至少四次主成功的池数。其余各格三项依次为'
              '单次达标数 / 至少出现一次的池数 / 实际五选一达标池数，分母分别为 25 / 5 / 5。'
              '末两列为全部可评胜者的平均 R² 及最差一份。B-GH、C-GH 为原锁定对照。']
    table(lines,'组合 主成功 达四次 R²≥0.70 R²≥0.80 R²≥0.90 K≥2 K=3 联合 均值 最差',
          ((r['name'],ratio(r,'corrected'),r['four_of_five_n'],
            *(ratio(r,k) for k in ('r70','r80','r90','k2','k3','joint')),
            f(r['gh5_r2']),f(r['gh5_r2_min'])) for r in over))
    misses = [r for r in t['missed.csv'] if r['target']=='joint']
    lines += [f"有联合达标启动而未选到的池共 {sum(r['joint_not_chosen_n'] for r in over)} 个。"
              '目标出现次数和覆盖数分开列示。没有记录到目标也可能因不可评分，分母见逐份表。'
              '所有决定均按验证损失及原始启动编号锁定，未利用 B 递补。','']
    if misses:
        lines += ['以下是这些池中按表顺序列出的最多八个候选。ΔA 是相对胜者的带噪验证 MSE 增量。']
        table(lines,'组 数据 训练种子 A排名 ΔA R² 原胜者',
              ((r['name'],r['data_seed'],r['run_seed'],r['rank_a'] or '—',
                f(r['delta_mse'],6),f(r['r2']),r['winner_run_seed'] or '—') for r in misses[:8]))


def _contrasts(lines,t):
    lookup = {(r['contrast'],r['activation'],r['mode']):r for r in t['paired.csv']}
    lines += ['## 同数据配对如何改变判断','',
              '表内左减右。单次按原始编号对齐，主成功差为百分点。其余差按各自验证胜者配对，'
              'R² 升为严格改善份数 / 可评份数。去 9320 仅描述其他四份。路径为同抽平均隐藏路径的绝对数量，'
              '边为同抽相邻保留节点之间的平均边数，均不含偏置。']
    def compare(question,labels,note):
        lines.extend(['### '+question,'',note])
        def results():
            for name in labels:
                for a in d.ACTIVATIONS:
                    one = lookup[name,a,'single']
                    w = lookup[name,a,'gh5']
                    yield (name,a,shift(100*one['delta_corrected'],1),shift(w['delta_r2']),
                           f"{w['r2_improved_n']}/{w['delta_r2_data_n']}",shift(w['except9320_delta_r2']),
                           shift(w['delta_K'],2),shift(w['delta_hidden_paths'],1),
                           shift(w['delta_edges_pruned_mean'],1),shift(one['delta_attempt_s'],1))
        table(lines,'对照 激活 成功Δ R²Δ R²升 去9320 KΔ 路径Δ 边Δ 每次秒Δ',results())
        matched = [lookup[label,a,'gh5'] for label in labels for a in d.ACTIVATIONS]
        complete = [w for w in matched if w['delta_r2_data_n']==5]
        raised = [w for w in complete if w['delta_r2']>0]
        consistent = [w for w in raised if w['r2_improved_n']==5]
        caveat = [w for w in raised if w['r2_improved_n']<3 or w['except9320_delta_r2']<=0]
        lines.extend([f'五份齐全的 {len(complete)} 项中，{len(raised)} 项的五选一均值差为正，'
                      f'{len(consistent)} 项五份同向。'
                      '均值为正但改善不足三份或剔除 9320 后不再为正的有 '
                      +('、'.join(w['activation']+' '+w['contrast'] for w in caveat) or '无')+'。',''])
    compare('减慢 MADE 是否足够？',
            ['L1 - B-GH','C-GH - L2','L2 - B-GH','C-GH - L1','(C-GH - L2) - (L1 - B-GH)'],
            '前两行对照固定宽度后的降速收益，随后固定步长看第二层扩宽。最后一项为宽网络减窄网络的降速差。')
    compare('C 附近有稳定的步长区间吗？',['L3 - C-GH','L4 - C-GH','L2 - L4'],
            '固定 20 × 40，L3、C-GH、L4、L2 的 MADE 步长依次为 1e−5、2e−5、5e−5、3e−4。')
    compare('扩大哪一层？',['W1 - L1','W2 - C-GH','W2 - W1','W2 - L1','W1 - C-GH'],
            '固定 2e−5。L1 为 20 × 20，C-GH 为 20 × 40，W1 为 40 × 20，W2 为 40 × 40。'
            'W1 与 C-GH 各有 800 条潜在路径，预测参数量不同。')
    compare('加深还是重新分配容量？',['D1 - L1','D2 - W2','D1 - C-GH'],
            '前两项固定宽度加深，后者比较同为 60 个隐藏节点、参数量接近的两种分配。'
            'D1、D2 的可能隐藏路径为 8,000 和 64,000，不能单看稀疏率。')
    compare('GH 窗口多长？',['H1 - C-GH','H2 - C-GH','H2 - H1'],
            '全开均为 225 步。H1、C-GH、H2 在其后分别保持输入全开 75、150、300 步。'
            '这里只比较 GH 内部窗口，未考察与其他门策略的相对优势。')


def _datasets(lines,t):
    lines += ['## 哪些数据能恢复三对？','',
              '下表只计本轮新增的 20 组。每份单次 100 个启动、20 个池。目标栏仍按单次 / 出现池 / 选中池列示。']
    new = [r for r in t['runs.csv'] if r['origin']=='new']
    def by_data():
        for (s,),block in sorted(groups(new,'data_seed').items()):
            def target(field):
                hits = [r for r in block if r.get(field)]
                return f"{len(hits)} / {len(set(r['name'] for r in hits))} / {sum(r['selected'] for r in hits)}"
            yield (s,*(target(k) for k in ('corrected','k2','k3','r90','joint')),
                   f(mean(r.get('r2') for r in block if r['selected'])))
    table(lines,'数据 主成功 K≥2 K=3 R²≥0.90 联合 胜者均分',by_data())
    improved = [r for r in new if r['data_seed']==9310 and r.get('k2')]
    lines.extend([f"9310 上单个模型恢复至少两对的新增启动有 {len(improved)} 个，"
                  f"其中 {sum(r['selected'] for r in improved)} 个成为各自的验证胜者。"
                  '各组合去除 9320 后的单次和胜者汇总见 [policy.csv](policy.csv) 的 except9320 行。','',
                  '### 9320 的两次固定启动与五选一','',
                  '每格为信号 R² / K。原启动 5、9 对应训练种子 9325、9329。'
                  '下表列出两次固定启动，实际选择还包括同池另外三次。逐对差分与相对旧 C-GH 的变化见'
                  ' [9320 明细](focus9320.csv)。'])
    rows = {(r['name'],r['run_seed']):r for r in t['focus9320.csv']}
    winners = {r['name']:r for r in t['choices.csv'] if r['data_seed']==9320}
    table(lines,'组 9325 9329 胜者种子 胜者 胜者5–6 胜者7–8 胜者9–10',
          ((n,score(rows[n,9325]),score(rows[n,9329]),w['run_seed'] or '—',score(w),
            *(f(w.get('r2_int_'+j)) for j in ('5_6','7_8','9_10'))) for n,w in winners.items()))
    for a in d.ACTIVATIONS:
        pair = [r for r in new if r['data_seed']==9320 and r['activation']==a]
        p = [r for r in pair if r['run_seed']==9329]
        q = [r for r in pair if r['run_seed']==9325]
        old = rows[a+'-C-GH',9325]
        high = [r for r in q if finite(r.get('r2')) and finite(old.get('r2')) and r['r2']>old['r2']]
        label = '保持联合达标' if rows[a+'-C-GH',9329].get('joint') else '新达到联合目标'
        lines.extend([f"{a} 的 9329 {label}的组合为 {names(r for r in p if r.get('joint'))}。"
                      f"9325 比旧 C-GH 信号 R² 更高的组合为 {names(high)}。"
                      f"五个启动中单模型补全三对的次数为 {sum(bool(r.get('k3')) for r in pair)}/50，"
                      f"五选一保留 {sum(bool(r.get('k3')) and r['selected'] for r in pair)}/10。",''])


def _interactions(lines,t):
    lines += ['## 多恢复一对与信号强度','',
              '按 K 分组，先在每份数据的可评记录内取均值，再在有记录的数据份上等权。'
              'C_H 是后三对中心化真分量张成空间内的归一化损失改善。R² − C_H 不能解释成前四变量的恢复。']
    table(lines,'读出 K 次数 可评分数 有效份 R² C_H R²−C_H',
          (('单次' if r['mode']=='single' else '五选一',r['K'],r['n'],r['r2_obs'],r['r2_data_n'],
            f(r['r2']),f(r['c_h']),f(r['r2_minus_c_h'])) for r in t['recovery.csv']
           if r['name']=='all' and r['K'] is not None))
    align = t['alignment.csv']
    valid = [r for r in align if finite(r.get('residual'))]
    common = [r for r in valid if r['both_success']]
    rare = [r for r in common if finite(r['additional_pair_r2'])]
    opposite = [r for r in valid if r['opposite']]
    lines += ['同配置、同数据、同启动按 S 减 G 比较。预测差取 0.11721 乘三对差分 R² 变化之和。'
              f"可评 {len(valid)}/{len(align)} 对，实测与预测严格反向 {len(opposite)} 对。"
              f"双方主成功 {len(common)} 对，其中 K 相差一对的 {len(rare)} 对按恢复多者减恢复少者，"
              f"按启动平均 R² 差 {shift(mean(r['additional_pair_r2'] for r in rare))}。"
              '这只是在开发数据上的描述性核对，不能把交互分数直接换算成精确的预测改善。','',
              '下表各份先对同编号的配对差取平均，再对有记录的数据份等权。']
    def averages():
        for label,rows in (('全部可评',valid),('双方成功',common)):
            blocks = list(groups(rows,'data_seed').values())
            def value(key):
                return mean(mean(row[key] for row in block) for block in blocks)
            mae = mean(mean(abs(row['residual']) for row in block) for block in blocks)
            yield (label,len(rows),len(blocks),shift(value('delta_r2')),shift(value('expected')),
                   shift(value('residual')),f(mae),sum(r['opposite'] for r in rows))
    table(lines,'同号配对 对数 数据份 实测差 预测差 残差 平均绝对偏差 反向',averages())
    examples = sorted(opposite or valid,key=lambda r:abs(r['residual']),reverse=True)[:4]
    lines += ['下列为方向相反的较大偏差。' if opposite else '未观察到严格反向。下列为较大偏差。']
    table(lines,'配置 训练种子 K差 实测差 预测差 残差',
          ((r['recipe'],r['run_seed'],r['delta_K'],shift(r['delta_r2']),shift(r['expected']),shift(r['residual']))
           for r in examples))
    lines += ['下面逐对区分选齐与明显恢复。选齐要求两列 PIP 均超过 0.5，明显恢复要求该对差分 R² 超过 0.5。']
    def support():
        for (mode,pair),rows in groups(t['pair_support.csv'],'mode','pair').items():
            yield ('单次' if mode=='single' else '五选一',pair.replace('_','–'),
                   *(sum(row[k] for row in rows) for k in ('observed_n','selected1_recovered1',
                     'selected1_recovered0','selected0_recovered1','selected0_recovered0')))
    table(lines,'读出 变量对 可评 选齐且恢复 只选齐 只恢复 两项均无',support())


def _structure(lines,t,policy):
    lines += ['## 隐藏结构与代价','',
              '下表结构和预测取各自验证胜者，时间为各组单次拟合均值，含重试、不含排队。'
              '显示拟合进程最大内存。隐藏选中数按层列示。隐藏路径先在同一抽内相乘再平均。']
    def metrics():
        for c in t['costs.csv']:
            w = policy[c['name'],'gh5']
            keep = '+'.join(f(w[f'n_h{i}'],1) for i in range(1,c['depth']+1))
            yield (c['name'],c['parameters'],f(w['r2']),f(w['corrected_r2']),f(w['fp'],1),
                   f(w['fn'],1),keep,f(w['hidden_paths'],1),f(w['path_sparsity_pct'],1),
                   f(w['edges_pruned_mean'],1),f(c['attempt_s_per_fit'],0),f(c['peak_rss_max_mb'],0))
    table(lines,'组 预测参数 R² 成功R² FP FN 隐藏节点 路径 稀疏% 边 秒 峰值MiB',metrics())
    lines += ['以下高分按 R² ≥ 0.90 标记，隐藏收缩指至少一个隐藏节点未入选。第三行按隐藏路径稀疏率展示'
              '输入全选模型中最稀疏的一次，不另设稀疏门槛。三类均不改变选择或成功判定。']
    cases = [r for r in t['runs.csv'] if r.get('structure_valid')]
    def examples():
        for label,items in (
            ('高分且隐藏收缩',[r for r in cases if r['r90'] and not r['all_hidden']]),
            ('高分且隐藏全选',[r for r in cases if r['r90'] and r['all_hidden']]),
            ('输入全选且隐藏收缩',[r for r in cases if r['all_input'] and not r['all_hidden']])):
            best = max(items,key=lambda r:r['path_sparsity_pct'],default={})
            yield (label,len(items),best.get('name','—'),best.get('run_seed','—'),f(best.get('r2')),
                   best.get('K','—'),f(best.get('path_sparsity_pct'),1),f(best.get('path_rate'),3))
    table(lines,'类型 次数 示例 种子 R² K 稀疏% 有路率',examples())


def _training(lines,t,policy):
    lines += ['## 从预热到输入释放','',
              '按单次汇总。前 225 步裁剪率取所有更新。输入数为各自 GH 窗口末与其后 25 步的自然门 PIP 入选数。'
              '转全选指原先未全选、释放后第 25 步全选的次数。K 依次用预热末全开、窗口末自然和终点自然读出。'
              '丢失是窗口末超过 0.5 而终点不再超过的平均对数。后段变化为第 2,000 步减第 1,000 步，均用训练门 64 抽。']
    rows = [policy[c['name'],'single'] for c in t['overview.csv']]
    table(lines,'组 裁剪率 输入前 输入后 转全选 K预热 K窗口 K末 丢失 训练Δ AΔ',
          ((r['name'],f(r['warm_clip'],3),f(r['pre_input'],1),f(r['post_input'],1),
            f"{r['became_full_input_n']}/{r['became_full_input_valid_n']}",
            *(f(r[k],2) for k in ('warm_K','switch_K','K','switch_lost')),shift(r['late_train']),shift(r['late_a']))
           for r in rows))
    down = [r for r in rows if finite(r['late_train']) and finite(r['late_a']) and r['late_train']<0]
    lines += [f"后段训练与 A 均值同降的组为 {names(r for r in down if r['late_a']<0)}，"
              f"训练下降而 A 上升的组为 {names(r for r in down if r['late_a']>0)}。"
              '前者提示仍可能改善，后者提示泛化恶化。训练后期的门变化和交互丢失不能确立因果。'
              '全开探针只改变同抽干预幅度。未记录的旧探针保持缺失。','']


def render(out,t,summary,pilot):
    if pilot:
        lines = ['# GH 独立预检','',f"{summary['runs']} 个组合，{summary['decisions']} 条决定，不计入正式结果。"]
    else:
        policy = {(p['name'],p['mode']):p for p in t['policy.csv'] if p['scope']=='all'}
        lines = []
        _main(lines,t,summary)
        _contrasts(lines,t)
        _datasets(lines,t)
        _interactions(lines,t)
        _structure(lines,t,policy)
        _training(lines,t,policy)
        lines.extend(['## 分母和复核','',
                      '五份各 4,000 训练样本，1,000 带噪 A、1,000 无噪 B。主成功要求完整可评、R² 正、结构已核实、'
                      '整网未同时全选、同抽至少一次有路、B 预测均值跨行总体标准差 ≥ 0.0001。'
                      'PIP 严格大于 0.5 才计入选。末评为 500 抽自然门。缺失不填零，失败保留在计划分母，'
                      '连续均值含负分，成功子集另列。K 缺任一对则缺失。四角差分的分母不中心化。'
                      '三、五阶只估计 22、34 个真方向的净恢复，用不同行交叉乘积估计系数平方。'
                      '真方向占比分别为 0.61773807、0.10236075。负值和估计波动均保留。','',
                      f'旧批 `{PRIOR}` 只复用原 GH 五选一和对应启动。新增批次 `{RUN}`。','',
                      ' · '.join(f'[{name}]({name})' for name in sorted(summary['tables']))])
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
