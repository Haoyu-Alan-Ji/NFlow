"""Chinese report built from locked policy and matched-start summaries."""
from ..u_init.report import f, line, table
from ..depth_tuning.stats import finite, total
from . import CPU, RUN, REMOTE, stats


def _ci(row, metric):
    value = row.get('delta_'+metric)
    if not finite(value):
        return '—'
    return f"{f(value,5)} [{f(row[metric+'_lo'],5)}, {f(row[metric+'_hi'],5)}]"


def _direction(row, metric):
    lo, hi = row.get(metric+'_lo'), row.get(metric+'_hi')
    if not (finite(lo) and finite(hi)):
        return '缺少可评配对'
    if lo > 0:
        return '提高'
    if hi < 0:
        return '降低'
    if lo == hi == 0:
        return '观测差为零'
    return '方向未定'


def _both(row):
    """Assess the two distinct estimands, without defining success by either one."""
    return ' C_H '+_direction(row, 'c_h')+'，差分恢复'+_direction(row, 'r2_int')


def _answers(lines, pair, early):
    lines += ['## 四个问题', '', '**1. RWF 能否让全开网络更早学到后六交互？**', '']
    for r in ('R1', 'R2', 'R3'):
        row = early[r]
        lines.append(f"- 第 300 步，{r} 相对 R0 的{_both(row)}。"
                     f"同启动 ΔC_H {_ci(row, 'c_h')}，ΔR²_int {_ci(row, 'r2_int')}。")
    lines += ['', '这里只用 G0 的共同预热轨迹。同一参数化下 GH 在第 300 步以前的结果没有再算一次。'
              '投影可以反映单变量贡献，只有同时查看差分才有助于判断是否形成双变量依赖。',
              '', '**2. 延迟输入门能否把这种改善保留到自然门和末轮？**', '']
    for mode, label in [('single','同启动'), ('best10','分别用 A 十选一')]:
        gh = pair['R0-GH vs R0-G0', mode]
        r3 = pair['R3-GH vs R3-G0', mode]
        did = pair[' vs '.join(stats.DID), mode]
        lines.append(f"- {label}，末轮 GH 相对 G0，R0 的{_both(gh)}，R3 的{_both(r3)}。"
                     f"两种参数化的效果差为 ΔΔC_H {_ci(did,'c_h')}，ΔΔR²_int {_ci(did,'r2_int')}。"
                     f"前者有 {did['c_h_n']} 个四组有效配对，分布在 {did['c_h_n_data']} 份数据上。")
    lines += ['', '正的差中差只提示互补性。末轮绝对值、全开与自然读出的分离以及共同成功者的变化见下表。'
              '十选一比较包含所选启动改变的影响。', '',
              '**3. 高维输入优先能否减少失败并保持预测和选择？**', '']
    for h in stats.HIGH:
        contrast = h+'-GX vs '+h+'-G0'
        one, win = pair[contrast, 'single'], pair[contrast, 'best10']
        lines.append(f"- {h}，GX 相对 G0，单次成功率{_direction(one,'corrected')}，"
                     f"全输入且训练好、验证差的失败率{_direction(one,'all_input_gap')}，"
                     f"同抽无路率{_direction(one,'no_route')}。"
                     f"十选一 ΔR² {_ci(win,'r2')}，Δ误选数 {_ci(win,'fp')}，"
                     f"Δ后六召回 {_ci(win,'recall6')}。")
    lines += ['', '没有预设非劣界限，区间跨零时不能据此确认效果等同。'
              '输入全选、隐藏层没有 PIP 入选节点、联合抽样中没有路径是不同现象。', '',
              '**4. 分层温度有独立收益吗？**', '']
    for group, focus, reverse in [('R0','TX','TH'), (stats.HIGH[1],'TH','TX')]:
        for gate in (focus, reverse, 'TB'):
            contrast = group+'-'+gate+' vs '+group+'-G0'
            one, win = pair[contrast, 'single'], pair[contrast, 'best10']
            detail = (_both(win) if group=='R0' else
                      f"无路率{_direction(one,'no_route')}，十选一 Δ误选数 {f(win['delta_fp'])}")
            lines.append(f"- {group} {gate} 相对 G0，单次成功率{_direction(one,'corrected')}，"
                         f"十选一 ΔR² {_ci(win,'r2')}，{detail}。")
    lines += ['', 'TX、TH 与 TB 均在预热结束的下一步恢复两类门，只改变过渡段逆温度。'
              '这里能检验相对同步恢复的独立变化，未检验温度和错峰的联合效果。', '',
              '文中的“提高”和“降低”分别表示探索性配对区间完全在零以上或以下。区间含零记为“方向未定”。'
              '各组只使用同一批 10 份独立数据，比较较多，区间未作多重比较校正。']


def _policy(lines, names, policy, overview):
    lines += ['', '## 24 组结果', '',
              '高频的 R0 直接优化位置，R1 从单位尺度开始学习，R2 固定随机尺度，R3 学习相同的随机初始尺度。'
              '高维以层宽标记结构，两种结构都用 H2。G0 同时恢复，GX 先恢复输入，GH 先恢复隐藏，GL 同时延后。'
              'TX、TH、TB 分别对输入、隐藏和两类门退火。', '',
              '下表以主口径统计。单次成功以每配置的 100 次启动为分母，历史列给出旧口径的单次成功。'
              '覆盖指 10 份数据中出现过至少一次成功的份数。前五和十次均按 A 独立选优，'
              '枚举五次是每份数据全部 252 个五元子集的成功比例，先按数据份求均值。'
              '漏选限于存在成功启动却选中已知失败的情况。未知、救回与丢失分别列计。']
    lines += table('配置 单次 历史 覆盖 前五 枚举五% 十次 漏选 胜者未知 救回 丢失 多五次秒')
    for name in names:
        s, b, e, w = (policy[name, k] for k in stats.MODES)
        rec = overview[name]
        lines.append(line(name, s['corrected_n'], s['success_n'], w['any_corrected_n'],
                          b['corrected_n'], f(100*e['corrected_rate'],1), w['corrected_n'],
                          w['missed_corrected_n'], w['unknown_n'], rec['corrected_rescued'],
                          rec['corrected_lost'], f(rec['delta_attempt_s'],1)))
    lines += ['', 'R² 保留所有可评分启动，包括负分和已判失败的模型。以下选择指标用十选一的自然门。'
              '极端份列出误选数最大的种子，若最大值为零则略去。']
    lines += table('配置 单次R² 前五R² 枚举五R² 十次R² 可评份 成功者R² A均方误差 后六召回 FP均值 FP中位 FP最大 极端份')
    for name in names:
        s, b, e, w = (policy[name, k] for k in stats.MODES)
        lines.append(line(name, *(f(t['r2']) for t in (s,b,e,w)), w['r2_n_obs'],
                          f(w['corrected_r2']), f(w['mse_a']), f(w['recall6']), f(w['fp'],2),
                          f(w['fp_median'],1), f(w['fp_max'],0),
                          w['fp_extreme_seeds'] if w['fp_max'] else '—'))


def _osc(lines, names, policy, pair, trace, early, recovery):
    lines += ['', '## 高频交互', '', '### 共同预热末步', '',
              '第 300 步的同启动全开预测使用固定 64 抽。下列位置范数按目标节点平均，'
              '流后权重均值取均方根。位置和流后均值的变化可能不一致，需要同时查看函数指标。']
    lines += table('参数化 位置范数 流后均值RMS 流后SD 位置到流后距离 C_H R²_int ΔC_H上升份 ΔR²_int上升份')
    for r in ('R0','R1','R2','R3'):
        t = trace.get((r+'-G0', 'single', 300, 64, 'full'), {})
        a = early.get(r, {})
        lines.append(line(r, *(f(t.get(k),5) for k in ('loc_norm','w1_mean_rms','w1_sd',
                                                    'flow_loc_gap','c_h','r2_int')),
                          *[f"{a[k+'_better']}/{a[k+'_n_data']}" if k+'_better' in a else '—'
                            for k in ('c_h','r2_int')]))
    lines += ['', '### 读出变化', '',
              '每个单元格依次是 C_H 和三对等权的 R²_int。末轮用同一批 500 抽，其余用 64 抽。'
              '训练读出遵循该步实际前向，自然读出始终使用目标门，全开读出在恢复后只作干预诊断。']
    lines += table('配置 步 全开 训练 自然 A十选一回看自然')
    for name in ('R0-G0','R0-GH','R0-GL','R3-G0','R3-GH'):
        for step in (300,450,575,1000,2000):
            def read(mode, kind):
                t = trace.get((name, mode, step, 500 if step==2000 else 64, kind), {})
                return f(t.get('c_h'),5)+' / '+f(t.get('r2_int'),5)
            lines.append(line(name, step, *(read('single', kind) for kind in ('full','training','natural')),
                              read('best10','natural')))
    lines += ['', '### 末轮自然门', '',
              'C_H 衡量三个中心化方向的联合误差改善。R²−C_H 还含样本投影剩余项。'
              'R²_int 衡量同时替换两个输入产生的差分恢复，也会响应包含两列的高阶混合依赖。'
              '同时选齐两列本身不足以说明恢复了该项。']
    lines += table('配置 单次C_H 单次R²_int 十次C_H 十次R²−C_H 十次R²_int 第5/6 第7/8 第9/10 选齐至少一对')
    for name in names:
        if name.startswith('R'):
            s, w = policy[name,'single'], policy[name,'best10']
            lines.append(line(name, f(s['c_h'],5), f(s['r2_int'],5),
                              *(f(w[k],5) for k in ('c_h','r2_minus_c_h','r2_int',
                                                     'r2_int_5_6','r2_int_7_8','r2_int_9_10','any_pair'))))
    lines += ['', '下表跟踪相同启动。两项指标是 C_H 和 R²_int，按正负号分组只是描述读出，'
              '微小正值未必有实质含义。预热列给出第 300 步全开时两项都不正的次数，'
              '同一 R 只列 G0。末轮丢失指全开时两项都正、恢复自然门后至少一项不正。'
              '选齐未恢复指至少一对两列均入选、该对 R²_int 却不正。分母分别为可评启动、全开双正启动、至少选齐一对的启动。']
    lines += table('配置 预热未见改善 末轮全开双正 末轮丢失 选齐未恢复')
    for name in names:
        if not name.startswith('R'):
            continue
        warm = [t for t in recovery if t['name']==name and t['step']==300 and t['both_readouts_scorable']]
        end = [t for t in recovery if t['name']==name and t['draws']==500 and t['both_readouts_scorable']]
        positive = [t for t in end if t['full_both_positive']]
        selected = [t for t in end if t.get('selected_pair_count')]
        def ratio(block, flag):
            return str(sum(bool(t[flag]) for t in block))+'/'+str(len(block)) if block else '—'
        lines.append(line(name, ratio(warm,'full_neither_positive') if name.endswith('-G0') else '—',
                          ratio(end,'full_both_positive'), ratio(positive,'lost_under_natural'),
                          ratio(selected,'selected_nonpositive_count')))
    lines += ['', '列出固定对照的自然门差值。共同成功ΔC_H 只纳入双方按主口径成功的启动或胜者。'
              '最后一行按 (R3−R0) 在 GH 下的差减去 G0 下的差，只用四方都可评的配对。']
    lines += table('配置差 单次ΔC_H 共同成功ΔC_H 十次ΔC_H 十次ΔR²_int 十次ΔR²')
    for names2 in stats.contrasts():
        if not names2[0].startswith('R'):
            continue
        key = ' vs '.join(names2)
        s, w = pair[key,'single'], pair[key,'best10']
        lines.append(line('差中差' if names2==stats.DID else ' − '.join(names2),
                          f(s['delta_c_h'],5), f(s['delta_corrected_common_c_h'],5),
                          f(w['delta_c_h'],5), f(w['delta_r2_int'],5), f(w['delta_r2'],5)))


def _high(lines, names, policy, pair, trace):
    lines += ['', '## 高维选择与路径', '',
              '下表为全部启动中的可判定比例，分母见 policy.csv。全输入失败指输入 PIP 全过半且主口径失败，'
              '泛化差还要求训练 R² 正且带噪 A 的 R² 不正。无路指所有联合抽样均无完整通路。'
              '低有路包括无路，有路率低于 10%。各列可重叠。']
    lines += table('配置 全输入 全输入失败 泛化差 整网全选 任层空 隐藏全空 无路 低有路 平均误差差距')
    for name in names:
        if name.startswith('20x'):
            s = policy[name,'single']
            lines.append(line(name, *(f(s[k],3) for k in ('all_inputs','all_inputs_failed',
                              'all_input_gap','full_open','any_hidden_zero','all_hidden_zero',
                              'no_route','path_lt10','end_gap'))))
    lines += ['', '配置差按左侧减右侧。成败转换按同一启动计算。两种深度只比较共同的门方案。']
    lines += table('配置差 Δ单次成功 失败变成功 成功变失败 Δ泛化差 Δ无路 十次ΔR² 十次ΔFP 十次Δ后六召回')
    for names2 in stats.contrasts():
        if names2[0].startswith('20x'):
            key = ' vs '.join(names2)
            s, w = pair[key,'single'], pair[key,'best10']
            lines.append(line(' − '.join(names2), f(s['delta_corrected']), s['corrected_rescued'],
                              s['corrected_lost'], f(s['delta_all_input_gap']), f(s['delta_no_route']),
                              f(w['delta_r2']), f(w['delta_fp'],2), f(w['delta_recall6'])))
    lines += ['', '### 首层的变化', '',
              '以下只看高维三层，按结果回看关键边界的训练读出。抽样方差是固定训练输入时的抽样变化，'
              '输入间方差是后验均值随训练输入的变化，其中也包含无关变量的贡献。'
              '完整分层轨迹另按末轮成功、泛化差、隐藏全空和无路分组。'
              '这些是事后关联，单独降低方差不能证明预测改善。']
    lines += table('门组 步 输入门幅 首层门幅 有路率 流后SD 抽样方差 输入间方差 剪裁率')
    for gate in ('G0', 'GX', 'TH'):
        for step in (225,226,375,376,500,2000):
            t = trace.get((stats.HIGH[1]+'-'+gate, 'single', step, 64, 'training'), {})
            lines.append(line(gate, step, *(f(t.get(k)) for k in
                              ('x_amp','h1_amp','path_rate','w1_sd','pre_draw','pre_signal','clip_rate'))))


def _notes(lines, summary):
    elapsed = total(t['attempt_s'] for t in summary['costs'])
    hours = f(elapsed/3600, 2) if elapsed is not None else '缺失'
    lines += ['', '## 分母、成本与复查', '',
              f"本批 {RUN}，{summary['runs']:,} 次正式拟合，{summary['groups']} 个配置与数据组合，"
              f"{summary['subsets']:,} 个非空启动子集，数值失败 {summary['numeric_failures']} 次。"
              f"按拟合 attempt_s 累加约 {hours} 小时。该时间不含排队，预检和差分复算另计，"
              f"实际经过时间取决于同时运行的{' CPU 任务' if CPU else ' GPU'}数量。", '',
              '每次使用 4,000 个训练点，在末轮自然门 500 抽的预测均值上按带噪 A 的 1,000 个响应的未舍入均方误差选优，'
              '平分取启动编号小者。不要求候选先通过任何 B 或结构标准。无合格启动留空。'
              '所有选择先冻结，再对 1,000 个留出 B 的无噪信号和三个真实方向评分。', '',
              '历史成功要求完整可评、信号 R² 正、结构可核验、整网没有同时全选且至少一抽有路。'
              f"主口径再排除 B 的预测标准差小于 0.0001 的模型，本批改判 {summary['changed']} 次。"
              '成功次数对应计划分母，无法判定项另列。连续量保留负值，缺失不补零，表中以空白或横线标记。'
              '先在数据份内计算启动、重叠子集和配对的均值，再对有效数据份等权平均。'
              '误选的中位数按数据份内中位数再取中位数，最大值和极端份来自实际观测。', '',
              f"每项区间都用种子 {stats.BOOT_SEED} 按 data_seed 整组重抽 {stats.REPS:,} 次，取 2.5% 和 97.5% 分位数。"
              '每次保留该数据份的全部启动和预算，三个配对取等权均值。无有效配对的重抽不提供该项估计。', '',
              '### 文件与字段', '',
              '- [总表](overview.csv) 每配置一行。[策略](policy.csv) 和 [逐份策略](policy_by_data.csv.gz) 的 '
              'single、first5、enum5、best10 分别是所有启动、固定前五、枚举五次、十选一。'
              'success 表示历史口径，corrected 表示主口径，带前缀的 R² 等为相应成功子集。'
              'n_obs 是有效观测数，data_n 是贡献估计的数据份数。',
              '- [启动](runs.csv)、[胜者](winners.csv)、[改判](reclassified.csv)、[互斥分型](failure_types.csv)'
              '和 [交叉计数](failure_overlap.csv.gz) 按配置汇总或用 data_seed 与 r 追溯。'
              'first_x_step 与 first_h1_step 等表示首次记录到 PIP 过半节点数不超过该层原宽一半的时间，'
              'first_low_route_step 对应首次记录到有路率低于 10%，均为描述性指标。',
              '- [预算曲线](k_summary.csv)、[逐份预算](k_by_data.csv.gz) 和 [A 锁](subset_choices.csv.gz)。'
              'mask 从低位到高位表示启动 0 至 9，r 空白表示没有可选者。'
              '[配对汇总](paired.csv) 和 [逐份差](paired_by_data.csv.gz) 中 delta 为左减右，'
              'common 为同一对照里都成功的子集，positive 为差值为正的数据份数。'
              'only_total_improves 记录 R² 改善但 C_H 与差分指标都没有改善的配对数，分母为 function_pairs。',
              '- [三读出](trajectory.csv.gz)、[轨迹汇总](trace_summary.csv.gz)、[轨迹配对](trace_paired.csv.gz)'
              '和 [逐份轨迹差](trace_paired_by_data.csv.gz) 按 step、draws 与 readout 区分。'
              '[交互差分](interactions.csv.gz) 在 300、450、575、1000、2000 步记录三对，'
              '分母用四角真值差的平方和，不中心化，分母为零时该项缺失。'
              '[同启动读出](recovery.csv.gz) 对照全开和自然门的符号与差值。',
              '- [PIP](inclusion.csv.gz)、[RWF](rwf.csv.gz) 与 [预激活方差](preactivation.csv.gz) 区分'
              '逐列结构、逐行位置和逐节点读出。结构按自然正 margin 同抽统计，PIP 严格大于 0.5 入选。'
              '预激活用含偏置的经验总体方差，draw 为跨抽项，signal 为输入间项。'
              '[初始化](initialization.csv.gz) 中 s0 是各目标节点的初始对数尺度，'
              'prefix_sha 用来核验同一参数化下不同门方案的共同预热。',
              f'- [拟合成本](costs.csv) 与 [资源](resources.csv)。MSI 原始档案位于 ~/{REMOTE}/，'
              f'本地轻量结果目录为 results/bnn/rwf_gating/{RUN}/。']


def render(out, tables, summary, pilot):
    if pilot:
        text = (f"# RWF 与分层门预检\n\n完成 {summary['runs']} 个独立预检任务的锁定与汇总，"
                f"数值故障 {summary['numeric_failures']} 个。仅作程序和资源检查，不计入正式结果。\n")
    else:
        lines = ['# DSS-LVR BNN 高频权重分解与高维分层门控', '']
        policy = {(t['name'],t['mode']):t for t in tables['policy.csv']}
        overview = {t['name']: t for t in tables['overview.csv']}
        pair = {(t['contrast'],t['mode']): t for t in tables['paired.csv']
                if t['mode']==t['reference_mode']}
        trace = {(t['name'],t['mode'],t['step'],t['draws'],t['readout']):t
                 for t in tables['trace_summary.csv.gz']}
        early = {t['contrast'][:2]:t for t in tables['trace_paired.csv.gz']
                 if t['step']==300 and t['draws']==64 and t['readout']=='full'
                 and t['mode']=='single' and t['contrast'].endswith(' vs R0-G0')}
        early = {k: early.get(k,{}) for k in ('R1','R2','R3')}
        names = sorted(overview, key=lambda n:(n.startswith('20x'), n))
        _answers(lines, pair, early)
        _policy(lines, names, policy, overview)
        _osc(lines, names, policy, pair, trace, early, tables['recovery.csv.gz'])
        _high(lines, names, policy, pair, trace)
        _notes(lines, summary)
        text = '\n'.join(lines)+'\n'
    (out/'report.md').write_text(text, encoding='utf8', newline='\n')
