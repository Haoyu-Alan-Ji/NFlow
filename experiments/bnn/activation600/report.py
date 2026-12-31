"""A concise Chinese report on the fixed smooth task. No cross-configuration selection."""
from ..depth_tuning.stats import finite
from . import REMOTE, RUN, design, stats


def f(x,d=4,signed=False):
    if not finite(x):
        return '—'
    return format(x,('+' if signed else '')+'.'+str(d)+'f')


def shift(x,d=4):
    return f(x,d,True)


def table(lines,head,rows):
    labels = head.split()
    lines.extend(['','| '+' | '.join(labels)+' |','|---|'+'---:|'*(len(labels)-1)])
    for row in rows:
        if len(row)!=len(labels):
            raise ValueError('Markdown table width mismatch')
        lines.append('| '+' | '.join(map(str,row))+' |')
    lines.append('')


def _questions(lines, policy, pairs):
    lines += ['## 1. 四种激活相对 ReLU 改变了什么？','',
              'R 为 ReLU，T 为 Tanh，S 为 SiLU，G 为精确 GELU。只替换预测 MLP 的两层隐藏激活。'
              '下表第一列差值按同一份数据的相同启动配对，单位为百分点。其余列按各自带噪验证集 A 十选一后配对。'
              '每份数据等权，保留弱正分、负分和估计波动。升/有效为 R² 差严格为正的数据份数和可比较份数。']
    def compare(kind):
        for a,b in ((a,b) for k,a,b in stats._comparisons() if k==kind):
            each = pairs[a,b,'single','single']
            w = pairs[a,b,'best10','best10']
            yield (a+' − '+b,shift(100*each['delta_corrected'],1),shift(w['delta_r2']),
                   f"{w['r2_positive_n']}/{w['delta_r2_data_n']}",shift(w['delta_fp'],2),
                   shift(w['delta_fn'],2),shift(w['delta_path_sparsity_pct'],2),
                   shift(w['delta_g3']),shift(w['delta_g5']),shift(w['delta_c_h']),shift(w['delta_r2_int']))
    header = '左减右 单次成功Δ R²Δ 升/有效 FPΔ FNΔ 隐藏稀疏Δ G₃Δ G₅Δ C_HΔ 交互R²Δ'
    table(lines,header,compare('activation'))
    wins = [r for r in pairs.values() if r['contrast']=='activation' and r['mode']=='best10']
    comparable = [r for r in wins if all(r['delta_'+k+'_data_n']==5 for k in ('r2','r2_int','g3','g5'))]
    better = [r for r in comparable if r['delta_r2']>0]
    agree = [r for r in better if min(r['delta_g3'],r['delta_g5'],r['delta_r2_int'])>0]
    lines += [f'九个激活对照中，{len(comparable)} 个有完整的五份配对。'
              f'其中 {len(better)} 个的十选一平均 R² 更高，{len(agree)} 个同时提高三次、五次净恢复与后六差分恢复。'
              '这些是均值同向的次数，不能证明一种激活普遍占优。','',
              '## 2. 原始改进版 B 能否跨激活提高表现？','',
              'B 保留 A 的 20 × 20 和 3e−4 MADE 步长，将首层权重对应的 shift 行及其偏置实际位移减半，'
              '并把同步恢复改成 GX、GH 各五次。每项差值均属于整套配置。']
    all_recipes = list(compare('recipe'))
    table(lines,header,[r for r in all_recipes if r[0].endswith('-A') and '-B −' in r[0]])
    for left,right in (('B','A'),('C','B')):
        if left=='C':
            lines += ['## 3. C 的宽度和 MADE 步长值得一起迁移吗？','',
                      'C 将第二层由 20 扩到 40，同时将 MADE 步长改为 2e−5，继续用首层 shift 半步。'
                      '隐藏稀疏率的分母从 400 增至 800，需同时看绝对路径数及后面的实际成本。']
            table(lines,header,[r for r in all_recipes if '-C −' in r[0]])
        matches = [(pairs[a+'-'+left,a+'-'+right,'single','single'],
                    pairs[a+'-'+left,a+'-'+right,'best10','best10']) for a in design.ACTIVATIONS]
        positive = [p['left'][0] for p,_ in matches if p['delta_corrected']>0]
        complete = [q for _,q in matches if q['delta_r2_data_n']==5]
        up = [q['left'][0] for q in complete if q['delta_r2']>0]
        lines += [f'{left} 相对 {right}，单次主成功率严格提高的激活为 {"、".join(positive) or "无"}。'
                  f'{len(complete)} 个激活有五份完整的十选一 R² 配对，平均提高的为 {"、".join(up) or "无"}。'
                  '未设置可接受的成本或精度损失阈值。','']
    lines += ['## 4. 一标准误内优先稀疏带来了什么变化？','',
              '差值为同池稀疏优先减普通十选一。变更为选中不同启动的池数，增/失是主成功得失。'
              '回退者保留普通预测，另列在下表。实际比较包含所有可评胜者。']
    details = [pairs[name,name,'sparse10','best10'] for name in stats.NAMES]
    table(lines,'组 变更 增/失 回退 绝对路径Δ 隐藏稀疏Δ 有路率Δ R²Δ FPΔ FNΔ 交互R²Δ',
          ((q['left'],q['changed_start_n'],f"{q['gained_n']}/{q['lost_n']}",
            policy[q['left'],'sparse10']['fallback_n'],shift(q['delta_hidden_paths'],2),
            shift(q['delta_path_sparsity_pct'],2),shift(q['delta_path_rate']),shift(q['delta_r2']),
            shift(q['delta_fp'],2),shift(q['delta_fn'],2),shift(q['delta_r2_int'])) for q in details))
    lines += [f"60 池中有 {sum(q['changed_start_n'] for q in details)} 池更换了启动，"
              f"{sum(policy[n,'sparse10']['fallback_n'] for n in stats.NAMES)} 池没有带内有效结构而回退。"
              '入围根据逐行平方误差差值的样本标准差除以 √1000，包含边界。'
              '这是经验筛选规则，不能当成非劣检验。断路导致的路径减少不代表有效压缩。','']
    table(lines,'组 带内有效胜者 回退 回退成功 回退R² 回退FP 回退FN 回退路径',
          ((n,p['sparse_found_n'],p['fallback_n'],p['fallback_corrected_n'],f(p['fallback_r2']),
            f(p['fallback_fp'],2),f(p['fallback_fn'],2),f(p['fallback_hidden_paths'],2))
           for n in stats.NAMES if (p:=policy[n,'sparse10'])['fallback_n']))

def _results(lines,tables,policy):
    lines += ['## 12 个预先固定的组','',
              '单次按每组 50 次计算，覆盖是至少有一次主成功的数据份数。前五固定取编号 0 至 4。'
              '十次、稀疏各为五份数据选出一个模型后的成功数。漏选为有成功者却选到已知失败，缺失单列。'
              '历史与主口径的区别见文末。']
    table(lines,'组 历史/50 主/50 覆盖/5 前五/5 十次/5 稀疏/5 十次增/失 十次漏/缺 稀疏漏/缺',
          ((r['name'],r['single_success_n'],r['single_corrected_n'],r['coverage_n'],
            r['first5_corrected_n'],r['best10_corrected_n'],r['sparse10_corrected_n'],
            f"{r['best10_gained_n']}/{r['best10_lost_n']}",f"{r['best10_missed_corrected_n']}/{r['best10_missing_n']}",
            f"{r['sparse10_missed_corrected_n']}/{r['sparse10_missing_n']}") for r in tables['overview.csv']))
    lines += ['### 十选一的预测、选择与结构','',
              'R² 以 B 的无噪信号为目标，全部可评启动参与，成功列只计主成功胜者。隐藏稀疏为百分比。']
    table(lines,'组 R² 有效份 成功R² FP FP中位 FP最大 极端种子 FN 精确支持 后六召回 H1 H2 路径 隐藏稀疏 有路率',
          ((n,f(q['r2']),q['r2_data_n'],f(q['corrected_r2']),f(q['fp'],1),f(q['fp_median'],1),
            f(q['fp_max'],0),q['fp_extreme_seeds'] or '—',f(q['fn'],1),f(q['exact'],2),f(q['recall6'],3),
            f(q['n_h1'],1),f(q['n_h2'],1),f(q['hidden_paths'],2),f(q['path_sparsity_pct'],2),f(q['path_rate'],3))
           for n in stats.NAMES for q in (policy[n,'best10'],)))
    lines += ['### 哪些门策略贡献了胜者？','',
              'GX 先恢复输入，GH 先恢复隐藏。下表斜线前后依次是 GX 和 GH。入围指五份数据的 25 次启动中，'
              '损失落在同池配对一标准误带内的次数。GX 与 GH 的启动编号不同，不将二者视作同号配对。']
    def cells():
        for n in stats.NAMES:
            if n.endswith('-A'):
                continue
            x,h = policy[n,'gx_single'], policy[n,'gh_single']
            w,s = policy[n,'best10'], policy[n,'sparse10']
            yield (n,f"{x['corrected_n']}/{h['corrected_n']}",f"{x['in_band_n']}/{h['in_band_n']}",
                   f"{policy[n,'gx5']['corrected_n']}/{policy[n,'gh5']['corrected_n']}",
                   f"{w['GX_n']}/{w['GH_n']}",f"{s['GX_n']}/{s['GH_n']}")
    table(lines,'组 单次成功(各25) 入围(各25) 门内五选一成功(各5) 十选一来源 稀疏来源',cells())
    lines += ['### 后六交互与三次、五次方向','',
              'C_H 是后三对正弦真分量在 B 上中心化后张成空间内的损失改善，除以 B 总离差平方和。'
              '四角差分用同一批后验参数与替代值，分母不中心化。末轮按三对等权。'
              '选齐未恢复为普通十选一中，两列 PIP 均大于 0.5 且差分 R² 不正的对数 / 有效的选齐对数。'
              '丢失指 225 步全开时差分 R² 为正、末轮自然门不正的对数。始终无路仅指所有已记录的自然门探针。']
    table(lines,'组 C_H 交互R² 选齐未恢复 丢失 始终无路比例 G₃ G₃/S₃ G₅ G₅/S₅',
          ((n,f(q['c_h']),f(q['r2_int']),f"{q['selected_nonpositive_n']}/{q['selected_pairs_n']}",
            q['lost_positive_n'],f(q['no_route_at_all_probes'],2),f(q['g3']),f(q['relative3']),
            f(q['g5']),f(q['relative5'])) for n in stats.NAMES for q in (policy[n,'best10'],)))
    lines += ['总体三次和五次真方向各占 0.61773807、0.10236075。先合并共享坐标上的系数，再平方求和。'
              'G 是这 22、34 个真方向内的净恢复估计。模型系数平方用不同 B 行的交叉乘积估计，可能出现负值。'
              '它不覆盖其他方向，也不要求各阶加总为测试 R²。','']


def _training(lines,tables):
    lines += ['## 训练后段与成本','',
              '各组按数据份等权。列出 64 抽当步训练门的 MSE，格内为训练 / 带噪 A。'
              '后段同步下降与尚未完全收敛相符，训练下降而 A 上升可提示泛化问题。'
              '细分来源见逐次轨迹，单个末值不能证明饱和或停滞。本轮不续训。']
    def progress():
        late = [r for r in tables['trace_summary.csv'] if r['draws']==64 and r['readout']=='training']
        for n in stats.NAMES:
            for gate in (['G0'] if n.endswith('-A') else ['GX','GH']):
                cells = {r['step']:r for r in late if (r['name'],r['gate'])==(n,gate)}
                def losses(i):
                    r = cells.get(i,{})
                    return f(r.get('train_mse'),3)+' / '+f(r.get('a_mse'),3)
                end = cells.get(2000,{})
                yield (n,gate,*(losses(i) for i in (1000,1500,1750,2000)),f(end.get('path_rate'),3),
                       f(end.get('grad_pre'),1),f(end.get('h1_d_small'),3),f(end.get('h2_d_small'),3))
    table(lines,'组 门 1000 1500 1750 2000 末轮有路率 裁剪前范数 H1小导数 H2小导数',progress())
    lines += ['小导数为绝对导数小于 0.01 的比例。预激活含偏置，隐藏表示取本节点出边门之前的激活。'
              '有效秩按每抽样本中心化协方差的参与率计算，全零协方差单独计数。'
              '时间单位为秒，每池累计包括十次独立拟合的重试记录，重放另列，未含调度等待。']
    table(lines,'组 训练/次 诊断/次 末评/次 重放/次 拟合含重试/次 拟合含重试/池',
          ((r['name'],*(f(r[k+'_per_fit'],2) for k in ('train_s','diag_s','score_s','replay_s','attempt_s')),
            f(r['attempt_s_per_pool'],1)) for r in tables['costs.csv']))


def render(out,tables,summary,pilot):
    if pilot:
        text = f"# 独立预检\n\n{summary['runs']} 个训练组合，{summary['decisions']} 条选择，仅作实现验证。\n"
    else:
        lines = ['# DSS-LVR 预测激活与训练配置比较','',
                 '同一常规交互环境，200 列，ω = 1。五份独立数据，每组每份十次启动。'
                 '训练使用 4,000 行，按 1,000 行带噪 A 选择，在另外 1,000 行 B 上评价。'
                 '正文的预测比较均使用第 2,000 步独立 500 抽自然门。逐对差分和各诊断另行标明读出。','']
        policy = {(r['name'],r['mode']):r for r in tables['policy.csv']}
        pairs = {(r['left'],r['right'],r['mode'],r['reference_mode']):r for r in tables['paired.csv']}
        _questions(lines,policy,pairs)
        _results(lines,tables,policy)
        _training(lines,tables)
        lines += ['## 分母与复查','',
                  f"实际拟合 {summary['runs']} 次，数值失败 {summary['numeric_failures']} 次。"
                  '历史成功要求完整可评、B 信号 R² 为正、结构可核验、未整网同时全选且至少一抽有路。'
                  '主口径再排除 B 预测均值跨行总体标准差小于 0.0001 的模型。连续量保留负值，缺失留空。'
                  'FP 中位数先在数据份内取中位数再等权平均。每个选择池内使用未舍入 A 损失选优，B 不参与递补。'
                  '稀疏优先在带内有路且结构合格的候选中最小化同抽两层隐藏开启数乘积的平均值除以层宽乘积。','',
                  '配对表先逐数据份对匹配启动或选中模型计算左减右。common 列限双方主成功。'
                  '五份数据是独立重复单位，三对变量和多次启动不能当作额外重复。'
                  '这些探索性结果无法判定高频场景，也不能将 B 上最佳配置当作无偏胜者。'
                  '在独立数据确认之前保留 ReLU 基准。','',
                  '- [概览](overview.csv) · [逐启动](runs.csv) · [候选与排除](candidates.csv) · [选择与回退](choices.csv)',
                  '- [策略](policy.csv) · [逐份策略](policy_by_data.csv) · [配对](paired.csv) · [逐份差](paired_by_data.csv)',
                  '- [失败](failures.csv) · [改判](reclassified.csv) · [成本](costs.csv) · [资源](resources.csv)',
                  '- [PIP](inclusion.csv.gz) · [三读出](trajectory.csv.gz) · [轨迹均值](trace_summary.csv) · '
                  '[差分](interactions.csv.gz) · [阶贡献](degrees.csv)','',
                  f'批次 `{RUN}`，MSI 档案 `~/{REMOTE}/`。']
        text = '\n'.join(lines)+'\n'
    (out/'report.md').write_text(text,encoding='utf8',newline='\n')
