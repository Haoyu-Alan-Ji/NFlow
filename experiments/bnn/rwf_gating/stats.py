"""Post-lock RWF comparisons. Only data seeds are bootstrap sampling units."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path
import math

import numpy as np

from ..depth_tuning.analysis import _csv
from ..depth_tuning.stats import COSTS, STRUCTURE, finite, groups, mean, pick, total
from ..u_init import stats as old
from .design import BOOT_SEED

REPS = 10_000
FIT, PAIRS, MODES, EVENTS = old.FIT, old.PAIRS, old.MODES, old.EVENTS
TAGS = (*old.DESIGN, 'name', 'gate', 'rwf', 'p', 'hidden', 'depth', 'schedule', 'warmup')
FAILURES = ('unscorable', 'missing_structure', 'success', 'near_constant', 'hidden_off',
            'no_route', 'all_input_gap', 'all_inputs', 'other_connected')
FLAGS = ('all_inputs', 'all_inputs_failed', 'all_input_gap', 'all_hidden', 'full_open',
         'only_inputs_full', 'only_hidden_full', 'any_hidden_zero', 'all_hidden_zero',
         'no_route', 'path_lt10', 'b_near_constant', 'train_good_a_bad')
FUNCTION = ('r2', 'c_h', 'r2_minus_c_h', 'r2_int', *(f'r2_int_{s}' for s in PAIRS))
CORE = (*FUNCTION, 'mse_a', 'tp', 'fp', 'fn', 'tpr', 'fpr', 'fdp', 'exact',
        'recall4', 'recall6', 'any_pair', *(f'both_{s}' for s in PAIRS),
        'path_rate', 'path_density', 'hidden_density')
METRICS = tuple(dict.fromkeys((*CORE, *FLAGS, *STRUCTURE, 'pair_count', 'b_sd', 'end_gap',
                              'end_train_r2', 'end_a_r2', 'pip_x_mean', 'pip_x_p10', 'pip_x_p90',
                              *(f'{key}_{s}' for key in ('beta', 'joint', 'gate_product') for s in PAIRS),
                              *(f'pip_{i}' for i in range(5, 11)), *COSTS)))
CONTRAST = ('success', 'corrected', 'any_success', 'any_corrected', 'missed_success',
            'missed_corrected', *CORE, *FLAGS, 'end_gap', 'attempt_s')
LOWER = {'fp', 'fn', 'fpr', 'fdp', 'mse_a', 'attempt_s', 'missed_success', 'missed_corrected',
         'end_gap', *FLAGS}
TRACE = (*FUNCTION, 'w1_mean_rms', 'w1_sd', 'loc_norm', 'scale_mean', 'mu_step', 'flow_loc_gap',
         'gate_mean', 'path_rate', 'train_r2', 'a_r2', 'clip_rate', 'pre_draw', 'pre_signal',
         *(f'{layer}_{field}' for layer in ('x', 'h1', 'h2', 'h3') for field in ('amp', 'pip_count')))
HIGH = ('20x40', '20x20x20')
DID = ('R3-GH', 'R0-GH', 'R3-G0', 'R0-G0')


def contrasts():
    """Ordered A-B or (A-B)-(C-D). Fixed before scoring the confirmation data."""
    sync = [('GH', 'G0'), ('GX', 'G0'), ('GL', 'G0')]
    temp = [('TX', 'G0'), ('TH', 'G0'), ('TB', 'G0')]
    for a, b in sync + [('GH', 'GL'), ('GH', 'GX')] + temp + [
            ('TX', 'TH'), ('TX', 'TB'), ('TH', 'TB')]:
        yield 'R0-'+a, 'R0-'+b
    for rwf in ('R1', 'R2', 'R3'):
        yield rwf+'-GH', rwf+'-G0'
    for gate in ('G0', 'GH'):
        for a, b in [('R1', 'R0'), ('R2', 'R0'), ('R3', 'R0'), ('R3', 'R2'), ('R3', 'R1')]:
            yield a+'-'+gate, b+'-'+gate
    yield DID
    for h in HIGH:
        comparisons = sync + [('GX', 'GH'), ('GX', 'GL')]
        if h == HIGH[1]:
            comparisons += temp + [('TH', 'TX')]
        for a, b in comparisons:
            yield h+'-'+a, h+'-'+b
    for gate in ('G0', 'GX', 'GH', 'GL'):
        yield HIGH[1]+'-'+gate, HIGH[0]+'-'+gate


def _extra(run):
    """Flags on terminal natural draws. Preserve undefined quantities."""
    known = not run['unknown']
    if run['corrected'] != (run['success'] and not run['b_near_constant']):
        raise ValueError('Inconsistent corrected outcome')
    if run['failure_type'] not in FAILURES or (run['failure_type'] == 'success') != run['corrected']:
        raise ValueError('Inconsistent failure type')
    if not run.get('structure_valid'):
        return
    x, h = run['all_inputs'], run['all_hidden']
    gap = None
    if finite(run.get('end_train_r2')) and finite(run.get('end_a_r2')):
        gap = run['end_train_r2'] > 0 and run['end_a_r2'] <= 0
    run.update(only_inputs_full=x and not h, only_hidden_full=h and not x,
               all_inputs_failed=x and not run['corrected'] if known else None,
               train_good_a_bad=gap,
               all_input_gap=x and not run['corrected'] and gap if known else None)
    if finite(run.get('path_mean')) and run.get('path_max'):
        run['hidden_density'] = run['path_mean']/run['path_max']
    if run.get('pip') is not None:
        pip = np.asarray(run['pip'][:run['p']], float)
        run.update(pip_x_mean=float(pip.mean()), pip_x_p10=float(np.quantile(pip, .1)),
                   pip_x_p90=float(np.quantile(pip, .9)))


def _vectors(block, lock):
    v = old._vectors(block, lock)
    for name in METRICS:
        if name not in v:
            v[name] = np.array([r.get(name) for r in block]+[np.nan], float)[v['r']]
    return v


def _mean_n(values):
    v = values[np.isfinite(values)]
    return (float(v.mean()), len(v)) if len(v) else (None, 0)


def _cell(tag, vals, idx):
    row = dict(tag, planned_n=len(idx))
    for col in EVENTS:
        row[col+'_n'] = int(vals[col][idx].sum())
        row[col+'_rate'] = row[col+'_n']/len(idx)
    for measure in ('success', 'corrected'):
        if row['any_'+measure+'_n'] != sum(row[p+measure+'_n'] for p in ('', 'missed_', 'unknown_with_')):
            raise ValueError('Success accounting mismatch')
    for scope in ('', 'success', 'corrected'):
        ids = idx if not scope else idx[vals[scope][idx]]
        for metric in CORE if scope else METRICS:
            k = scope+'_'+metric if scope else metric
            row[k], row[k+'_n_obs'] = _mean_n(vals[metric][ids])
    fp = vals['fp'][idx]
    valid = np.isfinite(fp)
    row['fp_median'] = float(np.median(fp[valid])) if valid.any() else None
    row['fp_max'] = int(fp[valid].max()) if valid.any() else None
    row['fp_max_r'] = (' '.join(map(str, np.unique(vals['r'][idx[fp == row['fp_max']]])))
                       if valid.any() else '')
    return row


def _aggregate(tag, rows):
    row = dict(tag, planned_n=sum(t['planned_n'] for t in rows), data_n=len(rows))
    for col in EVENTS:
        row[col+'_rate'] = mean(r[col+'_rate'] for r in rows)
        row[col+'_n'] = sum(r[col+'_n'] for r in rows)
        row[col+'_data_n'] = sum(r[col+'_n'] > 0 for r in rows)
    for name in rows[0]:
        if name.endswith('_n_obs'):
            metric = name[:-6]
            row[metric] = mean(t[metric] for t in rows)
            row[name] = sum(t[name] for t in rows)
            row[metric+'_data_n'] = sum(finite(t[metric]) for t in rows)
    fp = [t['fp_median'] for t in rows if finite(t['fp_median'])]
    row['fp_median'] = float(np.median(fp)) if fp else None
    row['fp_max'] = max((t['fp_max'] for t in rows if finite(t['fp_max'])), default=None)
    row['fp_extreme_seeds'] = ' '.join(str(t['data_seed']) for t in rows
                                       if finite(t['fp_max']) and t['fp_max'] == row['fp_max'])
    cols = ('success_rate', 'corrected_rate', 'any_corrected_rate', 'missed_corrected_rate',
            *CORE, 'all_input_gap', 'all_hidden_zero', 'no_route', 'attempt_s')
    bounds = intervals([[t[k] for k in cols] for t in sorted(rows, key=lambda t: t['data_seed'])])
    for k, (lo, hi) in zip(cols, bounds, strict=True):
        row[k+'_lo'], row[k+'_hi'] = lo, hi
    return row


def budgets(runs, locks, pilot=False):
    policy, winners, grids, aligned = [], [], [], {}
    for key, block in sorted(groups(runs, *old.DATA).items()):
        block.sort(key=lambda x: x['r'])
        tag = pick(block[0], (*TAGS, 'data_seed'))
        v = _vectors(block, locks[key])
        single = _vectors(block, {1 << t['r']: t['r'] for t in block})
        modes = {'single': (single, np.arange(len(block)))}
        for k in range(1, len(block)+1):
            ids = np.flatnonzero(v['k'] == k)
            if len(ids) != math.comb(len(block), k):
                raise ValueError('Incomplete subset budget')
            grids.append(_cell(dict(tag, k=k), v, ids))
            if k == 5:
                modes['enum5'] = (v, ids)
        for label, mask in ([('pilot', 1)] if pilot else [('first5', 31), ('best10', 1023)]):
            ids = np.flatnonzero(v['mask'] == mask)
            chosen = old._chosen(block, v, label, int(ids[0]))
            chosen.update(tag)
            winners.append(chosen)
            modes[label] = (v, ids)
        for mode, (vec, ix) in modes.items():
            policy.append(_cell(dict(tag, mode=mode), vec, ix))
            aligned.setdefault((tag['name'], mode), {})[tag['data_seed']] = {
                col: vec[col][ix] for col in (*CONTRAST, 'unknown', 'mask')}
    def aggregate(rows, mode):
        return [_aggregate(pick(block[0], (*TAGS, mode)), block)
                for _, block in sorted(groups(rows, 'name', mode).items())]
    return aggregate(policy, 'mode'), policy, winners, aggregate(grids, 'k'), grids, aligned


@lru_cache(None)
def _weights(n):
    # Same draws of entire datasets for every configuration and all its subsets.
    return np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1/n), size=REPS).astype(float)


def intervals(x):
    """The denominator is resampled too. A draw without usable pairs is undefined."""
    a = np.asarray(x, float)
    w = _weights(len(a))
    ok = np.isfinite(a)
    num, den = w @ np.where(ok, a, 0.), w @ ok.astype(float)
    sims = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    for v in sims.T:
        obs = v[np.isfinite(v)]
        yield tuple(map(float, np.quantile(obs, (.025, .975)))) if obs.size else (None, None)


def _pairs(tag, seed, arms):
    a, b = arms[:2]
    n = max(len(g['mask']) for g in arms)
    if any(len(g['mask']) > 1 and not np.array_equal(g['mask'], a['mask'])
           for g in arms[1:] if len(a['mask']) > 1):
        raise ValueError('Mismatched subset masks')
    row = dict(tag, data_seed=seed, planned_pairs=n)
    weights = (1., -1., -1., 1.)[:len(arms)]
    deltas = {metric: sum(w*g[metric] for w, g in zip(weights, arms, strict=True))
              for metric in CONTRAST}
    for name, delta in deltas.items():
        row['delta_'+name], row[name+'_n'] = _mean_n(delta)
    if len(arms) == 2:
        # Descriptive sign pattern only, never a new definition of success.
        matched = np.isfinite(deltas['r2']) & np.isfinite(deltas['c_h']) & np.isfinite(deltas['r2_int'])
        row['function_pairs'] = int(matched.sum())
        row['only_total_improves'] = int((matched & (deltas['r2'] > 0) & (deltas['c_h'] <= 0)
                                          & (deltas['r2_int'] <= 0)).sum())
    for flag in ('corrected', 'success'):
        same = np.logical_and.reduce(np.broadcast_arrays(*(x[flag] for x in arms)))
        row[flag+'_common'] = int(same.sum())
        if len(arms) == 2:
            known = ~(a['unknown'] | b['unknown'])
            row[flag+'_rescued'] = int((known & a[flag] & ~b[flag]).sum())
            row[flag+'_lost'] = int((known & ~a[flag] & b[flag]).sum())
            row[flag+'_neither'] = int((known & ~a[flag] & ~b[flag]).sum())
            row[flag+'_unknown'] = int((~known).sum())
            if sum(row[flag+'_'+s] for s in ('common','rescued','lost','neither','unknown')) != n:
                raise ValueError('Unmatched success accounting')
        for m in CORE:
            name = flag+'_common_'+m
            row['delta_'+name], row[name+'_n'] = _mean_n(deltas[m][same])
    return row


def _paired_summary(tag, cells):
    row = dict(tag, data_n=len(cells), planned_pairs=sum(t['planned_pairs'] for t in cells))
    keys = [k for k in cells[0] if k.startswith('delta_')]
    bounds = intervals([[t[k] for k in keys] for t in cells])
    for k, (lo, hi) in zip(keys, bounds, strict=True):
        metric = k[6:]
        values = [t[k] for t in cells if finite(t[k])]
        row[k] = mean(values)
        row[metric+'_n'] = sum(t[metric+'_n'] for t in cells)
        row[metric+'_n_data'] = len(values)
        row[metric+'_positive'] = sum(v > 0 for v in values)
        better_low = metric.split('_common_')[-1] in LOWER
        row[metric+'_better'] = sum((v < 0 if better_low else v > 0) for v in values)
        row[metric+'_lo'], row[metric+'_hi'] = lo, hi
    for k in cells[0]:
        if k.startswith(('success_', 'corrected_')) and not k.endswith('_n'):
            row[k] = sum(t[k] for t in cells)
            row[k+'_datasets'] = sum(t[k] > 0 for t in cells)
    for k in ('function_pairs', 'only_total_improves'):
        if k in cells[0]:
            row[k] = sum(t[k] for t in cells)
    return row


def paired(aligned):
    summary, detail = [], []
    comparisons = [(names, (mode,)*len(names)) for names in contrasts() for mode in MODES]
    comparisons.extend(((name, name), ('best10', m)) for name, mode in sorted(aligned)
                       if mode == 'best10' for m in ('first5', 'enum5'))
    for names, modes in comparisons:
        arms = [aligned[k] for k in zip(names, modes, strict=True)]
        seeds = sorted(arms[0])
        if any(sorted(g) != seeds for g in arms):
            raise ValueError('Unpaired data seeds')
        tag = dict(contrast=' vs '.join(names), mode=modes[0], reference_mode=modes[1],
                   difference_in_differences=len(names)==4)
        cells = [_pairs(tag, s, [g[s] for g in arms]) for s in seeds]
        detail.extend(cells)
        summary.append(_paired_summary(tag, cells))
    return summary, detail


def _failures(runs, winners):
    """Mutually exclusive classes and overlapping binary flags have separate tables."""
    hist, cross = [], []
    by = {(name, 'single'): rows for (name,), rows in groups(runs, 'name').items()}
    by.update(groups(winners, 'name', 'mode'))
    for (_, mode), rows in sorted(by.items()):
        tag = dict(pick(rows[0], TAGS), mode=mode, planned_n=len(rows))
        counted = Counter(t['failure_type'] for t in rows)
        if sum(counted[s] for s in FAILURES) != len(rows):
            raise ValueError('Incomplete failure counts')
        for label in FAILURES:
            sub = [t for t in rows if t['failure_type'] == label]
            rec = dict(tag, failure_type=label, n=len(sub),
                       cases=' '.join(f"{t['data_seed']}/{t['r']}" for t in sub))
            seeds = groups(sub, 'data_seed')
            for k in ('r2', 'c_h', 'r2_int', 'fp', 'recall6', 'end_gap', 'path_rate',
                      'end_w1_flow_draw_sd', 'pip_x_mean'):
                m = [mean(t.get(k) for t in g) for g in seeds.values()]
                rec[k], rec[k+'_data_n'] = mean(m), sum(map(finite, m))
            for k in (*FLAGS, 'success', 'corrected'):
                rec[k+'_n'] = sum(bool(t.get(k)) for t in sub)
            hist.append(rec)
        fields = (*FLAGS, 'success', 'corrected')
        v = np.array([[t.get(k) for k in fields] for t in rows], float)
        for i, j in combinations_with_replacement(range(len(fields)), 2):
            a, b = v[:, i], v[:, j]
            known = np.isfinite(a) & np.isfinite(b)
            rec = dict(tag, left=fields[i], right=fields[j], unknown_n=int((~known).sum()))
            for k, mask in (('both', (a==1)&(b==1)), ('neither', (a==0)&(b==0)),
                            ('left_only', (a==1)&(b==0)), ('right_only', (a==0)&(b==1))):
                rec[k+'_n'] = int(mask.sum())
            if sum(rec[k+'_n'] for k in ('both', 'neither', 'left_only', 'right_only', 'unknown')) != len(rows):
                raise ValueError('Failure flag count mismatch')
            cross.append(rec)
    return hist, cross


def _trace_index(runs, trajectory):
    """Index by actual start. A winner is projected back to earlier times only after selection."""
    by = {(t['name'], t['data_seed'], t['r']): t for t in runs}
    grids = defaultdict(dict)
    first = {}
    for row in trajectory:
        name, seed, r = row['name'], row['data_seed'], row['r']
        step, draws, readout = row['step'], row['draws'], row['readout']
        run = by[name, seed, r]
        key = name, step, draws, readout
        if ((seed, r) in grids[key] or readout not in ('full', 'training', 'natural')
                or draws not in (64, 500) or row['config_id'] != run['config_id']):
            raise ValueError(f'Unexpected or duplicate probe {key}')
        grids[key][seed, r] = row
        if draws != 64 or readout != 'natural':
            continue
        # Predeclared descriptive threshold, never used to control training.
        widths = [run['p'], *map(int, run['hidden'].split('x'))]
        for layer, width in zip(('x', 'h1', 'h2', 'h3'), widths):
            count = row.get(layer+'_pip_count')
            if finite(count) and count <= width/2:
                k = (name, seed, r, layer)
                first[k] = min(first.get(k, step), step)
        if finite(row.get('path_rate')) and row['path_rate'] < .1:
            k = (name, seed, r, 'low_route')
            first[k] = min(first.get(k, step), step)
    for (name, seed, r), t in by.items():
        for layer in ('x', 'h1', 'h2', 'h3', 'low_route'):
            t['first_'+layer+'_step'] = first.get((name, seed, r, layer))
    return by, grids


def _recovery(by, grids):
    """Follow the same draw protocol and start to distinguish fitting from retention."""
    rows = []
    for (name, step, draws, readout), block in sorted(grids.items()):
        if not name.startswith('R') or readout != 'full':
            continue
        natural = grids.get((name, step, draws, 'natural'), {})
        for (s, r), before in block.items():
            after = natural.get((s, r), {})
            if not any(finite(v.get('r2_int')) for v in (before, after)):
                continue
            run = by[name, s, r]
            rec = dict(name=name, data_seed=s, r=r, step=step, draws=draws,
                       selected_full=run['selected_full'])
            for k in ('c_h', 'r2_int'):
                x, y = before.get(k), after.get(k)
                rec['full_'+k], rec['natural_'+k] = x, y
                rec['natural_minus_full_'+k] = y-x if finite(x) and finite(y) else None
            valid = all(finite(rec[col+'_'+k]) for col in ('full','natural') for k in ('c_h','r2_int'))
            rec['both_readouts_scorable'] = valid
            if valid:
                pos = before['c_h']>0 and before['r2_int']>0
                kept = after['c_h']>0 and after['r2_int']>0
                rec.update(full_both_positive=pos, full_neither_positive=before['c_h']<=0 and before['r2_int']<=0,
                           natural_both_positive=kept, lost_under_natural=pos and not kept,
                           kept_under_natural=pos and kept)
            if draws==500 and run.get('structure_valid'):
                selected = [p for p in PAIRS if run.get('both_'+p)]
                if all(finite(after.get('r2_int_'+p)) for p in selected):
                    rec['selected_pair_count'] = len(selected)
                    rec['selected_nonpositive_count'] = sum(after['r2_int_'+p]<=0 for p in selected)
            rows.append(rec)
    return rows


def _probe_means(rows, data_seeds):
    # Rows contain a matched training start or the start chosen by A.
    by_seed = groups(rows, 'data_seed')
    x = np.empty((len(data_seeds), len(TRACE)))
    x.fill(np.nan)
    n = np.zeros(len(TRACE), int)
    for i, s in enumerate(data_seeds):
        block = by_seed.get((s,))
        if block:
            values = np.array([[t.get(k) for k in TRACE] for t in block], float)
            valid = np.isfinite(values)
            d = valid.sum(axis=0)
            n += d
            np.divide(np.where(valid, values, 0.).sum(axis=0), d, out=x[i], where=d>0)
    rec = dict(n=len(rows), data_n=len(by_seed))
    for j, key in enumerate(TRACE):
        rec[key], rec[key+'_data_n'] = _mean_n(x[:, j])
        rec[key+'_n'] = int(n[j])
    return rec


def trajectory_tables(runs, trajectory, pilot=False):
    by, grids = _trace_index(runs, trajectory)
    data = sorted({t['data_seed'] for t in runs})
    views, detail, intervals_by_time = [], [], []
    # Value maps are small: (seed,start) for matched fits, (seed,None) for strategies.
    arms = {}
    for (name, step, draws, readout), block in sorted(grids.items()):
        tag = dict(name=name, step=step, draws=draws, readout=readout)
        full = {(s, None): row for (s, r), row in block.items() if by[name, s, r]['selected_full']}
        subsets = [('single', block), ('pilot' if pilot else 'best10', full)]
        if name.startswith('20x') and draws == 64:
            for k in ('corrected', 'all_input_gap', 'all_hidden_zero', 'no_route'):
                subsets.append((k, {(s, r): row for (s, r), row in block.items()
                                    if by[name, s, r].get(k)}))
        for mode, rows in subsets:
            if mode in ('single', 'best10') and name.startswith('R'):
                arms[name, mode, step, draws, readout] = rows
            if rows:
                views.append(dict(tag, mode=mode, **_probe_means(rows.values(), data)))
    recovery = _recovery(by, grids)
    if pilot:
        return views, intervals_by_time, detail, recovery
    times = sorted({key[2:] for key in arms})
    for names in contrasts():
        if not names[0].startswith('R'):
            continue
        for step, draws, readout in times:
            if step < 300:
                continue
            for mode in ('single', 'best10'):
                # Until W all gates within each R share exactly one training trajectory.
                if step == 300 and mode == 'single' and not all(k.endswith('-G0') for k in names):
                    continue
                selected = [arms.get((n, mode, step, draws, readout), {}) for n in names]
                tag = dict(contrast=' vs '.join(names), mode=mode, readout=readout, step=step, draws=draws)
                cells = []
                for seed in data:
                    candidates = [(seed, r) for r in range(10)] if mode == 'single' else [(seed, None)]
                    matched = [k for k in candidates if all(k in a for a in selected)]
                    rec = dict(tag, data_seed=seed, planned_pairs=len(candidates))
                    for k in ('r2', 'c_h', 'r2_int'):
                        delta = [math.fsum(w*a[j][k] for a, w in zip(selected, (1, -1, -1, 1)))
                                 for j in matched if all(finite(a[j].get(k)) for a in selected)]
                        rec['delta_'+k], rec[k+'_n'] = mean(delta), len(delta)
                    cells.append(rec)
                detail.extend(cells)
                intervals_by_time.append(_paired_summary(tag, cells))
    return views, intervals_by_time, detail, recovery


def _overview(policy, comparisons, pilot):
    lookup = {(t['contrast'], t['reference_mode']): t for t in comparisons if t['mode']=='best10'}
    for (name,), rows in sorted(groups(policy, 'name').items()):
        rec = pick(rows[0], TAGS)
        for t in rows:
            vals = pick(t, ('planned_n', 'success_n', 'corrected_n', 'corrected_rate',
                            'any_success_n', 'any_corrected_n', 'missed_success_n', 'missed_corrected_n',
                            'unknown_n', 'reclassified_n', 'r2', 'r2_n_obs', 'mse_a', 'c_h', 'r2_int',
                            'recall4', 'recall6', 'fp', 'fp_median', 'fp_max', 'fp_extreme_seeds',
                            'all_input_gap', 'all_hidden_zero', 'no_route', 'attempt_s'))
            rec.update({t['mode']+'_'+k: v for k, v in vals.items()})
        if not pilot:
            pair = lookup[name+' vs '+name, 'first5']
            rec.update(pick(pair, ('corrected_rescued', 'corrected_lost', 'corrected_unknown',
                                   'success_rescued', 'success_lost', 'success_unknown',
                                   'delta_attempt_s', 'delta_r2')))
        yield rec


def summarize(out, runs, choices, trajectory, registered, pilot=False):
    """Verify every A lock again before reduction. Write only small deterministic tables."""
    from . import report
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    runs = sorted(runs, key=lambda r: (r['name'], r['data_seed'], r['r']))
    choices = sorted(choices, key=lambda r: (r['config_id'], r['data_seed'], r['mask']))
    locks = old.verify(runs, choices, registered)
    sizes = (len(runs), len(locks), len(choices), len({t['name'] for t in runs}))
    if sizes != ((24,24,24,24) if pilot else (2400,240,245520,24)):
        raise ValueError(f'Unexpected size of locked study {sizes}')
    for run in runs:
        _extra(run)
    views, trace, trace_data, recovery = trajectory_tables(runs, trajectory, pilot)
    policy, cells, winners, k_summary, grids, aligned = budgets(runs, locks, pilot)
    differences, detail = ([], []) if pilot else paired(aligned)
    overview = list(_overview(policy, differences, pilot))
    hist, cross = _failures(runs, winners)
    costs = [dict(pick(rows[0], TAGS), n=len(rows), steps=sum(t['steps'] for t in rows),
                  numeric_failures=sum(bool(t.get('numeric_failure')) for t in rows),
                  prior_attempts=sum(t.get('prior_attempts') or 0 for t in rows),
                  **{k: total(t.get(k) for t in rows) for k in COSTS})
             for rows in groups(runs, 'name').values()]
    changes = [dict(pick(r, (*FIT, 'name', 'r2', 'b_sd', 'selected_full', 'selected_first5')),
                    reason='b_sd_below_1e-4') for r in runs if r['reclassified']]
    tables = {'runs.csv': runs, 'winners.csv': winners, 'subset_choices.csv.gz': choices,
              'overview.csv': overview, 'policy.csv': policy, 'policy_by_data.csv.gz': cells,
              'k_summary.csv': k_summary, 'k_by_data.csv.gz': grids,
              'paired.csv': differences, 'paired_by_data.csv.gz': detail,
              'failure_types.csv': hist, 'failure_overlap.csv.gz': cross, 'costs.csv': costs,
              'trace_summary.csv.gz': views, 'trace_paired.csv.gz': trace, 'recovery.csv.gz': recovery,
              'trace_paired_by_data.csv.gz': trace_data}
    counts = {name: _csv(out/name, rows, None if rows else ('contrast','mode'))
              for name, rows in tables.items()}
    counts['reclassified.csv'] = _csv(out/'reclassified.csv', changes,
            (*FIT, 'name', 'r2', 'b_sd', 'selected_full', 'selected_first5', 'reason'))
    summary = dict(runs=len(runs), groups=len(locks), subsets=len(choices), changed=len(changes),
                   bootstrap_seed=BOOT_SEED, bootstrap_replicates=REPS, tables=counts, costs=costs,
                   numeric_failures=sum(c['numeric_failures'] for c in costs),
                   overview=[pick(t, (*TAGS, 'mode', 'planned_n', 'success_n', 'corrected_n',
                                      'unknown_n', 'any_success_n', 'any_corrected_n', 'missed_success_n',
                                      'missed_corrected_n', 'r2', 'r2_n_obs', 'c_h', 'r2_int', 'recall6',
                                      'fp', 'path_rate', 'attempt_s')) for t in policy])
    report.render(out, tables, summary, pilot)
    return summary
