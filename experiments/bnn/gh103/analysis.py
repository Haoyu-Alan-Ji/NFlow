"""Read-only reconstruction from locked A decisions, joint draws and blind corner predictions."""
import gzip
import json
import math
from contextlib import ExitStack

import numpy as np

from ..activation600 import analysis as old
from ..depth_tuning.analysis import _csv
from ..depth_tuning.stats import finite, mean, pick
from ..gh500 import analysis as gh
from ..rwf_gating.analysis import _emitters, _compact
from . import design as d, protocol, stats

INDEX = (*stats.KEY, 'recipe', 'config_id')
LAYERS = ('x', 'h1', 'h2')


def _archive(root, t, rev, pilot, data):
    path = protocol.folder(root, t)
    f = protocol.read(path/'done.json')
    probe = json.loads(gzip.decompress((path/'probes.json.gz').read_bytes()))
    with np.load(path/'arrays.npz', allow_pickle=False) as z:
        arrays = {k:z[k] for k in z.files if not k.startswith('xi_')}
    start = d.boundaries(t['config'], pilot)[1] if t['group'] in d.BRANCHES else 0
    expected = [s for s in d.checkpoints(t['config'], pilot) if start <= s <= f['steps']]
    actual = [cp['step'] for cp in probe]
    if (actual != expected and not (f['numeric_failure'] and actual == expected[:-1])
            or any(len(v) != len(probe) for k,v in arrays.items() if k.startswith('probe_'))
            or len(arrays.get('grad_norm', ())) != max(0, f['steps']-start)):
        raise ValueError(f"Missing trajectory for {t['group']} {t['run_seed']}")
    if t['group'] == 'prefix':
        return f, probe, arrays, {}, {}
    if not protocol.replay_valid(root, t, rev):
        raise ValueError('Invalid corner archive')
    path = protocol.replay_dir(root, t)
    replay = protocol.read(path/'done.json')
    with np.load(path/'corners.npz', allow_pickle=False) as z:
        corners = {int(k):z[k] for k in z.files}
    needed = set(d.diff(t['config'], pilot)) & {cp['step'] for cp in probe}
    if f['numeric_failure']:
        needed.discard(t['endpoint'])
    if (any(f[k] != replay[k] for k in ('device', 'cpu_threads', 'mkl_cbwr')) or
            f['device'] != 'cpu' or replay['replacement_sha'] != data['replacement_sha'] or
            set(corners) != needed or any(v.shape != (3,3,4,1000) for v in corners.values())):
        raise ValueError('Incorrect target, replay environment or coverage')
    return f, probe, arrays, replay, corners


def _latent(row, cp, emit, keys):
    """Per-draw counts stay on the natural row. The large latent sample has no B prediction."""
    for name, prefix in (('latent', ''), ('high', 'high_')):
        z = cp.get(name)
        if not z:
            continue
        row[prefix+'seed'] = z['seed']
        row[prefix+'draws'] = z['draws']
        for layer in LAYERS:
            v = z[layer]
            for k,value in v.items():
                if not isinstance(value, list):
                    row[prefix+layer+'_'+k] = value
            row[prefix+layer+'_open_counts'] = ' '.join(map(str,v['open_counts']))
            if len(v['open_counts']) != z['draws'] or sum(x>.5 for x in v['pip']) != v['selected']:
                raise ValueError('Invalid per-draw opening counts or PIP rule')
            for i,values in enumerate(zip(v['pip'], v['amp'], v['pip_se'], v['amp_se'], strict=True), 1):
                emit(*keys, row['step'], z['draws'], layer, i, *map(_compact,values))
        if (prefix and z['draws'] < 4096 or not prefix and
            (row['draws'] != z['draws'] or row['x_pip_n'] != z['x']['selected'])):
            raise ValueError('Inconsistent latent diagnostic counts')
        for label, sl in (('signal', slice(0,10)), ('noise', slice(10,None))):
            for kind in ('pip', 'amp'):
                row[prefix+label+'_'+kind] = mean(z['x'][kind][sl])


def _trace(t, run, f, probe, arrays, corners, data, pilot, emit, history=False):
    """Reuse GH500's three-readout diagnostics. Never assign a new statistic to an old step."""
    keys = tuple(run[k] for k in INDEX)
    def past_pip(*cells):
        if history:
            emit['pip'](*keys, *cells[len(gh.INDEX):], None, None)
    def interaction(*cells):
        emit['int'](*keys, *cells[len(gh.INDEX):])
    points = d.boundaries(t['config'], pilot)
    traces = list(gh._trace(t, run, f, probe, arrays, corners, data, points,
                            dict(pip=past_pip, int=interaction)))
    checks = probe + ([f['final_check']] if 'final_b' in arrays else [])
    if len(traces) != len(checks)*3:
        raise ValueError('Missing readout')
    for i, cp in enumerate(checks):
        for row in traces[3*i:3*i+3]:
            row.update(pick(run, stats.KEY))
        row = traces[3*i+2]
        final = i == len(probe)
        gates, amp = ((arrays['gates'], arrays['amplitudes']) if final else
                      (arrays['probe_gates'][i], arrays['probe_amplitudes'][i]))
        for label, sl in (('signal', slice(0,10)), ('noise', slice(10,200))):
            pip = gates[:,sl].mean(0)
            row[label+'_selected'] = int((pip>.5).sum())
            row[label+'_pip'] = float(pip.mean())
            row[label+'_amp'] = float(amp[:,sl].mean(dtype=float))
        if not history:
            raw, margin = ((arrays['raw_margin'], arrays['gate_margin']) if final else
                           (arrays['probe_raw_margin'][i], arrays['probe_effective_margin'][i]))
            predicted = raw.copy()
            if run['group'] == '2B':
                predicted[:,:200] -= .05
            if not np.array_equal(predicted, margin) or not np.array_equal(margin>0, gates):
                raise ValueError('Raw or effective per-draw margins disagree with opening events')
            if 'latent' not in cp:
                raise ValueError('Missing new latent diagnostics')
            _latent(row, cp, emit['pip'], keys)
            for field in ('c', 'selected', 'pip_mean', 'amp_mean'):
                row['mc_gap_'+field] = stats.difference(row['x_'+field], row.get('high_x_'+field))
        else:
            for layer, block in zip(LAYERS, np.split(gates,[200,220],axis=1), strict=True):
                row[layer+'_open_counts'] = ' '.join(map(str, block.sum(axis=1)))
                row[layer+'_pip_mean'] = float(block.mean())
        if row['step'] == 375 and row['draws'] == 64:
            run['inputs375'] = row['x_pip_n']
            if 'high' in cp:
                _attached375(run, row)
    return traces


def _attached375(run, row):
    run.update(c375=row['high_x_c'], c375_se=row['high_x_c_se'],
               effective375=row['high_x_effective_c'], inputs375_high=row['high_x_selected'])


def _snapshot(probe, arrays, step):
    for i, cp in enumerate(probe):
        if cp['step'] == step:
            return {k:arrays['probe_'+k][i].copy() for k in ('gates', 'amplitudes', 'b', 'raw_margin')}
    return None


def immediate(run, f, before, after):
    out = dict(pick(run, stats.KEY), paired=run['paired'], available=bool(before and after))
    if f.get('shift'):
        out.update(f['shift'])
    if not out['available']:
        return out
    g0, g1 = before['gates'], after['gates']
    a0, a1 = before['amplitudes'], after['amplitudes']
    if (not np.array_equal(g0[:,200:], g1[:,200:]) or not np.array_equal(a0[:,200:], a1[:,200:]) or
            not np.allclose(before['b'][:2], after['b'][:2], atol=2e-5, rtol=2e-5)):
        raise ValueError('Hidden or forced-input predictions changed before release')
    if run['group'] == '2B' and (not np.array_equal(before['raw_margin'], after['raw_margin']) or
                                (g1 & ~g0).any() or (a1 > a0+1.e-6).any()):
        raise ValueError('2B comparison must hold draws fixed and can only reduce gate amplitudes')
    hidden = (20,20)
    for label, g, a in (('before', g0, a0), ('after', g1, a1)):
        fields = gh._gate_stats(g, a, hidden)
        out.update({label+'_'+k:fields[k] for k in ('x_pip_n', 'x_amp', 'path_rate', 'hidden_paths')})
        out[label+'_pip'] = float(g[:,:200].mean())
    for key in ('x_pip_n', 'x_amp', 'path_rate', 'hidden_paths', 'pip'):
        out['delta_'+key] = out['after_'+key]-out['before_'+key]
    gap = after['b'][2].astype(float)-before['b'][2].astype(float)
    out.update(pred_rmse=float(np.sqrt(np.square(gap).mean())), pred_max=float(abs(gap).max()),
               changed_events=int((g1 != g0).sum()), draws=len(g0))
    return out


def _check_reference(run, stored):
    for field in ('corrected', 'exact', 'joint', 'K', 'n_x', 'n_h1', 'n_h2', 'fp', 'fn',
                  'r2', *gh.INTERACTIONS):
        a,b = run.get(field), stored.get(field)
        if a != b and not (finite(a) and finite(b) and math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)):
            raise ValueError(f'Changed historical score {run["run_seed"]} {field}')


def summarize(root, out, tasks, rows, choices, meta, pilot=False):
    frozen = protocol.read(root/'decisions/frozen.json')
    rev = meta['revision']
    if (frozen['revision'] != rev or frozen['decisions'] != len(choices) or
            frozen['choices_sha256'] != protocol.sha(root/'decisions/choices.json.gz')):
        raise ValueError('A must be locked before scoring B or support')
    sources = []
    old_choices = []
    if not pilot:
        from . import history
        past, prior_rev, prior_tasks, prior_rows, old_choices = history.load(root)
        sources.append((past, prior_rev, prior_tasks, prior_rows, True))
    sources.append((root, rev, tasks, rows, False))
    cal = protocol.read((root.parent if pilot else root)/'calibration.json')['scenarios'][d.SMOOTH]
    cache, prefixes = {}, {}
    runs, references, dynamics, costs, immediate_rows = [], [], [], [], []
    def target(t):
        if t['data_seed'] not in cache:
            cache[t['data_seed']] = old._data(root,t,cal)
        return cache[t['data_seed']]

    with ExitStack() as stack:
        counts, table = _emitters(stack,out)
        emit = dict(pip=table('inclusion.csv.gz', (*INDEX, 'step', 'draws', 'layer', 'index', 'pip',
                                                   'amplitude', 'pip_se', 'amplitude_se')),
                    int=table('interactions.csv.gz', (*INDEX, 'step', 'draws', 'readout', 'pair', 'den',
                                                      'sse', 'r2_int', 'reason', 'selected_both',
                                                      'selected_nonpositive')))
        for t in d.prefixes(pilot):
            data = target(t)
            f, probe, a, _, _ = _archive(root,t,rev,pilot,data)
            item = dict(t, paired=f['paired'], prefix_issue=f.get('prefix_issue',''), tau0=f.get('tau0'))
            trace = _trace(t,item,f,probe,a,{},data,pilot,emit)
            prefixes[t['run_seed']] = item, _snapshot(probe,a,t['endpoint'])
            costs.append(dict(pick(t, INDEX), **pick(f, ('steps', 'train_s', 'diag_s', 'wall_s', 'attempt_s',
                         'prior_attempts', 'peak_rss_mb', 'job_id', 'array_task', 'cpu_threads', 'numeric_failure',
                         'snapshot_s', 'intervention_s')),
                         planned_updates=t['updates'], updates=f['steps'], paired=item['paired'],
                         prefix_issue=item['prefix_issue']))
            dynamics.extend(trace)
        for src, version, batch, candidates, past in sources:
            for t,c in zip(batch,candidates,strict=True):
                data = target(t)
                if past:
                    f, probe, a, replay, corners = gh._archive(src,t,version,data,d.diff(t['config']))
                    candidate = pick(c, (*gh.INDEX, *stats.KEY, 'pool_id', 'steps', 'numeric_failure',
                                         'mse_a', 'eligible', 'rank_a', 'selected'))
                    candidate['numeric_failure'] = f['numeric_failure']
                else:
                    f, probe, a, replay, corners = _archive(src,t,version,pilot,data)
                    candidate = c
                run = gh.endpoint(t,candidate,f,a,data)
                updates = len(a.get('grad_norm', ()))
                run.update(updates=updates, clip_rate=f['clip_count']/updates if updates else None)
                run.update(replacement_sha=data['replacement_sha'], tau0=f.get('tau0'),
                           negative=run['r2'] < 0 if run['scorable'] else None)
                traces = _trace(t,run,f,probe,a,corners,data,pilot,emit,history=past)
                gh.recovery(run)
                if run['recipe'] == 'L1':
                    pref, before = prefixes[run['run_seed']]
                    if past:
                        run.update(tau0=pref['tau0'], paired=pref['paired'],prefix_issue=pref['prefix_issue'])
                        if pref['paired']:
                            if run.get('inputs375') != pref.get('inputs375'):
                                raise ValueError('Matched prefix changed historical PIP count')
                            run.update(pick(pref, ('c375', 'c375_se', 'effective375', 'inputs375_high')))
                    elif run['group'] in d.BRANCHES:
                        if run['paired'] and not pref['paired']:
                            raise ValueError('Unverified prefix counted as a strict match')
                        at = _snapshot(probe,a,pref['endpoint'])
                        immediate_rows.append(immediate(run,f,before,at))
                if past:
                    _check_reference(run,c)
                    references.append(run)
                else:
                    resource = old._resource(t,f,replay)
                    resource.update(pick(run, stats.KEY), planned_updates=t['updates'], updates=updates,
                                    snapshot_s=f.get('snapshot_s'), intervention_s=f.get('intervention_s'),
                                    paired=run['paired'], prefix_issue=run.get('prefix_issue',''))
                    costs.append(resource)
                    runs.append(run)
                for r in traces:
                    r['corrected'] = run['corrected']
                dynamics.extend(traces)
        original = {r['run_seed']:r for r in references if r['recipe'] == 'L1' and r['paired']}
        for row in dynamics:
            if row['group'] == 'prefix':
                row['corrected'] = original.get(row['run_seed'],{}).get('corrected')
    pairs = stats.pair(runs,references,pilot)
    candidates = [row for row in rows if row['pool_id']]
    tables = {'runs.csv':runs, 'reference.csv':references, 'candidates.csv':candidates,
              'choices.csv':choices, 'overview.csv':stats.overview(runs+references,choices+old_choices),
              'paired.csv':pairs, 'paired_summary.csv':stats.paired_summary(pairs),
              'dynamics.csv.gz':dynamics, 'resources.csv':costs, 'immediate.csv':immediate_rows}
    for name, records in tables.items():
        counts[name] = _csv(out/name, records, None if records else INDEX, compact=name=='dynamics.csv.gz')
    summary = dict(runs=len(runs), groups=len(choices), decisions=len(choices), candidates=len(candidates),
                   history_runs=len(references), history_decisions=len(old_choices), paired_rows=len(pairs),
                   paired=stats.count(pairs,'paired'), numeric_failures=stats.count(runs,'numeric_failure'),
                   tables=counts, overview=tables['overview.csv'],
                   updates=sum(c['updates'] for c in costs), planned_updates=sum(c['planned_updates'] for c in costs))
    from .report import render
    render(out,tables,summary,pilot)
    return summary
