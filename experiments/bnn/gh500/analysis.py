"""Post-lock evaluation of GH schedules including the same 100 archived historical starts."""
import gzip
import json
import math
from contextlib import ExitStack

import numpy as np

from ..depth_tuning import analysis as previous
from ..depth_tuning.stats import finite, mean, pick
from ..rwf_gating.analysis import (_compact, _emitters, prediction, replacements,
                                    difference, interaction_score, truth_diff)
from ..activation600 import analysis as old, projection
from ..activation600.diagnostics import LAYER_FIELDS, READOUTS
from ..u_init.stats import PAIRS
from . import design, stats
from .protocol import folder, read, replay_dir, replay_valid, sha

INDEX, POINT = old.INDEX, old.POINT
UPDATE = (*old.UPDATE,'lr_w1_scale','w1_scale_weight_update_rms','w1_scale_bias_update_rms')
LAYERS = ('x','h1','h2','h3')
ACTIVATION = (*old.ACTIVATION, *(f'h3_{k}' for k in LAYER_FIELDS))
GATES = tuple(g+'_'+field for g in LAYERS for field in ('open_n','pip_n','amp'))
INTERACTIONS = tuple(f'r2_int_{k}' for k in PAIRS)
TRACE = (*ACTIVATION,*UPDATE,*GATES,'readout_ell_per_n','readout_elbo_per_n',
         'r2','c_h','r2_int',*INTERACTIONS,'K','hidden_density',
         'path_rate','hidden_paths','edges_pruned_mean')


def recovery(row):
    """Interaction denominators, fit success and the joint objective have separate validity."""
    pairs = [row.get(k) for k in INTERACTIONS]
    k = sum(v > .5 for v in pairs) if all(map(finite,pairs)) else None
    row.update(K=k, worst_int=min(pairs) if k is not None else None)
    for threshold in (70,80,90):
        row[f'r{threshold}'] = row['r2']>=threshold/100 if finite(row.get('r2')) else None
    for j in (1,2,3):
        row[f'k{j}'] = k>=j if k is not None else None
    row['joint'] = row['k3'] and row['r90'] if k is not None and row['r90'] is not None else None
    return row


def structure(events,hidden):
    out = previous.structure(events,200,hidden)
    if out['structure_valid']:
        out.update(all_input=out['n_x']==200, hidden_paths=out['path_mean'],
                   hidden_density=out['path_mean']/out['path_max'],
                   hidden_sparsity=1-out['path_mean']/out['path_max'])
        for i,width in enumerate(hidden,1):
            out[f'all_h{i}'] = out[f'n_h{i}']==width
        out['all_hidden'] = all(out[f'all_h{i}'] for i in range(1,len(hidden)+1))
        out['retained_hidden'] = sum(out[f'n_h{i}'] for i in range(1,len(hidden)+1))
        if out['full_open'] != (out['all_hidden'] and out['all_input']):
            raise ValueError('Incorrect all-layer selection')
    return out


def endpoint(t,candidate,f,a,data):
    cfg = t['config']
    if (any(t[k]!=candidate[k] for k in INDEX) or t['gate']!='GH' or
            any(candidate[k]!=f[k] for k in ('steps','numeric_failure'))):
        raise ValueError('Mismatch between fitted model and candidate')
    hidden = cfg['hidden']
    widths = (200,*hidden,1)
    size = sum((u+1)*v for u,v in zip(widths,widths[1:]))
    expected = {'C-GH':4901,'D1':4881,'W2':9721,'D2':11361}.get(t['recipe'])
    if expected and expected!=size:
        raise ValueError('Incorrect parameter count')
    run = dict(candidate, **pick(f,('failure_step','data_hash','split_hash','clip_count','train_s','diag_s',
                                    'score_s','fit_wall_s','wall_s','attempt_s','prior_attempts','peak_rss_mb')))
    run.update(endpoint=t['endpoint'], p=200, hidden='x'.join(map(str,hidden)), parameters=size,
               made_lr=cfg['made_lr'], window=cfg.get('window',150), depth=len(hidden),
               path_capacity=math.prod(hidden),clip_rate=f['clip_count']/max(1, f['steps']))
    run.update(previous.signal(dict(run,b=data['b'],pred_b=a.get('pred_b'))))
    run.update(structure(a.get('gates'),hidden))
    if 'pred_train' in a:
        err = data['y']-a['pred_train']
        run['train_mse'] = float(np.square(err).mean()) if np.isfinite(err).all() else None
        if finite(run['train_mse']) and finite(run['mse_a']):
            run['gap'] = run['mse_a']-run['train_mse']
    old.classify(run)
    run['connected_low'] = (not run['no_route'] and run['r2']<=0
                            if run['structure_valid'] and run['scorable'] else None)
    return run


def _archive(root,t,rev,data,points):
    path = folder(root,t)
    f = read(path/'done.json')
    probe = json.loads(gzip.decompress((path/'probes.json.gz').read_bytes()))
    with np.load(path/'arrays.npz',allow_pickle=False) as z:
        arrays = dict(z)
    if not replay_valid(root,t,rev):
        raise ValueError('Invalid four-corner replay')
    dest = replay_dir(root,t)
    replay = read(dest/'done.json')
    if (any(f[k]!=replay[k] for k in ('device','cpu_threads','mkl_cbwr'))
            or f['device']!='cpu' or replay['replacement_sha']!=data['replacement_sha']):
        raise ValueError('Replay environment or replacement values differ')
    with np.load(dest/'corners.npz',allow_pickle=False) as z:
        corners = {int(k):z[k] for k in z.files}
    expected = set(points) & {cp['step'] for cp in probe}
    if f['numeric_failure']:
        expected.discard(t['endpoint'])
    if (set(corners)!=expected or any(v.shape!=(3,3,4,1000) for v in corners.values())
            or any(len(arrays[k])!=len(probe) for k in arrays if k.startswith('probe_'))
            or len(arrays['grad_norm'])!=f['steps']):
        raise ValueError('Post-lock replay or trajectory coverage mismatch')
    return f, probe, arrays, replay, corners


def _gate_stats(events,amp,hidden):
    """Readout-specific amplitudes. Natural opening events are shared across interventions."""
    cuts = np.cumsum((200,*hidden))[:-1]
    layers = np.split(events,cuts,axis=1)
    counts = np.array([b.sum(1,dtype=np.int64) for b in layers])
    paths = float(counts[1:].prod(0).mean())
    edges = (counts[:-1]*counts[1:]).sum(0)+counts[-1]
    out = dict(path_rate=float((counts>0).all(0).mean()),hidden_paths=paths,
               hidden_density=paths/math.prod(hidden),edges_pruned_mean=float(edges.mean()))
    for name,b,n,g in zip(LAYERS[:len(layers)],layers,counts,np.split(amp,cuts,axis=1),strict=True):
        out[name+'_open_n'] = float(n.mean())
        out[name+'_pip_n'] = int((b.mean(0)>.5).sum())
        out[name+'_amp'] = float(g.mean(dtype=float))
    return out


def _trace(t,run,f,probe,a,corners,data,points,emit):
    tags = pick(run,INDEX)
    key = tuple(tags.values())
    p = t['config']['p']
    hidden = t['config']['hidden']
    sequence = list(probe)
    if 'final_b' in a:
        sequence.append(f['final_check'])
    for i,cp in enumerate(sequence):
        final = i==len(probe)
        step, draws = cp['step'], 500 if final else 64
        if final:
            gates, amp, bpred = a['gates'], a['amplitudes'], a['final_b']
            current = amp
            if step!=t['endpoint'] or not np.array_equal(bpred[2],a['pred_b'],equal_nan=True):
                raise ValueError('Final natural prediction changed')
        else:
            gates, amp, current, bpred = (a['probe_'+k][i] for k in ('gates','amplitudes','training','b'))
        if (gates.dtype!=np.bool_ or gates.shape!=(draws,p+sum(hidden)) or bpred.shape!=(3,1000)
                or current.shape!=gates.shape or amp.shape!=gates.shape):
            raise ValueError('Invalid activation trajectory shape')
        force_x = step<=points[1]
        force_h = step<=points[0]
        if (bool(cp['force_x'])!=force_x or bool(cp['force_h'])!=force_h
                or not np.array_equal(current[:,:p],np.ones_like(amp[:,:p]) if force_x else amp[:,:p])
                or not np.array_equal(current[:,p:],np.ones_like(amp[:,p:]) if force_h else amp[:,p:])):
            raise ValueError('Wrong training intervention at checkpoint')
        if (force_x==force_h and not np.array_equal(bpred[1], bpred[0 if force_x else 2],equal_nan=True)):
            raise ValueError('Identical policies disagree')
        if finite(cp.get('elbo_per_n')) and not np.isclose(
                cp['elbo_per_n'],cp['ell_per_n']-cp['kl_per_n'],atol=1.e-6,rtol=2.e-5):
            raise ValueError('Training ELBO decomposition disagrees')
        pip, amplitude = gates.mean(0), amp.mean(0,dtype=float)
        begin = 0
        for layer, width in zip(LAYERS[:1+len(hidden)],(p,*hidden),strict=True):
            for col in range(width):
                emit['pip'](*key,step,draws,layer,col+1,float(pip[begin+col]),_compact(amplitude[begin+col]))
            begin += width
        for j,(label,prefix,g) in enumerate(zip(READOUTS,('forced_','training_',''),
                                                (np.ones_like(amp),current,amp),strict=True)):
            rec = dict(tags,step=step,draws=draws,readout=label,force_x=force_x,force_h=force_h)
            rec.update(since_switch=step-points[1], **_gate_stats(gates,g,hidden))
            rec.update(pick(cp,UPDATE))
            for field in ('ell_per_n','elbo_per_n'):
                source = (prefix or 'natural_')+field
                rec['readout_'+field] = cp.get(source,cp[field] if label=='training' else None)
            rec.update({k:cp.get(prefix+k) for k in ACTIVATION})
            rec.update(prediction(data['b'],bpred[j].astype(float),data['h']))
            rec['r2_int'] = None
            if step in corners and (final or step!=t['endpoint']):
                old._interactions(corners[step][j],bpred[j],data['diff'],gates,rec,emit['int'])
                recovery(rec)
            if final and label=='natural':
                if run['scorable'] and not np.isclose(run['r2'],rec['r2'],rtol=1.e-9,atol=1.e-12):
                    raise ValueError('Endpoint disagreement')
                if run['structure_valid'] and not np.isclose(rec['hidden_density'],run['hidden_density']):
                    raise ValueError('Inconsistent natural paths')
                if run['scorable']:
                    run.update(pick(rec, ('c_h','r2_minus_c_h','r2_int',*(f'r2_int_{k}' for k in PAIRS))))
            yield rec


def _stages(run,probe,points,norms,pilot):
    """Use actual warm-up updates, and exactly one common MC stream per temporal contrast."""
    warm,switch,end = points
    run['t_star'] = switch
    if len(norms)>=warm:
        run.update(warm_clip=float((norms[:warm]>40000).mean()), warm_grad=float(norms[:warm].mean(dtype=float)))
    by = {(r['step'],r['draws'],r['readout']):r for r in probe}
    early = by.get((switch,64,'natural'),{})
    after = by.get((switch+(1 if pilot else 25),64,'natural'),{})
    final = by.get((end,500,'natural'),{})
    for label,rec in (('warm',by.get((warm,64,'full'),{})), ('switch',early),
                      ('fixed375',by.get((5 if pilot else 375,64,'natural'),{})),
                      ('switch_train',by.get((switch,64,'training'),{})),
                      ('forced_final',by.get((end,500,'full'),{}))):
        for k in ('K','r2_int',*INTERACTIONS):
            run[label+'_'+k] = rec.get(k)
        if rec.get('K') is not None and run['K'] is not None:
            run[label+'_lost'] = sum(rec[k]>.5 and final[k]<=.5 for k in INTERACTIONS)
            run[label+'_gained'] = sum(rec[k]<=.5 and final[k]>.5 for k in INTERACTIONS)
    if early and after:
        run.update(pre_input=early['x_pip_n'], post_input=after['x_pip_n'],
                   jump_input=after['x_pip_n']-early['x_pip_n'],
                   post_full_input=after['x_pip_n']==200,
                   became_full_input=after['x_pip_n']==200 and early['x_pip_n']<200)
    if not pilot:
        a,b = (by.get((step,64,'training'),{}) for step in (1000,2000))
        if all(finite(r.get(k)) for r in (a,b) for k in ('train_mse','a_mse')):
            train = b['train_mse']-a['train_mse']
            valid = b['a_mse']-a['a_mse']
            run.update(late_train=train,late_a=valid,late_both_down=train<0 and valid<0,
                       late_a_up=train<0 and valid>0)


def _evaluate(root,rev,tasks,rows,emit,pilot):
    cal = read((root.parent if pilot else root)/'calibration.json')['scenarios'][design.SMOOTH]
    cache = {}
    for src,c in zip(tasks,rows,strict=True):
        seed,cfg = src['data_seed'],src['config']
        if seed not in cache:
            cache[seed] = old._data(root,src,cal)
        data = cache[seed]
        f, probe, a, replay, corners = _archive(root,src,rev,data,design.diff(cfg,pilot))
        if [r['step'] for r in probe]!=[v for v in design.checkpoints(cfg,pilot) if v<=f['steps']]:
            raise ValueError('Incomplete scheduled probes')
        if str(a['activation_id'].item())!=src['activation']:
            raise ValueError('Activation changed after fitting')
        t = design.historical(src) if c['source']=='history' else src
        run = endpoint(t,c,f,a,data)
        resource = old._resource(t,f,replay)
        resource.update(pick(c,('source','source_run','source_revision')))
        run.update(replay_s=replay['replay_s'],replay_attempt_s=replay['attempt_s'],
                   origin=c['source'],batch=c['source_run'],replacement_sha=data['replacement_sha'])
        points = design.boundaries(cfg,pilot)
        trace = list(_trace(t,run,f,probe,a,corners,data,points,emit))
        recovery(run)
        _stages(run,trace,points,a['grad_norm'],pilot)
        degrees = []
        for row in projection.estimate(data['basis'],a['pred_b'] if run['scorable'] else None):
            degrees.append(dict(pick(run,INDEX),**row))
            d = row['degree']
            run.update({f'g{d}':row['gain'],f'relative{d}':row['relative']})
        yield run,resource,trace,degrees


def summarize(root,out,tasks,rows,choices,meta,pilot=False):
    """A is frozen in the calling pipeline before any truth-dependent work begins."""
    frozen = read(root/'decisions/frozen.json')
    if (frozen['revision']!=meta['revision'] or frozen['decisions']!=len(choices)
            or frozen['choices_sha256']!=sha(root/'decisions/choices.json.gz')):
        raise ValueError('A decisions must be locked before scoring truth')
    sources = [(root,meta['revision'],tasks,rows)]
    decisions = list(choices)
    if not pilot:
        from . import history
        old_root,rev,old_tasks,old_rows,old_choices = history.load(root)
        sources.insert(0,(old_root,rev,old_tasks,old_rows))
        decisions.extend(old_choices)
    runs, trajectory, resources, degrees = [], [], [], []
    with ExitStack() as stack:
        counts, table = _emitters(stack,out)
        emit = dict(pip=table('inclusion.csv.gz',(*INDEX,'step','draws','layer','index','pip','amplitude')),
                    int=table('interactions.csv.gz',(*POINT,'pair','den','sse','r2_int','reason',
                                                     'selected_both','selected_nonpositive')))
        for source in sources:
            for run,resource,trace,estimates in _evaluate(*source,emit,pilot):
                runs.append(run)
                resources.append(resource)
                trajectory.extend(trace)
                degrees.extend(estimates)
                if len(runs)%100==0:
                    print('Verified GH starts',len(runs),flush=True)
    if not pilot:
        history.check_scores(old_root,runs)
    tables = {'resources.csv':resources,'degrees.csv':degrees,'trajectory.csv.gz':trajectory}
    candidates = [dict(c,origin=c['source'],batch=c['source_run']) for *_,block in sources for c in block]
    tables.update(stats.summarize(runs,decisions,candidates,trajectory,TRACE,pilot))
    for filename,records in tables.items():
        columns = None if records else stats.EMPTY_HEADERS[filename]
        counts[filename] = previous._csv(out/filename,records,columns,compact=filename=='trajectory.csv.gz')
    summary = dict(runs=len(runs),groups=len(decisions),decisions=len(decisions),new_runs=len(tasks),
                   new_groups=len(choices),new_decisions=len(choices),history_runs=len(runs)-len(tasks),
                   history_decisions=len(decisions)-len(choices),numeric_failures=sum(bool(r['numeric_failure']) for r in runs),
                   tables=counts,overview=tables['overview.csv'])
    from .report import render
    render(out,tables,summary,pilot)
    return summary
