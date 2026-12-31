"""Truth-dependent scores are constructed from sealed archives only after all A decisions."""
import gzip
import hashlib
import json
import math
from contextlib import ExitStack

import numpy as np

from ..depth_tuning import analysis as previous
from ..depth_tuning.stats import finite, mean, pick
from ..multistart550.datasets import _signal
from ..rwf_gating.analysis import (_compact, _emitters, difference, interaction_score, prediction,
                                    replacements, tail_terms, truth_diff)
from ..u_init.stats import PAIRS
from . import design, projection, stats
from .diagnostics import LAYER_FIELDS, READOUTS
from .protocol import data_dir, folder, read, replay_dir, replay_valid, sha


INDEX = ('cohort','scenario','name','activation','recipe','gate','config_id','data_seed','r','run_seed')
POINT = (*INDEX,'step','draws','readout')
UPDATE = ('loc_rms','loc_step_rms','w1_shift_weight_update_rms','w1_shift_bias_update_rms',
          'lr_base','lr_made','lr_w1_shift','grad_pre','clip_rate','elbo_per_n','ell_per_n','kl_per_n')
HIDDEN = tuple(f'h{i}_{k}' for i in (1,2) for k in LAYER_FIELDS)
ACTIVATION = ('train_mse','train_r2','a_mse','a_r2','gap',*HIDDEN)
GATES = tuple(g+'_'+field for g in ('x','h1','h2') for field in ('open_n','pip_n','amp'))
TRACE = (*ACTIVATION,*UPDATE,*GATES,'r2','c_h','r2_int','hidden_density','path_rate','hidden_paths')


def classify(row):
    """Retain the historical outcome and the stricter SD rule, including weak positives."""
    row['scorable'] = finite(row.get('r2'))
    row['category'] = previous.category(row.get('r2'), row)
    row['success'] = row['category'] == 'success'
    row['unknown'] = not (row['scorable'] and row['structure_valid'])
    row['b_near_constant'] = row['b_sd'] < 1.e-4 if row['scorable'] else None
    row['weak_positive'] = 0 < row['r2'] < .001 if row['scorable'] else None
    row['corrected'] = row['success'] and not row['b_near_constant']
    row['reclassified'] = row['success'] != row['corrected']
    if row.get('numeric_failure'):
        reason = 'numeric'
    elif not row['scorable']:
        reason = 'unscorable'
    elif not row['structure_valid']:
        reason = 'missing_structure'
    elif row['b_near_constant']:
        reason = 'near_constant'
    elif row['full_open']:
        reason = 'full_open'
    elif row['no_route']:
        reason = 'no_route'
    else:
        reason = 'success' if row['corrected'] else 'connected_nonpositive'
    row['failure_type'] = reason
    return row


def endpoint(t, candidate, f, a, data):
    """Rebuild the A-visible structure and audit it before scoring true support."""
    cfg = t['config']
    if any(t[k]!=candidate[k] for k in INDEX) or any(
            candidate[k]!=f[k] for k in ('steps','numeric_failure')):
        raise ValueError('Mismatch between fitted model and candidate')
    run = dict(candidate, **pick(f, ('failure_step','data_hash','split_hash','clip_count','train_s','diag_s',
                                    'score_s','fit_wall_s','wall_s','attempt_s','prior_attempts','peak_rss_mb')))
    run.update(endpoint=t['endpoint'], p=cfg['p'], hidden='x'.join(map(str,cfg['hidden'])),
               clip_rate=f['clip_count']/max(1, f['steps']))
    scores = previous.signal(dict(run, b=data['b'], pred_b=a.get('pred_b')))
    struct = previous.structure(a.get('gates'), cfg['p'], cfg['hidden'])
    if bool(struct['structure_valid']) != bool(candidate['structure_valid']):
        raise ValueError('A and B disagree on availability of column gates')
    if struct['structure_valid']:
        n_x, n_1, n_2 = (struct['n_'+key] for key in ('x','h1','h2'))
        flags = dict(all_input=n_x==cfg['p'], all_hidden=[n_1,n_2]==list(cfg['hidden']),
                     all_selected=struct['full_open'],
                     structure_eligible=not struct['no_route'] and not struct['full_open'])
        if (any(bool(candidate[k])!=v for k,v in flags.items()) or
                not np.allclose([candidate['hidden_paths'],candidate['hidden_density'],candidate['path_rate']],
                                [struct['path_mean'],struct['path_mean']/struct['path_max'],struct['path_rate']],
                                rtol=0,atol=1.e-14)):
            raise ValueError('The same joint draws must define sparse eligibility and B diagnostics')
        struct.update(any_pair=any(struct['both_'+k] for k in PAIRS),
                      only_input=flags['all_input'] and not flags['all_hidden'],
                      only_hidden=flags['all_hidden'] and not flags['all_input'])
    run.update({k:v for k,v in struct.items() if not k.endswith('_h3')})
    run.update(scores)
    if 'pred_train' in a:
        err = data['y']-a['pred_train']
        run['train_mse'] = float(np.square(err).mean()) if np.isfinite(err).all() else None
        if finite(run['train_mse']) and finite(run['mse_a']):
            run['gap'] = run['mse_a']-run['train_mse']
    return classify(run)


def _data(root,t,cal):
    path = data_dir(root,t)
    with np.load(path/'truth.npz',allow_pickle=False) as z:
        b = z['b'].astype(float)
    with np.load(path/'fit.npz',allow_pickle=False) as z:
        x, train = z['xb'], z['y'].astype(float)
    if (x.shape!=(1000,200) or b.shape!=(1000,) or train.shape!=(4000,)
            or cal['omega']!=1 or not math.isclose(cal['scale'], projection.SCALE, rel_tol=1.e-12)
            or not np.allclose(b,_signal(x,cal),rtol=2.e-6,atol=2.e-6)):
        raise ValueError('Expected the original Smooth p=200, w=1 data and population calibration')
    xp = replacements(t['data_seed'], len(x))
    return dict(b=b,y=train,h=tail_terms(x,cal),diff=truth_diff(x,xp,cal),
                replacement_sha=hashlib.sha256(xp.tobytes()).hexdigest(),basis=projection.matrices(x))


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


def _gate_stats(g, amp, hidden):
    blocks = np.split(g,[200,200+hidden[0]],axis=1)
    counts = np.asarray([b.sum(axis=1) for b in blocks])
    hidden_paths = float((counts[1]*counts[2]).mean())
    out = dict(path_rate=float((counts>0).all(axis=0).mean()),hidden_paths=hidden_paths,
               hidden_density=hidden_paths/math.prod(hidden))
    for label, block, n, a in zip(('x','h1','h2'),blocks,counts,
                                  np.split(amp,[200,200+hidden[0]],axis=1),strict=True):
        out[label+'_open_n'] = float(n.mean())
        out[label+'_pip_n'] = int((block.mean(axis=0)>.5).sum())
        out[label+'_amp'] = float(a.mean(dtype=float))
    return out


def _interactions(batch, pred, truth, g, rec, emit):
    if not np.allclose(batch[:,0,:],pred,rtol=2.e-5,atol=2.e-5,equal_nan=True):
        raise ValueError('First corner must reproduce the unperturbed readout')
    hits = g[:,4:10].mean(0)>.5
    scores = []
    for j,(pair,y,p) in enumerate(zip(PAIRS,truth,difference(batch),strict=True)):
        s = interaction_score(y,p)
        selected = bool(hits[2*j:2*j+2].all())
        scores.append(s['r2_int'])
        rec['r2_int_'+pair] = s['r2_int']
        emit(*(rec[k] for k in POINT),pair,s['den'],s['sse'],s['r2_int'],s['reason'],selected,
             s['r2_int']<=0 if selected and finite(s['r2_int']) else None)
    rec['r2_int'] = mean(scores) if all(map(finite,scores)) else None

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
        force_x = step<=points[0] or (step<=points[1] and t['gate']=='GH')
        force_h = step<=points[0] or (step<=points[1] and t['gate']=='GX')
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
        for layer, width in zip(('x','h1','h2'),(p,*hidden),strict=True):
            for col in range(width):
                emit['pip'](*key,step,draws,layer,col+1,float(pip[begin+col]),_compact(amplitude[begin+col]))
            begin += width
        for j,(label,prefix,g) in enumerate(zip(READOUTS,('forced_','training_',''),
                                                (np.ones_like(amp),current,amp),strict=True)):
            rec = dict(tags,step=step,draws=draws,readout=label,force_x=force_x,force_h=force_h)
            rec.update(_gate_stats(gates,g,hidden))
            rec.update(pick(cp,UPDATE))
            rec.update({k:cp.get(prefix+k) for k in ACTIVATION})
            rec.update(prediction(data['b'],bpred[j].astype(float),data['h']))
            rec['r2_int'] = None
            if step in corners and (final or step!=t['endpoint']):
                _interactions(corners[step][j],bpred[j],data['diff'],gates,rec,emit['int'])
            if final and label=='natural':
                if run['scorable'] and not np.isclose(run['r2'],rec['r2'],rtol=1.e-9,atol=1.e-12):
                    raise ValueError('Endpoint disagreement')
                if run['structure_valid'] and not np.isclose(rec['hidden_density'],run['hidden_density']):
                    raise ValueError('Inconsistent natural paths')
                if run['scorable']:
                    run.update(pick(rec, ('c_h','r2_minus_c_h','r2_int',*(f'r2_int_{k}' for k in PAIRS))))
            yield rec


def interaction_stages(run, trace, points):
    """Count pair opportunities within a run; keep selected pairs distinct from positive differences."""
    at = {(r['step'],r['readout']): r for r in trace if finite(r.get('r2_int'))}
    warm = at.get((points[0],'full'),{})
    mid = at.get((points[1],'natural'),{})
    end = at.get((points[2],'natural'),{})
    if run['structure_valid'] and end:
        run['selected_pairs'] = sum(int(run['both_'+s]) for s in PAIRS)
        run['selected_nonpositive'] = sum(int(run['both_'+s] and end['r2_int_'+s]<=0) for s in PAIRS)
        run['selected_run'] = run['selected_pairs']>0
        run['any_selected_nonpositive'] = run['selected_nonpositive']>0
    for pair in PAIRS:
        field = 'r2_int_'+pair
        run['warm_'+field] = warm.get(field)
        run['mid_'+field] = mid.get(field)
        if warm and end:
            run['stage_'+pair] = (('kept_positive' if end[field]>0 else 'lost_positive')
                                  if warm[field]>0 else
                                  ('late_positive' if end[field]>0 else 'not_positive'))
    natural = [r for r in trace if r['readout']=='natural']
    if natural:
        run['no_route_at_all_probes'] = all(r['path_rate']==0 for r in natural)


def _resource(t,f,replay):
    rec = pick(t,INDEX)
    fields = ('device','cpu_model','cpu_threads','mkl_cbwr','peak_rss_mb','host','job_id','array',
              'array_task','prior_attempts','prior_heartbeat_s','attempt_s','wall_s')
    rec.update(pick(f,(*fields,'train_s','diag_s','score_s','fit_wall_s','clip_count','steps','numeric_failure')))
    rec.update({'replay_'+k:replay.get(k) for k in fields})
    rec.update(replay_s=replay['replay_s'])
    return rec


def summarize(root,out,tasks,rows,choices,meta,pilot=False):
    """Rebuild compact outputs entirely from fit, replay and frozen choice archives."""
    frozen = read(root/'decisions/frozen.json')
    if (frozen['revision']!=meta['revision'] or frozen['decisions']!=len(choices)
            or frozen['choices_sha256']!=sha(root/'decisions/choices.json.gz')):
        raise ValueError('A decisions must be locked before scoring truth')
    cal = read((root.parent if pilot else root)/'calibration.json')['scenarios'][design.SMOOTH]
    cache, runs, trajectory, resources, degrees = {}, [], [], [], []
    points = design.PILOT_DIFF if pilot else design.DIFF
    with ExitStack() as stack:
        counts, table = _emitters(stack,out)
        emit = dict(pip=table('inclusion.csv.gz',(*INDEX,'step','draws','layer','index','pip','amplitude')),
                    int=table('interactions.csv.gz',(*POINT,'pair','den','sse','r2_int','reason',
                                                     'selected_both','selected_nonpositive')))
        for t,candidate in zip(tasks,rows,strict=True):
            seed = t['data_seed']
            if seed not in cache:
                cache[seed] = _data(root,t,cal)
            data = cache[seed]
            f, probe, arrays, replay, corners = _archive(root,t,meta['revision'],data,points)
            run = endpoint(t,candidate,f,arrays,data)
            resources.append(_resource(t,f,replay))
            run.update(replay_s=replay['replay_s'],replay_attempt_s=replay['attempt_s'])
            trace = list(_trace(t,run,f,probe,arrays,corners,data,points,emit))
            trajectory.extend(trace)
            interaction_stages(run,trace,points)
            for row in projection.estimate(data['basis'],arrays['pred_b'] if run['scorable'] else None):
                degrees.append(dict(pick(run,INDEX),**row))
                d = row['degree']
                run.update({f'g{d}':row['gain'],f'relative{d}':row['relative']})
            runs.append(run)
            if len(runs)%100==0:
                print('Verified activations',len(runs),flush=True)
    tables = {'resources.csv':resources,'degrees.csv':degrees,'trajectory.csv.gz':trajectory}
    tables.update(stats.summarize(runs,choices,rows,trajectory,TRACE,pilot))
    for filename,records in tables.items():
        cols = [*INDEX,'r2','b_sd','success','corrected'] if filename=='reclassified.csv' else None
        counts[filename] = previous._csv(out/filename,records,cols,compact=filename=='trajectory.csv.gz')
    summary = dict(runs=len(runs),groups=frozen['groups'],decisions=len(choices),
                   numeric_failures=sum(bool(r['numeric_failure']) for r in runs),
                   tables=counts,overview=tables['overview.csv'])
    from .report import render
    render(out,tables,summary,pilot)
    return summary
