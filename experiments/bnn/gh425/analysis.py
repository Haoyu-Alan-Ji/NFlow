"""Post-lock analysis using the original GH500 estimands and GH103 posterior probes."""
from contextlib import ExitStack
import gzip
import json

import numpy as np

from ..activation600 import analysis as old
from ..depth_tuning.analysis import _csv
from ..depth_tuning.stats import finite, pick
from ..gh103 import analysis as prev
from ..gh500 import analysis as gh
from ..rwf_gating.analysis import _emitters
from ..u_init.stats import PAIRS
from . import OLD, PRIOR, PRIOR_REV, design as d, stats


def _archive(root,t,rev,pilot,data):
    from . import protocol
    path = protocol.folder(root,t)
    f = protocol.read(path/'done.json')
    probe = json.loads(gzip.decompress((path/'probes.json.gz').read_bytes()))
    with np.load(path/'arrays.npz',allow_pickle=False) as z:
        a = {k:z[k] for k in z.files if not k.startswith('xi_')}
    start = d.boundaries(t['config'],pilot)[1] if t['group']=='C' else 0
    expected = [s for s in d.checkpoints(t['config'],pilot) if start<=s<=f['steps']]
    actual = [cp['step'] for cp in probe]
    if (actual!=expected and not (f['numeric_failure'] and actual==expected[:-1])
            or any(len(v)!=len(probe) for k,v in a.items() if k.startswith('probe_'))
            or len(a['grad_norm'])!=max(0,f['steps']-start) or bool(a['shifted'])
            or float(a['cutoff'])!=t['config']['cutoff'] or np.any(a['shift_vector'])):
        raise ValueError(f"Invalid GH425 trajectory {t['physical_id']}")
    if not protocol.replay_valid(root,t,rev):
        raise ValueError('Invalid GH425 replay')
    dest = protocol.replay_dir(root,t)
    replay = protocol.read(dest/'done.json')
    with np.load(dest/'corners.npz',allow_pickle=False) as z:
        corners = {int(k):z[k] for k in z.files}
    needed = set(d.diff(t['config'],pilot)) & set(actual)
    if f['numeric_failure']:
        needed.discard(t['endpoint'])
    if (set(corners)!=needed or any(v.shape!=(3,3,4,1000) for v in corners.values())
            or any(f[k]!=replay[k] for k in ('device','cpu_threads','mkl_cbwr'))
            or f['device']!='cpu' or replay['replacement_sha']!=data['replacement_sha']):
        raise ValueError('Wrong target, replay environment or coverage')
    return f,probe,a,replay,corners


def immediate(run,probe,a,anchor,prefix=None):
    """Re-evaluate signed release on exactly the same draws, before any continuation."""
    after = prev._snapshot(probe,a,anchor)
    if prefix is not None:
        before = prefix
    elif after is not None:
        pred = after['b'].copy()
        pred[2] = a['original_b']
        before = dict(gates=a['original_gates'],amplitudes=a['original_amplitudes'],
                      raw_margin=after['raw_margin'],b=pred)
    else:
        before = None
    if before and after:
        g0,g1 = before['gates'],after['gates']
        a0,a1 = before['amplitudes'],after['amplitudes']
        if run['cutoff']<0:
            g0,g1,a0,a1=g1,g0,a1,a0
        if (not np.array_equal(before['raw_margin'],after['raw_margin'])
                or not np.array_equal(before['raw_margin']>0,before['gates'])
                or (g1 & ~g0).any() or (a1>a0+1e-6).any()):
            raise ValueError('Release changed raw draws or violated signed monotonicity')
    result = prev.immediate(dict(run,paired=bool(before and after)),{},before,after)
    result.update(pick(run,stats.ID),step=anchor,cutoff=run['cutoff'],source=run['source'])
    return result


def _record_latent(out,cp,source):
    for name,tag in (('latent',''),('high','high_')):
        z=cp.get(name)
        if not z:
            continue
        x=z['x']
        if (tag and z['draws']<4096 or not tag and
                (z['draws']!=out['draws'] or x['selected']!=out['x_pip_n'])):
            raise ValueError('Posterior diagnostic count mismatch')
        out[tag+'source']=source
        out[tag+'draws']=z['draws']
        out[tag+'seed']=z['seed']
        out.update({tag+'x_'+k:x[k] for k in
                    ('base_c','flow_c','flow_drift','c','c_se','effective_c','pip_mean','amp_mean','selected')})


def _trace(t,run,f,probe,a,corners,data,pilot,emit,prefix):
    cfg=t['config']
    points=d.boundaries(cfg,pilot)
    trace=list(gh._trace(t,run,f,probe,a,corners,data,points,dict(pip=lambda *args:None,int=emit)))
    checks=probe+([f['final_check']] if 'final_b' in a else [])
    for i,cp in enumerate(checks):
        final=i==len(probe)
        forced,current,natural=trace[3*i:3*i+3]
        row=dict(pick(run,stats.ID),**pick(natural,('step','draws','force_x','force_h',*gh.UPDATE,
                 'x_pip_n','x_amp','h1_pip_n','h2_pip_n','path_rate','hidden_paths','train_mse','a_mse',
                 'r2','r2_int',*gh.INTERACTIONS,'K')))
        row.update(pick(cp,('base_grad_rms','made_grad_rms','base_update_rms','made_update_rms',
                            'pre_elbo_per_n','interval_steps')))
        for label,rec in (('forced_',forced),('training_',current)):
            row.update({label+k:rec.get(k) for k in ('a_mse','train_mse','r2','x_amp','readout_elbo_per_n')})
        gates=a['gates'] if final else a['probe_gates'][i]
        amp=a['amplitudes'] if final else a['probe_amplitudes'][i]
        row['x_pip_mean']=float(gates[:,:200].mean())
        for label,sl in (('signal',slice(0,10)),('noise',slice(10,200))):
            row[label+'_pip']=float(gates[:,sl].mean())
            row[label+'_amp']=float(amp[:,sl].mean(dtype=float))
            row[label+'_selected']=int((gates[:,sl].mean(0)>.5).sum())
        if t['source_run']!=OLD:
            raw,margin=((a['raw_margin'],a['gate_margin']) if final else
                        (a['probe_raw_margin'][i],a['probe_effective_margin'][i]))
            effective=raw.copy()
            effective[:,:200]-=cfg['cutoff']
            if (not np.array_equal(effective,margin) or not np.array_equal(margin>0,gates)
                    or 'latent' not in cp):
                raise ValueError('Per-draw gate disagreement or missing diagnostic')
            _record_latent(row,cp,t['source_run'])
        elif not final and cp['step'] in prefix:
            # GH500 did not record these values. Attach only matching GH103 prefix probes.
            archived,original_gates=prefix[cp['step']]
            if not np.array_equal(gates,original_gates):
                raise ValueError('Original and prefix gates disagree')
            _record_latent(row,archived,PRIOR+'/prefix')
        if t['name'] in d.NEW and not final:
            if tuple(cp[k] for k in ('lr_base','lr_made','lr_w1_scale','lr_w1_shift'))!=(
                    cfg['base_lr'],cfg['made_lr'],cfg['made_lr'],cfg['made_lr']/2):
                raise ValueError('Recorded rates disagree with actual plan')
            if i>0 and not all(finite(row[k]) for k in ('base_grad_rms','made_grad_rms',
                                                       'base_update_rms','made_update_rms')):
                raise ValueError('Missing update or gradient RMS')
        yield row


def _prefix(root,t,data):
    prefix=d.prefix_for(t)
    f,p,a,_,_=prev._archive(root.parent/PRIOR,prefix,PRIOR_REV,False,data)
    if not f['paired']:
        raise ValueError('Unverified original GH103 prefix')
    high={cp['step']:(cp,a['probe_gates'][i].copy()) for i,cp in enumerate(p) if 'high' in cp}
    return high,prev._snapshot(p,a,prefix['endpoint'])


def verify_history(tables):
    """Task-sheet regression checks only. Never used to create a pool or determine a winner."""
    references={'L1':(13,(9301,9310,9329,9332,9343),.8156,174.73),
                'A1':(15,(9305,9318,9329,9332,9343),.8193,225.64),
                'C5':(13,(9301,9318,9325,9332,9347),.8494,221.13)}
    overview={r['name']:r for r in tables['overview.csv']}
    for n,(success,seeds,r2,paths) in references.items():
        rec=overview[n]
        winners={r['data_seed']:r['run_seed'] for r in tables['choices.csv'] if r['name']==n}
        if (len(winners)!=len(d.CONFIRM) or tuple(winners.get(s) for s in d.CONFIRM)!=seeds
                or rec['corrected']!=success or round(rec['chosen_r2_mean'],4)!=r2
                or round(rec['chosen_hidden_paths_mean'],2)!=paths):
            raise ValueError('Post-lock historical regression failed for '+n)


def summarize(root,out,tasks,rows,choices,meta,pilot=False):
    from . import protocol
    from .report import render
    lock=protocol.read(root/'decisions/frozen.json')
    if (lock['revision']!=meta['revision'] or lock['decisions']!=len(choices)
            or lock['choices_sha256']!=protocol.sha(root/'decisions/choices.json.gz')):
        raise ValueError('A must be locked before scoring')
    cal=protocol.read((root.parent if pilot else root)/'calibration.json')['scenarios'][d.SMOOTH]
    runs,costs,dynamics,release=[],[],[],[]
    cache,prefixes={},{}
    out.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        counts,table=_emitters(stack,out)
        emit=table('interactions.csv.gz',(*gh.POINT,'pair','den','sse','r2_int','reason',
                                           'selected_both','selected_nonpositive'))
        for t,candidate in zip(tasks,rows,strict=True):
            seed=t['data_seed']
            if seed not in cache:
                cache[seed]=old._data(root,t,cal)
            data=cache[seed]
            past=t['name'] in d.HISTORY
            high,before={},None
            if past:
                from . import history
                src,original,rev=history.resolve(root,t)
                if t['source_run']==OLD:
                    archive=gh._archive(src,original,rev,data,d.diff(original['config']))
                else:
                    archive=prev._archive(src,original,rev,False,data)
                if t['source_run']==OLD or t['name']=='C5':
                    if t['run_seed'] not in prefixes:
                        prefixes[t['run_seed']]=_prefix(root,t,data)
                    high,before=prefixes[t['run_seed']]
            else:
                archive=_archive(root,t,meta['revision'],pilot,data)
            f,probe,a,replay,corners=archive
            run=gh.endpoint(t,candidate,f,a,data)
            n=len(a['grad_norm'])
            run.update(updates=0 if past else n,planned_updates=t['updates'],source_updates=n,
                       clip_rate=f['clip_count']/n if n else None,replacement_sha=data['replacement_sha'],
                       negative=run['r2']<0 if run['scorable'] else None)
            dynamics.extend(_trace(t,run,f,probe,a,corners,data,pilot,emit,high))
            gh.recovery(run)
            for p,k in zip(PAIRS,gh.INTERACTIONS,strict=True):
                run['recovered_'+p]=run[k]>.5 if finite(run.get(k)) else None
            if t['group']=='C':
                release.append(immediate(run,probe,a,d.boundaries(t['config'],pilot)[1],before))
            if not past:
                cost=old._resource(t,f,replay)
                cost.update(pick(run,stats.ID),planned_updates=t['updates'],updates=n,
                            snapshot_s=f.get('snapshot_s'),intervention_s=f.get('intervention_s'))
                costs.append(cost)
            runs.append(run)
    tables=stats.tabulate(runs,choices)
    if not pilot:
        verify_history(tables)
    tables.update({'runs.csv':runs,'candidates.csv':rows,'resources.csv':costs,
                   'immediate.csv':release,'dynamics.csv.gz':dynamics})
    for filename,records in tables.items():
        counts[filename]=_csv(out/filename,records,None if records else stats.ID,compact=filename=='dynamics.csv.gz')
    summary=dict(runs=len(runs),new_runs=len(costs),history_runs=len({r['physical_id'] for r in runs
                 if r['name'] in d.HISTORY}),physical_runs=len({r['physical_id'] for r in runs}),
                 groups=len(choices),decisions=len(choices),candidates=len(rows),
                 new_decisions=sum(x['name'] in d.NEW for x in choices),
                 history_decisions=sum(x['name'] in ('L1','C5') for x in choices),
                 recombined_decisions=sum(x['name']=='A1' for x in choices),
                 planned_updates=sum(c['planned_updates'] for c in costs),updates=sum(c['updates'] for c in costs),
                 numeric_failures=stats.count(costs,'numeric_failure'),missing_pools=stats.count(choices,'missing'),
                 tables=counts,overview=tables['overview.csv'])
    render(out,tables,summary,pilot)
    return summary
