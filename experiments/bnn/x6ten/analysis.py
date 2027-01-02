"""Score all trajectories only after verifying both A selection archives."""
from contextlib import ExitStack
import math
import numpy as np
from ..activation600.analysis import classify, _resource
from ..depth_tuning.analysis import structure, signal, _csv
from ..depth_tuning.stats import finite,pick
from ..gh500.analysis import recovery
from ..rwf_gating.analysis import _emitters, difference, interaction_score
from ..u_init.stats import PAIRS
from . import PRIOR,design as d,history,stats
from .datasets import scoring_data
from .protocol import folder, replay_dir, replay_valid, read, sha, ident


def endpoint(t,c,f,arrays,data):
    p=t['p']
    rec=dict(c,**pick(f,('failure_step','clip_count','data_hash','split_hash','train_s','diag_s','score_s',
                    'fit_wall_s','wall_s','attempt_s','prior_attempts','peak_rss_mb')))
    rec.update(signal(dict(rec,b=data['b'],pred_b=arrays.get('pred_b'))))
    rec.update(structure(arrays.get('gates'),p,[20,20]))
    rec.pop('pip',None)
    if rec['structure_valid']:
        h=rec['path_mean']
        full=rec['n_h1']==rec['n_h2']==20
        if full!=c['all_hidden'] or rec['full_open']!=(full and rec['n_x']==p):
            raise ValueError('Hidden PIP mismatch with A-only selection')
        rec.update(all_input=rec['n_x']==p,all_hidden=full,nonfull=not full,hidden_paths=h,
                   hidden_sparsity=1-h/400,hidden_density=h/400)
    elif c['eligible']:
        raise ValueError('Missing structure on an eligible fit')
    classify(rec)
    rec['updates']=0 if t['source_run']==PRIOR else f['updates']
    if t['source_run']==PRIOR:
        # X6 in GH175 continued from a read-only P1 at step 375. Include the prefix
        # in its equivalent from-scratch cost, but do not charge it to this batch.
        if f['updates']!=1625:
            raise ValueError('Invalid historical continuation')
    return rec


def summarize(root,out,tasks,rows,choices,meta,pilot=False):
    lock=read(root/'decisions/frozen.json')
    if lock['a_sha256']!=ident(rows) or lock['revision']!=meta['revision']:
        raise ValueError('Expected immutable choices')
    cal=read((root.parent if pilot else root)/'calibration.json')
    cache,runs,costs={},[],[]
    with ExitStack() as stack:
        counts,table=_emitters(stack,out)
        emit=table('interactions.csv.gz',('name','scenario','data_seed','r','run_seed','physical_id',
                    'step','draws','readout','pair','den','sse','r2_int','reason','selected_both','recovered'))
        for t,c in zip(tasks,rows,strict=True):
            if c['physical_id']!=t['physical_id']:
                raise ValueError('Unpaired candidate')
            src,raw,rev=history.resolve(root,t)
            past=t['source_run']==PRIOR
            if not (history.previous.replay_valid if past else replay_valid)(src,raw,rev):
                raise ValueError('Invalid four-corner archive '+t['physical_id'])
            if t['pool_id'] not in cache:
                cache[t['pool_id']]=scoring_data(root,t,cal)
            data=cache[t['pool_id']]
            dest,post=folder(src,raw),replay_dir(src,raw)
            f,rep=read(dest/'done.json'),read(post/'done.json')
            if rep['replacement_sha']!=data['replacement_sha'] or f['data_hash']!=rep['data_hash']:
                raise ValueError('Replacement or dataset mismatch')
            with np.load(dest/'arrays.npz',allow_pickle=False) as z:
                rec=endpoint(t,c,f,z,data)
                rec['replacement_sha']=rep['replacement_sha']
                if past:
                    pref=folder(src,d.old.prefix_for(raw))
                    if sha(pref/'done.json')!=f['prefix_receipt']:
                        raise ValueError('Missing historical cost')
                    prev=read(pref/'done.json')
                    for k in ('train_s','diag_s','wall_s','fit_wall_s','attempt_s','clip_count'):
                        rec[k]+=prev[k]
                else:
                    cost=_resource(t,f,rep)
                    cost.update(pick(t,('name','scenario','data_seed','r','run_seed','physical_id','p','omega',
                                       'fixed5','pool_id')),planned_updates=t['updates'],updates=f['updates'])
                    costs.append(cost)
                rec['equivalent_steps']=f['steps']
                for pair in PAIRS:
                    rec['r2_int_'+pair]=None
                with np.load(post/'corners.npz',allow_pickle=False) as archive:
                    if sorted(map(int,archive.files))!=f['replay_steps'] or (
                            not f['numeric_failure'] and str(t['endpoint']) not in archive.files):
                        raise ValueError('Missing interaction data')
                    for key in archive.files:
                        step=int(key)
                        final=step==t['endpoint']
                        if archive[key].shape!=(3,3,4,1000):
                            raise ValueError('Wrong corner dimensions')
                        corners=archive[key][2]
                        if final:
                            np.testing.assert_allclose(corners[0,0],z['pred_b'],atol=2e-5,rtol=2e-5)
                        for pair,truth,pred in zip(PAIRS,data['diff'],difference(corners),strict=True):
                            score=interaction_score(truth,pred)
                            val=score['r2_int']
                            if final:
                                rec['r2_int_'+pair]=val
                            emit(t['name'],t['scenario'],t['data_seed'],t['r'],t['run_seed'],t['physical_id'],
                                 step,500 if final else 64,'natural',pair,score['den'],score['sse'],val,
                                 score['reason'],rec.get('both_'+pair) if final else None,
                                 val>.5 if finite(val) else None)
            recovery(rec)
            for pair in PAIRS:
                val=rec['r2_int_'+pair]
                rec['recovered_'+pair]=val>.5 if finite(val) else None
            runs.append(rec)
    if not pilot:
        history.compare_runs(root,runs)
    summary=stats.summarize(out,runs,choices,dict(meta,root=root),pilot)
    for name,items in [('runs.csv',runs),('candidates.csv',rows),('resources.csv',costs)]:
        counts[name]=_csv(out/name,items)
    summary['tables'].update(counts)
    summary.update(planned_updates=sum(t['updates'] for t in tasks),updates=sum(c['updates'] for c in costs),
                   physical_runs=len({t['physical_id'] for t in tasks}),prior_run=PRIOR)
    return summary
