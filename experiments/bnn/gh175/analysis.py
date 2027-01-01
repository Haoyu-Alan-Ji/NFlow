"""Post-lock analysis using the original GH500 estimands and GH425 probe checks."""
from contextlib import ExitStack
import gzip
import json

import numpy as np

from ..activation600 import analysis as old
from ..depth_tuning.analysis import _csv
from ..depth_tuning.stats import finite, pick
from ..gh103 import analysis as prev
from ..gh425 import analysis as single
from ..gh500 import analysis as gh
from ..rwf_gating.analysis import _emitters
from ..u_init.stats import PAIRS
from . import OLD, PRIOR, design as d, stats


def _archive(root,t,rev,pilot,data):
    from . import protocol
    path = protocol.folder(root,t)
    f = protocol.read(path/'done.json')
    probe = json.loads(gzip.decompress((path/'probes.json.gz').read_bytes()))
    with np.load(path/'arrays.npz',allow_pickle=False) as z:
        a = {k:z[k] for k in z.files if not k.startswith('xi_')}
    start = d.boundaries(t['config'],pilot)[1]
    expected = [s for s in d.checkpoints(t['config'],pilot) if start<=s<=f['steps']]
    actual = [cp['step'] for cp in probe]
    if (actual!=expected and not (f['numeric_failure'] and actual==expected[:-1])
            or any(len(v)!=len(probe) for k,v in a.items() if k.startswith('probe_'))
            or len(a.get('grad_norm',()))!=max(0,f['steps']-start) or bool(a['shifted'])
            or float(a['cutoff'])!=t['config']['cutoff'] or np.any(a['shift_vector'])):
        raise ValueError(f"Invalid GH175 trajectory {t['physical_id']}")
    if not protocol.replay_valid(root,t,rev):
        raise ValueError('Invalid GH175 replay')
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


def verify_history(tables):
    """Regress against published checks after independent A locking and B scoring."""
    references={
        'L1':(13,(9301,9310,9329,9332,9343),1.4383,.8156,174.73),
        'A5':(23,(9301,9318,9323,9332,9341),1.3974,.8407,222.04),
        'B2':(13,(9305,9310,9329,9332,9343),1.3678,.8472,223.11),
        'B3':(13,(9305,9310,9329,9332,9343),1.3773,.8469,226.43),
        'C5':(13,(9301,9318,9325,9332,9347),1.3858,.8494,221.13)}
    overview={r['name']:r for r in tables['overview.csv']}
    for n,(success,seeds,mse,r2,paths) in references.items():
        rec=overview[n]
        winners={r['data_seed']:r['run_seed'] for r in tables['choices.csv'] if r['name']==n}
        if (len(winners)!=len(d.CONFIRM) or tuple(winners.get(s) for s in d.CONFIRM)!=seeds
                or rec['corrected']!=success or round(rec['chosen_r2_mean'],4)!=r2
                or round(rec['chosen_mse_a_mean'],4)!=mse
                or round(rec['chosen_hidden_paths_mean'],2)!=paths):
            raise ValueError('Post-lock historical regression failed for '+n)
    matched=[r for r in tables['paired.csv'] if (r['baseline'],r['name'])==('L1','A5')]
    if len(matched)!=25 or stats.count(matched,'gained')!=10 or stats.count(matched,'both')!=13:
        raise ValueError('Historical L1/A5 identities do not reproduce')


def _cost(t,f,replay):
    cost=old._resource(t,f,replay)
    cost.update(pick(t,stats.ID),planned_updates=t['updates'],updates=f['updates'],
                snapshot_s=f.get('snapshot_s'),intervention_s=f.get('intervention_s'),
                continuity_updates=f.get('continuity_updates'),pilot_check_s=f.get('pilot_check_s'))
    return cost


def _prefixes(root,revision,pilot):
    from . import protocol
    records=[]
    for t in d.prefixes(pilot):
        if not protocol.valid(root,t,revision):
            raise ValueError('Invalid prefix archive')
        f=protocol.read(protocol.folder(root,t)/'done.json')
        if f['steps']!=f['updates'] or f['start_step']!=0:
            raise ValueError('Incorrect prefix cost')
        cost=_cost(t,f,{'replay_s':0.})
        cost.update(reconstructed=d.MATCH.get(t['name']) if not pilot else None,
                    branches=','.join(n for n in d.NEW if d.PARENT[n]==t['name']))
        records.append(cost)
    return records


def _rates(t,probe):
    cfg=t['config']
    for i,cp in enumerate(probe):
        if tuple(cp[k] for k in ('lr_base','lr_made','lr_w1_scale','lr_w1_shift'))!=(
                cfg['base_lr'],cfg['made_lr'],cfg['made_lr'],cfg['made_lr']/2):
            raise ValueError('Incorrect learning rates')
        if i and not all(finite(cp.get(k)) for k in ('base_grad_rms','made_grad_rms',
                                                      'base_update_rms','made_update_rms')):
            raise ValueError('Missing update or gradient RMS')


def summarize(root,out,tasks,rows,choices,meta,pilot=False):
    from . import protocol
    from .report import render
    lock=protocol.read(root/'decisions/frozen.json')
    if (lock['revision']!=meta['revision'] or lock['a_sha256']!=protocol.ident(rows)
            or json.loads(gzip.decompress((root/'decisions/choices.json.gz').read_bytes()))!=choices
            or lock['decisions']!=len(choices)
            or lock['choices_sha256']!=protocol.sha(root/'decisions/choices.json.gz')):
        raise ValueError('A must be locked before scoring')
    cal=protocol.read((root.parent if pilot else root)/'calibration.json')['scenarios'][d.SMOOTH]
    runs,costs,dynamics=[],[],[]
    cache={}
    prefixes=_prefixes(root,meta['revision'],pilot)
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
            if past:
                from . import history
                src,original,rev=history.resolve(root,t)
                if t['source_run']==OLD:
                    archive=gh._archive(src,original,rev,data,d.diff(original['config']))
                elif t['source_run']==PRIOR:
                    archive=prev._archive(src,original,rev,False,data)
                else:
                    archive=single._archive(src,original,rev,False,data)
            else:
                archive=_archive(root,t,meta['revision'],pilot,data)
            f,probe,a,replay,corners=archive
            run=gh.endpoint(t,candidate,f,a,data)
            n=len(a.get('grad_norm',()))
            run.update(updates=0 if past else n,planned_updates=t['updates'],source_updates=n,
                       clip_rate=f['clip_count']/n if n else None,replacement_sha=data['replacement_sha'],
                       incomplete=run['steps']!=t['endpoint'],
                       nonpositive=run['r2']<=0 if run['scorable'] else None,
                       negative=run['r2']<0 if run['scorable'] else None)
            dynamics.extend(single._trace(t,run,f,probe,a,corners,data,pilot,emit,{}))
            gh.recovery(run)
            for p,k in zip(PAIRS,gh.INTERACTIONS,strict=True):
                run['recovered_'+p]=run[k]>.5 if finite(run.get(k)) else None
            if not past:
                _rates(t,probe)
                if n!=f['updates']:
                    raise ValueError('Continuation cost mismatch')
                single.immediate(run,probe,a,d.boundaries(t['config'],pilot)[1])
                cost=_cost(t,f,replay)
                cost['prefix_id']=run['prefix_id']=d.prefix_for(t)['physical_id']
                costs.append(cost)
            runs.append(run)
    tables=stats.tabulate(runs,choices,pilot)
    if not pilot:
        verify_history(tables)
    tables.update({'runs.csv':runs,'candidates.csv':rows,'resources.csv':costs,
                   'prefixes.csv':prefixes,'dynamics.csv.gz':dynamics})
    for filename,records in tables.items():
        counts[filename]=_csv(out/filename,records,None if records else stats.ID,compact=filename=='dynamics.csv.gz')
    summary=dict(runs=len(runs),new_runs=len(costs),history_runs=len(runs)-len(costs),
                 physical_runs=len({r['physical_id'] for r in runs}),prefixes=len(prefixes),
                 groups=len(choices),decisions=len(choices),candidates=len(rows),
                 new_decisions=sum(x['name'] in d.NEW for x in choices),
                 history_decisions=sum(x['name'] in d.HISTORY for x in choices),
                 planned_updates=sum(c['planned_updates'] for c in prefixes+costs),
                 prefix_updates=sum(c['updates'] for c in prefixes),
                 endpoint_updates=sum(c['updates'] for c in costs),
                 updates=sum(c['updates'] for c in prefixes+costs),
                 prefix_failures=stats.count(prefixes,'numeric_failure'),
                 numeric_failures=stats.count(costs,'numeric_failure'),missing_pools=stats.count(choices,'missing'),
                 tables=counts,overview=tables['overview.csv'])
    render(out,tables,summary,pilot)
    return summary
