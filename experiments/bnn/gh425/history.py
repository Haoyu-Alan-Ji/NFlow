"""Read GH500 and GH103 without writing to their locks, fits or checkpoints."""
import csv
import gzip
import json
from statistics import mean
import numpy as np
from ..depth_tuning.models import streams
from ..gh500 import protocol as first
from ..gh103 import history as original, protocol as previous
from ..rwf_gating.pipeline import data_ref
from . import OLD, OLD_REV, PRIOR, PRIOR_REV, PRIOR_COMMIT, RUN, design as d
from .protocol import read, sha, folder, data_dir, replay_dir, replay_valid


def resolve(root,t):
    if t['source_run']==RUN:
        return root,t,read(root/'source.json')['revision'] if t['cohort']!='pilot' else None
    run,raw=d.origin(t['name'],t['data_seed'],t['r'])
    if run!=t['source_run'] or t['physical_id']!=run+'/'+d.key(raw):
        raise ValueError('Recombination changed')
    return root.parent/run,raw,OLD_REV if run==OLD else PRIOR_REV


def validate_tables(old,prior):
    # Resolve the positive endpoints before opening any performance table.
    candidates=d.historical()
    ref=original.validate_tables(old)
    rec=read(prior/'receipt.json')
    if (not rec['recomputed'] or rec['run_id']!=PRIOR or rec['source_commit']!=PRIOR_COMMIT
            or rec['revision']!=PRIOR_REV or rec['prior_selection_sha']!=ref['selection_sha']
            or (rec['fits'],rec['groups'],rec['decisions'])!=(103,19,19)):
        raise ValueError('Expected the matched GH103 receipt')
    files=rec['published_tables_sha256']
    for name,hashed in {**files,**rec['published_figures_sha256']}.items():
        if sha(prior/name)!=hashed:
            raise ValueError('Previous publication differs '+name)

    def rows(directory,name,col,value):
        with (directory/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            data=[v for v in csv.DictReader(f) if v[col]==value]
        key='data_seed' if name=='choices' else 'run_seed'
        table={int(x[key]):x for x in data}
        if len(table)!=len(data) or len(data)!=(5 if key=='data_seed' else 25):
            raise ValueError('Historical grid changed '+name)
        return table

    raw=rows(old,'runs','name','S-L1')
    anchor=rows(prior,'reference','group','L1')
    flip=rows(prior,'runs','group','1')
    cutoff=rows(prior,'runs','group','2B')
    locks={'L1':rows(old,'choices','name','S-L1'),'C5':rows(prior,'choices','group','2B')}
    for rs,row in raw.items():
        m=d.original_m(rs)
        if (any(row[k]!=anchor[rs][k] for k in ('mse_a','steps','rank_a','r2','selected','corrected','hidden_paths'))
            or float(anchor[rs]['tau0'])!=m or float(flip[rs]['tau0'])!=-m or float(cutoff[rs]['tau0'])!=m):
            raise ValueError('Original L1 or paired threshold mismatch '+str(rs))
    observed=[]
    for name in d.HISTORY:
        pool=[]
        for t in candidates:
            if t['name']!=name:
                continue
            index=raw if t['source_run']==OLD else flip if name=='A1' else cutoff
            c=index[t['run_seed']]
            if c['numeric_failure'] or c['steps']!='2000' or c['eligible']!='True':
                raise ValueError('Unexpected ineligible historical candidate')
            pool.append(c)
        winners=[]
        for s in d.CONFIRM:
            choices=[x for x in pool if int(x['data_seed'])==s]
            w=min(choices,key=lambda x:(float(x['mse_a']),int(x['r'])))
            if len(choices)!=5 or (name in locks and any(locks[name][s][v]!=w[v] for v in ('r','run_seed','mse_a'))):
                raise ValueError('Historical A decision changed')
            winners.append(w)
        values=(sum(c['corrected']=='True' for c in pool),[int(c['run_seed']) for c in winners],
                round(mean(float(c['r2']) for c in winners),4),round(mean(float(c['hidden_paths']) for c in winners),2))
        print('Historical cross-check',name,values,flush=True)
        observed.append(values)
    if observed!=[(13,[9301,9310,9329,9332,9343],.8156,174.73),
                  (15,[9305,9318,9329,9332,9343],.8193,225.64),
                  (13,[9301,9318,9325,9332,9347],.8494,221.13)]:
        raise ValueError('Historical cross-check failed')
    latest={k:rec[k] for k in ('revision','run_id','selection_sha','frozen_sha')}
    latest['tables']={k:files[k] for k in ('choices.csv','reference.csv','runs.csv','summary.json')}
    return dict(prior=latest,old=ref,datasets=ref['datasets'],old_selection_sha=ref['selection_sha'],
                prior_selection_sha=rec['selection_sha'])


def verify_data(root,records):
    original.verify_data(root,records)
    if records!=read(root.parent/PRIOR/'datasets/confirm.json'):
        raise ValueError('GH500 and GH103 disagree on paired data')


def verify_locks(root,choices):
    info=read(root/'prior.json')
    for name,label,run,tag in [('L1','old',OLD,'S-L1'),('C5','prior',PRIOR,'2B')]:
        src=root.parent/run
        ref=info[label]
        lock=src/'decisions/choices.json.gz'
        if sha(lock)!=ref['selection_sha'] or sha(src/'decisions/frozen.json')!=ref['frozen_sha']:
            raise ValueError('Historical lock changed')
        locked={c['data_seed']:c for c in json.loads(gzip.decompress(lock.read_bytes())) if c['name']==tag}
        actual={c['data_seed']:c for c in choices if c['name']==name}
        if set(locked)!=set(d.CONFIRM) or set(actual)!=set(d.CONFIRM) or any(
                locked[s][k]!=actual[s][k] for s in d.CONFIRM for k in
                ('r','run_seed','mse_a','n_valid','missing','pool_size')):
            raise ValueError('A-only reconstruction disagrees with old lock '+name)


def preflight(root):
    from . import engine,selection
    from ..gh103.templates import reconstruct
    info=read(root/'prior.json')
    old,prior=root.parent/OLD,root.parent/PRIOR
    verify_data(root,read(old/'datasets/confirm.json'))
    for src,ref in [(old,info['old']),(prior,info['prior'])]:
        receipt=read(src/'complete.json')
        if (not receipt['recomputed'] or read(src/'source.json')['revision']!=ref['revision']
                or any(receipt[k]!=ref[k] for k in ('run_id','revision','selection_sha','frozen_sha'))
                or sha(src/'calibration.json')!=sha(root/'calibration.json')
                or any(sha(src/'compact'/name)!=v for name,v in ref['tables'].items())):
            raise ValueError('Changed source, calibration or results '+src.name)
        for seed in d.CONFIRM:
            data_ref(src,dict(scenario=d.SMOOTH,data_seed=seed,cohort='confirm'),deep=True)
    templates,seen={},set()
    pools={}
    for t in d.historical():
        src,raw,rev=resolve(root,t)
        rs=t['run_seed']
        p=first if src==old else previous
        if t['physical_id'] not in seen:
            f=read(folder(src,raw)/'done.json')
            corner=read(replay_dir(src,raw)/'done.json')
            if (not p.valid(src,raw,rev) or not replay_valid(src,raw,rev)
                    or f['streams']!=streams(rs,200) or not f.get('paired',True)
                    or corner['replacement_sha']!=info['datasets'][str(t['data_seed'])]['replacement_sha']):
                raise ValueError('Historical fit, replay or streams changed '+t['physical_id'])
            seen.add(t['physical_id'])
        if t['name']=='L1':
            template=templates[str(rs)]=reconstruct(old,raw)
            pref=d.prefix_for(t)
            path=folder(prior,pref)
            rec=read(path/'done.json')
            if (not previous.valid(prior,pref,PRIOR_REV) or not rec['paired'] or rec['numeric_failure']
                    or template['tau0_original']!=d.original_m(rs) or rec['tau0']!=d.original_m(rs)
                    or rec['data_hash']!=f['data_hash'] or rec['split_hash']!=f['split_hash']):
                raise ValueError('Original prefix mismatch '+str(rs))
            with np.load(data_dir(old,raw)/'fit.npz',allow_pickle=False) as z:
                state=engine.verify_prefix(path/'prefix.pt',pref,z)
            if (state['step']!=375 or state['streams']!=f['streams'] or state['prefix_hashes']!=rec['prefix_hashes']
                    or any(state['prefix_hashes'][k]!=f['prefix_hashes'][k] for k in ('225','300','375'))):
                raise ValueError('Original prefix fingerprint changed '+str(rs))
        c=selection.validation(root,t)
        if c['tau0']!=(abs(d.original_m(rs)) if t['name']=='A1' else d.original_m(rs)):
            raise ValueError('Unexpected archived initialization')
        c.update(source='recombined' if t['name']=='A1' else 'history',source_revision=rev)
        pools.setdefault(t['pool_id'],[]).append(c)
    if len(templates)!=25 or len(seen)!=64 or len(pools)!=15:
        raise ValueError('Incomplete historical coverage')
    locked=[selection.decide(pool) for pool in pools.values()]
    verify_locks(root,locked)
    _check_references(root,pools,locked)
    print('Verified 64 historical trajectories, 10 old locks, 25 exact prefixes and 5 recombined pools',flush=True)
    return templates


def _check_references(root,pools,locked):
    """After the historical A decisions, independently score the old raw readouts only."""
    from . import analysis, stats
    from ..gh500 import analysis as gh
    from ..gh103 import analysis as prior
    from ..activation600.analysis import _data
    calibration=read(root/'calibration.json')['scenarios'][d.SMOOTH]
    index={(c['pool_id'],c['r']):c for block in pools.values() for c in block}
    runs,cache=[],{}
    for t in d.historical():
        src,raw,rev=resolve(root,t)
        seed=t['data_seed']
        if seed not in cache:
            cache[seed]=_data(src,raw,calibration)
        data=cache[seed]
        if t['source_run']==OLD:
            archive=gh._archive(src,raw,rev,data,d.diff(raw['config']))
        else:
            archive=prior._archive(src,raw,rev,False,data)
        f,probes,arrays,_,corners=archive
        run=gh.endpoint(t,index[t['pool_id'],t['r']],f,arrays,data)
        high,before=analysis._prefix(root,t,data) if t['source_run']==OLD or t['name']=='C5' else ({},None)
        for _ in analysis._trace(t,run,f,probes,arrays,corners,data,False,lambda *args:None,high):
            pass
        gh.recovery(run)
        if t['name']=='C5':
            analysis.immediate(run,probes,arrays,375,before)
        runs.append(run)
    analysis.verify_history(stats.tabulate(runs,locked))
