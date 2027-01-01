"""Read-only GH500, GH103 and GH425 provenance and ordinary A decisions."""
from collections import defaultdict
import csv
import gzip
import json
from statistics import mean
import numpy as np

from ..depth_tuning.models import streams
from ..gh500 import protocol as gh500
from ..gh103 import protocol as gh103
from ..gh425 import protocol as gh425, history as baseline
from ..rwf_gating.pipeline import data_ref
from . import RUN, OLD, OLD_REV, PRIOR, PRIOR_REV, SINGLE, SINGLE_COMMIT, SINGLE_REV, design as d
from .protocol import folder, read, sha, replay_dir, replay_valid

ARCHIVES={OLD:(gh500,OLD_REV,'old'),PRIOR:(gh103,PRIOR_REV,'prior'),SINGLE:(gh425,SINGLE_REV,'single')}


def resolve(root,t):
    if t['source_run']==RUN:
        return root,t,read(folder(root,t)/'done.json')['revision']
    run,raw=d.origin(t['name'],t['data_seed'],t['r'])
    if run!=t['source_run'] or run+'/'+d.key(raw)!=t['physical_id']:
        raise ValueError('Changed historical identity')
    return root.parent/run,raw,ARCHIVES[run][1]


def references(groups):
    # Regression comparisons only. No reference outcome enters the training or selection plan.
    expected={'L1':(13,[9301,9310,9329,9332,9343],1.4383,.8156,174.73),
              'A5':(23,[9301,9318,9323,9332,9341],1.3974,.8407,222.04),
              'B2':(13,[9305,9310,9329,9332,9343],1.3678,.8472,223.11),
              'B3':(13,[9305,9310,9329,9332,9343],1.3773,.8469,226.43),
              'C5':(13,[9301,9318,9325,9332,9347],1.3858,.8494,221.13)}
    for name in d.HISTORY:
        block=groups[name]
        winners=[min([v for v in block if int(v['data_seed'])==s],
                     key=lambda v:(float(v['mse_a']),int(v['r']))) for s in d.CONFIRM]
        actual=(sum(str(v['corrected'])=='True' for v in block),[int(v['run_seed']) for v in winners],
                *(round(mean(float(v[k]) for v in winners),n) for k,n in
                  [('mse_a',4),('r2',4),('hidden_paths',2)]))
        if len(block)!=25 or actual!=expected[name]:
            raise ValueError('Reference disagreement '+str((name,actual)))
        print('Verified reference',name,actual,flush=True)


def validate_tables(old,prior,single):
    result=baseline.validate_tables(old,prior)
    receipt=read(single/'receipt.json')
    if (receipt['run_id']!=SINGLE or receipt['revision']!=SINGLE_REV or not receipt['recomputed']
            or receipt['source_commit']!=SINGLE_COMMIT or receipt['fits']!=425 or receipt['decisions']!=100
            or any(receipt[k]!=result[k] for k in ('prior_selection_sha','old_selection_sha'))):
        raise ValueError('Wrong GH425 snapshot')
    files=receipt['published_tables_sha256']
    if any(sha(single/k)!=v for k,v in files.items()):
        raise ValueError('Published GH425 data changed')
    def rows(name,id_key):
        with (single/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            b=[r for r in csv.DictReader(f) if r['name'] in d.HISTORY]
        out={(v['name'],int(v[id_key])):v for v in b}
        if len(out)!=len(b) or len(out)!=(25 if name=='choices' else 125):
            raise ValueError('Duplicate or missing historical rows')
        return out
    archived=rows('runs','run_seed')
    chosen=rows('choices','data_seed')
    candidates=rows('candidates','run_seed')
    groups=defaultdict(list)
    for t in d.historical():
        name,rs,s=t['name'],t['run_seed'],t['data_seed']
        row=archived[name,rs]
        if (row['source_revision']!=ARCHIVES[t['source_run']][1] or row['steps']!='2000'
                or row['eligible']!='True' or row['numeric_failure'] or
                any(str(t[k])!=row[k] for k in ('physical_id','source_run','r','run_seed','data_seed'))
                or any(candidates[name,rs][k]!=row[k] for k in ('mse_a','rank_a','eligible','physical_id'))
                or any(row[k]!=result['datasets'][str(s)][k] for k in ('data_hash','split_hash','replacement_sha'))):
            raise ValueError('Wrong candidate or split '+t['physical_id'])
        pool=sorted([archived[name,s+j] for j in d.starts(s)],key=lambda v:(float(v['mse_a']),int(v['r'])))
        if (pool.index(row)+1!=int(row['rank_a']) or (row['selected']=='True')!=(row is pool[0])
                or any(pool[0][k]!=chosen[name,s][k] for k in ('mse_a','r','run_seed','physical_id'))):
            raise ValueError('Historical ordering or decision changed')
        groups[name].append(row)
    references(groups)
    metadata={k:receipt[k] for k in ('run_id','revision','selection_sha','frozen_sha')}
    metadata['tables']={k:files[k] for k in ('choices.csv','runs.csv','summary.json','candidates.csv')}
    return dict(result,single=metadata,single_selection_sha=receipt['selection_sha'])


def verify_data(root,records):
    baseline.verify_data(root,records)
    if records!=read(root.parent/SINGLE/'datasets/confirm.json'):
        raise ValueError('Unpaired GH425 data')


def verify_locks(root,choices):
    info=read(root/'prior.json')
    measured={(c['name'],c['data_seed']):c for c in choices if c['name'] in d.HISTORY}
    if len(measured)!=25:
        raise ValueError('Missing historical decision')
    for run,map_name in [(OLD,{'S-L1':'L1'}),(PRIOR,{'2B':'C5'}),(SINGLE,{n:n for n in d.HISTORY})]:
        src=root.parent/run
        ref=info[ARCHIVES[run][2]]
        lock=src/'decisions/choices.json.gz'
        if sha(lock)!=ref['selection_sha'] or sha(src/'decisions/frozen.json')!=ref['frozen_sha']:
            raise ValueError('Changed historical A lock')
        result=json.loads(gzip.decompress(lock.read_bytes()))
        original={(map_name[c['name']],c['data_seed']):c for c in result if c['name'] in map_name}
        if set(original)!={(n,s) for n in map_name.values() for s in d.CONFIRM}:
            raise ValueError('Changed historical A pools')
        for key,c in original.items():
            if (any(c[k]!=measured[key][k] for k in ('r','run_seed','mse_a','missing','pool_size','n_valid'))
                    or run==SINGLE and c['physical_id']!=measured[key]['physical_id']):
                raise ValueError('Historical decision mismatch '+str(key))


def preflight(root):
    from ..gh103.templates import reconstruct
    from . import selection
    info=read(root/'prior.json')
    verify_data(root,read(root.parent/SINGLE/'datasets/confirm.json'))
    for run,(proto,rev,tag) in ARCHIVES.items():
        src=root.parent/run
        receipt=read(src/'complete.json')
        ref=info[tag]
        if (not receipt['recomputed'] or read(src/'source.json')['revision']!=rev
                or any(receipt[k]!=ref[k] for k in ('run_id','revision','selection_sha','frozen_sha'))
                or sha(src/'calibration.json')!=sha(root/'calibration.json')
                or any(sha(src/'compact'/f)!=v for f,v in ref['tables'].items())):
            raise ValueError('Historical receipt, calibration or file changed '+run)
        for s in d.CONFIRM:
            data_ref(src,dict(scenario=d.SMOOTH,data_seed=s,cohort='confirm'),deep=True)
    pools=defaultdict(list)
    templates={}
    for t in d.historical():
        src,raw,rev=resolve(root,t)
        path=folder(src,raw)
        f=read(path/'done.json')
        rs=t['run_seed']
        if (not ARCHIVES[t['source_run']][0].valid(src,raw,rev) or not replay_valid(src,raw,rev)
                or f['numeric_failure'] or not f.get('paired',True) or f['streams']!=streams(rs,200)
                or read(replay_dir(src,raw)/'done.json')['replacement_sha']!=info['datasets'][str(t['data_seed'])]['replacement_sha']):
            raise ValueError('Historical endpoint or replay changed '+t['physical_id'])
        if t['name']=='L1':
            templates[str(rs)]=reconstruct(src,raw)
        if t['source_run']==SINGLE and (path/'prefix.pt').exists():
            raise ValueError('Check unregistered historical prefix before reconstruction')
        c=selection.validation(root,t)
        m=d.original_m(rs)
        expected=float(np.float32(abs(m))+np.float32(.05)) if t['name']=='A5' else m
        if not c['eligible'] or c['tau0']!=expected or templates[str(rs)]['tau0_original']!=m:
            raise ValueError('Historical initialization or endpoint changed')
        pools[t['pool_id']].append(dict(c,source='history',source_revision=rev))
    decisions=[selection.decide(pool) for pool in pools.values()]
    verify_locks(root,decisions)
    # No new test response is involved. All five historical A choices per cell are fixed.
    from ..gh500.analysis import endpoint
    from ..activation600.analysis import _data
    cal=read(root/'calibration.json')['scenarios'][d.SMOOTH]
    cache,groups={},defaultdict(list)
    for t in d.historical():
        src,raw,_=resolve(root,t)
        s=t['data_seed']
        if s not in cache:
            cache[s]=_data(src,raw,cal)
        c=next(x for x in pools[t['pool_id']] if x['r']==t['r'])
        path=folder(src,raw)
        with np.load(path/'arrays.npz',allow_pickle=False) as arrays:
            run=endpoint(t,c,read(path/'done.json'),arrays,cache[s])
        groups[t['name']].append(run)
    references(groups)
    print('Verified 125 historical trajectories and 25 A decisions',flush=True)
    return templates
