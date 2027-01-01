"""Read-only reconciliation of the original GH500 S-L1 and S-H2 archives."""
import csv
import gzip
import hashlib
import json
import math
from ..activation600.analysis import replacements
from ..depth_tuning.models import streams
from ..rwf_gating.pipeline import data_ref
from . import PRIOR, PRIOR_REV, PRIOR_COMMIT, design as d
from ..gh500 import selection
from ..gh500.protocol import read, sha, folder, replay_dir, valid, replay_valid



def _index(root):
    def rows(name):
        with (root/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            return [x for x in csv.DictReader(f) if x['name'] in ('S-L1','S-H2')]
    runs,choices,focus=rows('runs'),rows('choices'),rows('focus9320')
    index={(x['config_id'],int(x['run_seed'])):x for x in runs}
    elected={(x['config_id'],int(x['data_seed'])):x for x in choices}
    case={(x['name'],int(x['run_seed'])):x for x in focus}
    if (len(index),len(runs),len(elected),len(choices),len(case),len(focus))!=(50,50,10,10,10,10):
        raise ValueError('Incomplete or duplicate reference cases')
    for t in d.prior_tasks():
        cid,s,r=t['config_id'],t['data_seed'],t['run_seed']
        x=index[cid,r]
        if (any(str(t[k])!=x[k] for k in selection.KEYS) or x['numeric_failure'] or
                x['steps']!='2000' or not math.isfinite(float(x['mse_a'])) or x['source_revision']!=PRIOR_REV):
            raise ValueError('Invalid historical GH row')
        winner=min((index[cid,s+j] for j in d.starts(s)),key=lambda c:(float(c['mse_a']),int(c['r'])))
        if (any(winner[k]!=elected[cid,s][k] for k in (*selection.KEYS,'mse_a')) or
                (winner is x)!=(x['selected']=='True')):
            raise ValueError('Historical GH winner differs from minimum A loss')
        if s==9320 and any(case[t['name'],r][k]!=x[k] for k in
                ('data_seed','r','mse_a','selected','r2','K','r2_int_5_6','r2_int_7_8','r2_int_9_10')):
            raise ValueError('Changed 9320 case')
    return index,elected


def validate_tables(root):
    receipt=read(root/'receipt.json')
    if (receipt['run_id']!=PRIOR or not receipt['recomputed'] or
            receipt['revision']!=PRIOR_REV or receipt['source_commit']!=PRIOR_COMMIT or
            (receipt['fits'],receipt['groups'],receipt['decisions'])!=(600,120,120)):
        raise ValueError('Expected the GH500 receipt and matching original source')
    files=receipt['published_tables_sha256']
    if any(sha(root/name)!=digest for name,digest in files.items()):
        raise ValueError('Historical published table changed')
    runs,winners=_index(root)
    if sum(r['corrected']=='True' for r in runs.values() if r['recipe']=='L1')!=13:
        raise ValueError('Historical classification changed')
    datasets={}
    for (cid,rs),row in runs.items():
        s=int(row['data_seed'])
        info=dict(data_hash=row['data_hash'],split_hash=row['split_hash'],
                  replacement_sha=hashlib.sha256(replacements(s,1000).tobytes()).hexdigest())
        if info!=datasets.setdefault(str(s),info) or row['replacement_sha']!=info['replacement_sha']:
            raise ValueError('Historical data or replacement hashes differ within seed')
    return dict(run_id=PRIOR,revision=PRIOR_REV,selection_sha=receipt['selection_sha'],
                frozen_sha=receipt['frozen_sha'],tables={k:files[k] for k in
                ('choices.csv','runs.csv','focus9320.csv','summary.json')},datasets=datasets)


def annotated(x):
    def value(k,v):
        if k in ('numeric_failure','a_error','b_error','exclude_reason','reason'):
            return v
        if not v:
            return None
        if v in ('True','False'):
            return v=='True'
        try:
            return int(v) if v.isdecimal() else float(v)
        except ValueError:
            return v
    row={k:value(k,v) for k,v in x.items()}
    s=row['data_seed']
    return dict(row,source='history',group=row['recipe'],source_data_seed=s,source_r=row['r'],
                target_data_seed=s,pool_id=f"{row['name']}-from{s}-to{s}",paired=True)


def verify_data(root,records):
    ref=read(root/'prior.json')['datasets']
    old=read(root.parent/PRIOR/'datasets/confirm.json')
    if len(records)!=5 or records!=old:
        raise ValueError('Copied MSI training/validation/test data differ from the original files')
    for row in records.values():
        s=row['data_seed']
        expected=ref[str(s)]
        if (any(row[k]!=expected[k] for k in ('data_hash','split_hash')) or
                hashlib.sha256(replacements(s,1000).tobytes()).hexdigest()!=expected['replacement_sha']):
            raise ValueError('Changed data, split or four-corner stream')


def load(root,preflight=False):
    """Rebuild old A losses from original predictions. Keep source tasks for reading archives."""
    if not preflight and read(root/'decisions/frozen.json')['decisions']!=19:
        raise ValueError('Reference scores are loaded only after the new selection lock')
    ref=read(root/'prior.json')
    old=root.parent/PRIOR
    receipt=read(old/'complete.json')
    rev=ref['revision']
    lock=old/'decisions/choices.json.gz'
    if (not receipt['recomputed'] or any(ref[k]!=receipt[k] for k in ('revision','run_id','selection_sha','frozen_sha'))
            or read(old/'source.json')['revision']!=rev or sha(lock)!=ref['selection_sha']
            or sha(old/'decisions/frozen.json')!=ref['frozen_sha']
            or sha(old/'calibration.json')!=sha(root/'calibration.json')
            or any(sha(old/'compact'/name)!=v for name,v in ref['tables'].items())):
        raise ValueError('Historical revision or lock changed')
    verify_data(root,read(old/'datasets/confirm.json'))
    tasks=d.prior_tasks()
    proposals=[]
    seen=set()
    for t in tasks:
        seed=t['data_seed']
        if seed not in seen:
            data_ref(old,t,deep=True)
            seen.add(seed)
        f=read(folder(old,t)/'done.json')
        corner=read(replay_dir(old,t)/'done.json')
        if (not valid(old,t,rev) or not replay_valid(old,t,rev)
                or f['streams']!=streams(t['run_seed'],200)
                or corner['replacement_sha']!=ref['datasets'][str(seed)]['replacement_sha']):
            raise ValueError('Historical fit or replay changed '+d.key(t))

        proposals.append(dict(selection.validation(old,t),source='new',source_run=PRIOR,source_revision=rev))
    source=json.loads(gzip.decompress(lock.read_bytes()))
    locked={(c['config_id'],c['data_seed']):c for c in source if c['name'] in ('S-L1','S-H2')}
    if len(locked)!=10 or len(source)!=100:
        raise ValueError('Missing original choices')
    for i in range(0,len(tasks),5):
        c=selection.decide(proposals[i:i+5])
        if c!=locked[c['config_id'],c['data_seed']]:
            raise ValueError('Recomputed historical A winner differs from frozen decision')
    print('Verified previous GH archive',len(tasks),'fits and',len(locked),'locks',rev,flush=True)
    if preflight:
        return
    index,elected=_index(old/'compact')
    rows=[annotated(index[t['config_id'],t['run_seed']]) for t in tasks]
    for c,row in zip(proposals,rows,strict=True):
        if any(c[k]!=row[k] for k in ('mse_a','eligible','rank_a','selected')):
            raise ValueError('Reconstructed historical A result changed')
    return old,rev,tasks,rows,[annotated(x) for x in elected.values()]
