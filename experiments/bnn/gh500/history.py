"""Read-only reconciliation of the original activation600 GH archives."""
import csv
import gzip
import hashlib
import json
import math
from ..activation600.analysis import replacements
from ..depth_tuning.models import streams
from ..rwf_gating.pipeline import data_ref
from . import PRIOR, design as d, selection
from .protocol import read, sha, folder, replay_dir, valid, replay_valid


def _index(root):
    def rows(name):
        with (root/name).open(encoding='utf-8-sig',newline='') as f:
            return [r for r in csv.DictReader(f) if r['activation'] in ('S','G') and
                    r['recipe'] in ('B','C') and r['gate']=='GH' and r.get('mode','gh5')=='gh5']
    runs,choices=rows('runs.csv'),rows('choices.csv')
    index={(x['config_id'],int(x['run_seed'])):x for x in runs}
    elected={(x['config_id'],int(x['data_seed'])):x for x in choices}
    if (len(index),len(runs),len(elected),len(choices))!=(100,100,20,20):
        raise ValueError('Incomplete or duplicate reference cases')
    for t in d.prior_tasks():
        x=index[t['config_id'],t['run_seed']]
        if (any(str(t[k])!=x[k] for k in selection.KEYS) or x['numeric_failure'] or
                x['steps']!='2000' or not math.isfinite(float(x['mse_a']))):
            raise ValueError('Invalid historical GH row')
        s=t['data_seed']
        winner=min((index[t['config_id'],s+r] for r in d.starts(s)),key=lambda c:(float(c['mse_a']),int(c['r'])))
        locked=elected[t['config_id'],s]
        if any(winner[k]!=locked[k] for k in (*selection.KEYS,'mse_a')):
            raise ValueError('Historical GH winner differs from minimum A loss')
    return index,elected


def validate_tables(root):
    """Pin the published evidence without exporting any outcomes to new training jobs."""
    receipt=read(root/'receipt.json')
    if (receipt['run_id']!=PRIOR or not receipt['recomputed'] or
            (receipt['fits'],receipt['groups'],receipt['decisions'])!=(600,60,260)):
        raise ValueError('Expected the complete activation600 receipt')
    files=receipt['published_tables_sha256']
    if any(sha(root/name)!=digest for name,digest in files.items()):
        raise ValueError('Historical published table changed')
    runs,winners=_index(root)
    expected={('S',9325):(.8368,.9450,.0019,.9477,16,5,True),('S',9329):(.8356,.9572,.9270,.0015,14,3,False),
              ('G',9325):(.7205,.9267,-.0016,-.0025,13,3,False),('G',9329):(.9266,.9303,.9095,.8927,17,3,True)}
    datasets={}
    for (cid,rs),row in runs.items():
        s=int(row['data_seed'])
        info=dict(data_hash=row['data_hash'],split_hash=row['split_hash'],
                  replacement_sha=hashlib.sha256(replacements(s,1000).tobytes()).hexdigest())
        if info!=datasets.setdefault(str(s),info):
            raise ValueError('Historical data hashes differ within seed')
        if row['recipe']=='C' and rs in (9325,9329):
            obs=tuple(round(float(row[k]),4) for k in ('r2','r2_int_5_6','r2_int_7_8','r2_int_9_10'))
            obs+=int(row['n_h1']),int(row['n_h2']),row['r']==winners[cid,s]['r']
            if obs!=expected[row['activation'],rs] or row['fp']!='0' or row['fn']!='0':
                raise ValueError('Reference 9320 identity or score mismatch')
    return dict(run_id=PRIOR,revision=receipt['revision'],selection_sha=receipt['selection_sha'],
                frozen_sha=receipt['frozen_sha'],tables={k:files[k] for k in ('choices.csv','runs.csv','summary.json')},
                datasets=datasets)


def verify_data(root,records):
    ref=read(root/'prior.json')['datasets']
    old=read(root.parent/PRIOR/'datasets/confirm.json')
    if len(records)!=5 or records!=old:
        raise ValueError('Regenerated MSI training/validation/test data differ from the original files')
    for row in records.values():
        s=row['data_seed']
        expected=ref[str(s)]
        if (any(row[k]!=expected[k] for k in ('data_hash','split_hash')) or
                hashlib.sha256(replacements(s,1000).tobytes()).hexdigest()!=expected['replacement_sha']):
            raise ValueError('Changed data, split or four-corner stream')


def load(root,preflight=False):
    """Rebuild old A losses from original predictions. Keep source tasks for reading archives."""
    if not preflight and read(root/'decisions/frozen.json')['decisions']!=100:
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
        proposals.append(dict(selection.validation(old,t),name=t['name']+'-GH',recipe=t['recipe']+'-GH'))
    rows,choices=selection.choose(proposals,rev,history=True)
    source=json.loads(gzip.decompress(lock.read_bytes()))
    locked={(c['config_id'],c['data_seed']):c for c in source if c['mode']=='gh5' and c['activation'] in d.ACTIVATIONS}
    if len(locked)!=20:
        raise ValueError('Expected all twenty old GH choices')
    for c in choices:
        w=locked[c['config_id'],c['data_seed']]
        if any(c[k]!=w[k] for k in ('mse_a','r','run_seed','gate','n_valid','mode')):
            raise ValueError('Reference winner or original loss changed')
    print('Verified previous GH archive',len(rows),'fits and',len(choices),'locks',rev,flush=True)
    return old,rev,tasks,rows,choices


def check_scores(old,runs):
    index,_=_index(old/'compact')
    numeric=('r2','mse_a','q_a','r2_int_5_6','r2_int_7_8','r2_int_9_10','c_h','g3','g5',
             'path_rate','hidden_paths','hidden_density','n_h1','n_h2','n_x','fp','fn','edges_mean')
    for row in runs:
        if row['source']=='history':
            orig=index.pop((row['config_id'],row['run_seed']))
            for k in numeric:
                if not math.isclose(float(orig[k]),row[k],rel_tol=1e-10,abs_tol=1e-10):
                    raise ValueError(f'Historical result changed {row["name"]} {row["run_seed"]} {k}')
            if str(row['success'])!=orig['success']:
                raise ValueError('Historical success classification changed')
    if index:
        raise ValueError('Reference runs missing from reconstruction')
