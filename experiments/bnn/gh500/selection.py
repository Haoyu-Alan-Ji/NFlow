"""One ordinary GH winner per pool. Only the A responses and 500-draw natural means are read."""
from collections import defaultdict
import gzip
import math
import os
import tempfile
import numpy as np

from . import RUN, PRIOR, design as d
from .protocol import folder, data_dir, read, write, sha, encode, ident

KEYS=('cohort','scenario','config_id','name','activation','recipe','gate','data_seed','r','run_seed','endpoint')


def candidate(t,steps,failure,y,p,center):
    row={k:t[k] for k in KEYS}
    row.update(steps=steps,numeric_failure=failure,mse_a=None,q_a=None,a_r2=None,a_sd=None,
               a_error='numeric_failure' if failure else 'incomplete',
               eligible=False,rank_a=None,selected=False)
    if failure or steps!=t['endpoint']:
        return row
    if y.shape!=(1000,) or not np.isfinite(y).all():
        raise ValueError('Invalid validation responses')
    if p.shape!=y.shape or not np.isfinite(p).all():
        return dict(row,a_error='invalid_A_prediction')
    p,y=p.astype(np.float64),y.astype(np.float64)
    losses=np.square(y-p)
    mse=float(losses.mean())
    if not math.isfinite(mse):
        return dict(row,a_error='invalid_A_loss')
    def score(c):
        v=float(np.square(y-c).mean())
        return 1-mse/v if v>0 else None
    row.update(mse_a=mse,q_a=score(center),a_r2=score(y.mean()),a_sd=float(p.std()),a_error='',eligible=True)
    return row



def validation(root,t):
    dst=folder(root,t)
    info=read(dst/'done.json')
    with np.load(data_dir(root,t)/'validation.npz',allow_pickle=False) as val, np.load(dst/'a.npz',allow_pickle=False) as z:
        return candidate(t,info['steps'],info['numeric_failure'],val['a'],z['pred'],float(val['train_mean']))


def decide(pool):
    valid=sorted((c for c in pool if c['eligible']),key=lambda c:(c['mse_a'],c['r']))
    ranks={c['r']:i for i,c in enumerate(valid,1)}
    winner=valid[0] if valid else None
    for c in pool:
        c.update(rank_a=ranks.get(c['r']),selected=c is winner,exclude_reason=c['a_error'],
                 delta_mse=c['mse_a']-winner['mse_a'] if c['eligible'] else None)
    keys=('name','activation','recipe','config_id','data_seed','gate','source','source_run','source_revision')
    choice={k:pool[0][k] for k in keys}
    choice.update({k:winner[k] if winner else None for k in ('r','run_seed','mse_a')})
    return dict(choice,mode='gh5',missing=winner is None,pool_size=len(pool),n_valid=len(valid),
                reason='' if winner else 'no_eligible_candidate')


def choose(candidates,revision,pilot=False,history=False):
    if pilot and history:
        raise ValueError('Pilot is isolated')
    expected=(list(map(d.historical,d.prior_tasks())) if history else d.pilots() if pilot else d.tasks())
    got={(x['config_id'],x['data_seed'],x['r']):x for x in candidates}
    if len(got)!=len(candidates) or len(got)!=len(expected):
        raise ValueError('Duplicate or missing candidates')
    rows=[]
    groups=defaultdict(list)
    for t in expected:
        c=got.pop((t['config_id'],t['data_seed'],t['r']),None)
        if (not c or any(c[k]!=t[k] for k in KEYS) or
                c['eligible']!=(c['steps']==t['endpoint'] and not c['numeric_failure'] and
                c['mse_a'] is not None and math.isfinite(c['mse_a']) and c['mse_a']>=0)):
            raise ValueError('Incorrect candidate identity or eligibility')
        row=dict(c,source='history' if history else 'new',source_run=PRIOR if history else RUN,
                 source_revision=revision)
        rows.append(row)
        groups[t['name'],t['data_seed']].append(row)
    if len(groups)!=(20 if pilot or history else 100) or any(
            tuple(c['r'] for c in pool)!=((0,) if pilot else d.starts(seed))
            for (_,seed),pool in groups.items()):
        raise ValueError('Incorrect GH start set')
    return rows,[decide(pool) for pool in groups.values()]


def lock(root,pairs,revision,pilot=False,check=False):
    rows,choices=choose(pairs,revision,pilot)
    dest=root/'decisions'
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/'choices.json.gz'
    packed=gzip.compress(encode(choices),compresslevel=4,mtime=0)
    if not check and not path.exists():
        with tempfile.NamedTemporaryFile(dir=dest,delete=False) as f:
            f.write(packed)
        try:
            os.link(f.name,path)
        finally:
            os.unlink(f.name)
    if path.read_bytes()!=packed:
        raise ValueError('A decisions changed')
    rec=dict(revision=revision,groups=len(choices),decisions=len(choices),
             choices_sha256=sha(path),a_sha256=ident(rows),missing=sum(c['r'] is None for c in choices),
             history_groups=0 if pilot else 20,history_decisions=0 if pilot else 20)
    if check:
        if rec!=read(dest/'frozen.json'):
            raise ValueError('A lock mismatch')
    else:
        write(dest/'frozen.json',rec,True)
    return rows,choices
