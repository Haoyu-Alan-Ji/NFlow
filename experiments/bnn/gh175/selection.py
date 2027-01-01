"""One ordinary GH winner per pool. Only the A responses and 500-draw natural means are read."""
from collections import defaultdict
import gzip
import math
import os
import tempfile
import numpy as np
from ..gh500 import selection as old

from . import RUN, OLD, PRIOR, SINGLE, OLD_REV, PRIOR_REV, SINGLE_REV, design as d
from .protocol import folder, data_dir, read, write, sha, encode, ident


KEYS=(*old.KEYS,'group','source_data_seed','source_r','target_data_seed','pool_id','source_run','physical_id')


def candidate(t,steps,failure,y,p,center):
    result=old.candidate(t,steps,failure,y,p,center)
    target=y.astype(np.float64)
    return {**result,**{k:t[k] for k in KEYS},
            'mse_a_constant':float(np.square(target-target.mean()).mean()),
            'mse_a_train_constant':float(np.square(target-center).mean())}


def validation(root,t):
    from .history import resolve
    src,raw,_=resolve(root,t)
    path=folder(src,raw)
    f=read(path/'done.json')
    original=d.original_m(t['run_seed'])
    with np.load(data_dir(src,raw)/'validation.npz',allow_pickle=False) as val, np.load(path/'a.npz',allow_pickle=False) as z:
        row=candidate(t,f['steps'],f['numeric_failure'],val['a'],z['pred'],float(val['train_mean']))
    return {**row,**{k:t['config'][k] for k in ('init_rule','offset','base_lr','made_lr','ratio','cutoff')},
            'paired':f.get('paired',True),'prefix_issue':f.get('prefix_issue',''),
            'prediction_path':t['source_run']+'/'+('pilot/' if t['cohort']=='pilot' else '')+'fits/'+d.key(raw),
            'tau0_original':original,'tau0':f.get('tau0',original)}


def decide(pool):
    if any(c['r']!=c['source_r'] for c in pool):
        raise ValueError('Changed source index')
    w=old.decide(pool)
    winner=next((c for c in pool if c['selected']),None)
    w.update({k:winner[k] if winner else None for k in ('source_run','physical_id','source_revision')})
    return dict(w,source_r=w['r'],**{k:pool[0][k] for k in
                ('group','source_data_seed','target_data_seed','pool_id')})


def choose(candidates,revision,pilot=False):
    expected=d.pilots() if pilot else d.candidates()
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

        source='new' if t['source_run']==RUN else 'history'
        rev={RUN:revision,OLD:OLD_REV,PRIOR:PRIOR_REV,SINGLE:SINGLE_REV}[t['source_run']]
        row=dict(c,source=source,source_revision=rev)
        rows.append(row)
        groups[t['pool_id']].append(row)
    if len(groups)!=(7 if pilot else 60) or any(
            tuple(c['source_r'] for c in pool)!=((0,) if pilot else d.starts(pool[0]['source_data_seed']))
            for pool in groups.values()):
        raise ValueError('Incorrect source grouping')
    return rows,[decide(pool) for pool in groups.values()]


def lock(root,pairs,revision,pilot=False,check=False):
    rows,choices=choose(pairs,revision,pilot)
    if not pilot:
        from .history import verify_locks
        verify_locks(root,choices)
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
             candidates=sum(c['pool_size'] for c in choices),history_decisions=0 if pilot else 25,
             new_decisions=7 if pilot else 35)
    if check:
        if rec!=read(dest/'frozen.json'):
            raise ValueError('A lock mismatch')
    else:
        write(dest/'frozen.json',rec,True)
    return rows,choices
