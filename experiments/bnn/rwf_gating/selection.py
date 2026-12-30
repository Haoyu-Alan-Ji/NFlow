"""Only A and the completion indicators enter the locked subset decisions."""
import gzip
import hashlib
import os
import tempfile
import numpy as np
from ..u_init.selection import choose
from .protocol import folder, data_dir, read, write, sha, encode

KEYS=('cohort','scenario','config_id','data_seed','r','run_seed','endpoint')


def validation(root,t):
    dst=folder(root,t)
    r=read(dst/'done.json')
    a={k:t[k] for k in KEYS}
    a.update(steps=r['steps'],numeric_failure=r['numeric_failure'],mse_a=None,
             q_a=None,a_r2=None,a_sd=None,a_error='incomplete')
    if r['numeric_failure'] or r['steps']!=t['endpoint']:
        return a
    with np.load(data_dir(root,t)/'validation.npz',allow_pickle=False) as z:
        y=z['a'].astype(np.float64)
        center=float(z['train_mean'])
    with np.load(dst/'a.npz',allow_pickle=False) as z:
        p=z['pred'].astype(np.float64)
    if p.shape!=y.shape or not np.isfinite(p).all():
        return dict(a,a_error='invalid_A_prediction')
    sse=float(np.square(y-p).sum())
    def score(c):
        v=float(np.square(y-c).sum())
        return 1-sse/v if v>0 else None
    a.update(mse_a=sse/len(y),q_a=score(center),a_r2=score(y.mean()),a_sd=float(p.std()),a_error='')
    return a


def lock(root,rows,revision,pilot=False,check=False):
    dest=root/'decisions'
    dest.mkdir(exist_ok=True,parents=True)
    choices=list(choose(rows))
    n,groups,mask=(24,24,1) if pilot else (245520,240,1023)
    if (len(choices)!=n or sum(c['mask']==mask for c in choices)!=groups
        or not pilot and sum(c['k']==5 for c in choices)!=240*252):
        raise ValueError('Wrong number of A choices')
    path=dest/'choices.json.gz'
    packed=gzip.compress(encode(choices),compresslevel=4,mtime=0)
    rec=dict(revision=revision,groups=groups,subsets=n,choices_sha256=hashlib.sha256(packed).hexdigest(),
             a_sha256=hashlib.sha256(encode(rows)).hexdigest(),missing=sum(c['r'] is None for c in choices))
    if not check and not path.exists():
        with tempfile.NamedTemporaryFile(dir=dest,delete=False) as f:
            f.write(packed)
        try:
            os.link(f.name,path)
        finally:
            os.unlink(f.name)
    if sha(path)!=rec['choices_sha256']:
        raise ValueError('A decisions have changed')
    if check:
        if rec!=read(dest/'frozen.json'):
            raise ValueError('A lock mismatch')
    else:
        write(dest/'frozen.json',rec,True)
    return choices
