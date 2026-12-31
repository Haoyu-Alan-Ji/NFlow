"""Select within a fixed pool using only noisy A and joint natural gate events."""
from collections import defaultdict
import gzip
import math
import os
import tempfile
import numpy as np

from . import design as d
from .protocol import folder, data_dir, read, write, sha, encode, ident

KEYS=('cohort','scenario','config_id','name','activation','recipe','gate','data_seed','r','run_seed','endpoint')
COMMON=('first5','best10','sparse10')
GATE_MODES=('gx5','gh5')


def structure(events, margins, hidden):
    """No support labels or predictions. Count products before averaging over draws."""
    widths=(200,*hidden)
    missing=dict(structure_valid=False,structure_eligible=False,hidden_density=None,
                 hidden_paths=None,path_rate=None,all_input=None,all_hidden=None,all_selected=None)
    if (events is None or margins is None or events.shape!=(500,sum(widths)) or events.dtype!=np.bool_
            or margins.shape!=events.shape or not np.isfinite(margins).all()
            or not np.array_equal(events,margins>0)):
        return missing
    layers=np.split(events,np.cumsum(widths)[:-1],axis=1)
    x,h1,h2=[z.sum(1) for z in layers]
    full=[bool((z.sum(0)>250).all()) for z in layers]
    paths=float(np.mean(h1*h2))
    route=float(np.mean(x*h1*h2>0))
    return dict(structure_valid=True,structure_eligible=route>0 and not all(full),
                hidden_density=paths/(hidden[0]*hidden[1]),hidden_paths=paths,path_rate=route,
                all_input=full[0],all_hidden=all(full[1:]),all_selected=all(full))


def candidate(t,steps,failure,y,p,events,margins,center):
    row={k:t[k] for k in KEYS}
    row.update(steps=steps,numeric_failure=failure,mse_a=None,q_a=None,a_r2=None,a_sd=None,
               a_error='numeric_failure' if failure else 'incomplete',
               delta_mse=None,paired_se=None,in_band=False,exclude_reason='')
    row.update(structure(events,margins,t['config']['hidden']))
    if failure or steps!=t['endpoint']:
        return row,None
    if y.shape!=(1000,) or not np.isfinite(y).all():
        raise ValueError('Invalid validation responses')
    if p.shape!=y.shape or not np.isfinite(p).all():
        return dict(row,a_error='invalid_A_prediction'),None
    p,y=p.astype(np.float64),y.astype(np.float64)
    losses=np.square(y-p)
    mse=float(losses.mean())
    if not math.isfinite(mse):
        return dict(row,a_error='invalid_A_loss'),None
    def score(c):
        v=float(np.square(y-c).mean())
        return 1-mse/v if v>0 else None
    row.update(mse_a=mse,q_a=score(center),a_r2=score(y.mean()),a_sd=float(p.std()),a_error='')
    return row,losses


def validation(root,t):
    dst=folder(root,t)
    info=read(dst/'done.json')
    with np.load(data_dir(root,t)/'validation.npz',allow_pickle=False) as val, np.load(dst/'a.npz',allow_pickle=False) as z:
        return candidate(t,info['steps'],info['numeric_failure'],val['a'],z['pred'],
                         z.get('gates'),z.get('gate_margin'),float(val['train_mean']))


def _ordinary(rows):
    return min((c for c in rows if c['mse_a'] is not None),key=lambda c:(c['mse_a'],c['r']),default=None)


def shortlist(pool):
    rows=[c for c,_ in pool]
    best=_ordinary(rows)
    if best is not None:
        ref=next(loss for c,loss in pool if c is best)
    for c,loss in pool:
        if loss is None:
            reason=c['a_error']
        else:
            if loss.shape!=(1000,) or float(loss.mean())!=c['mse_a']:
                raise ValueError('Validation row order or loss mismatch')
            se=float(np.std(loss-ref,ddof=1)/math.sqrt(len(loss)))
            delta=c['mse_a']-best['mse_a']
            c.update(delta_mse=delta,paired_se=se,in_band=delta<=se)
            reason=('outside_paired_se' if not c['in_band'] else
                    'missing_structure' if not c['structure_valid'] else
                    'no_route' if c['path_rate']==0 else 'all_selected' if c['all_selected'] else '')
        c['exclude_reason']=reason
    return rows


def decisions(rows):
    first=rows[0]
    modes=COMMON if first['recipe']=='A' else COMMON+GATE_MODES
    for mode in modes:
        subset=[c for c in rows if (c['r']<5 if mode=='first5' else
                c['gate']==mode[:2].upper() if mode in GATE_MODES else True)]
        candidates=[c for c in subset if c['mse_a'] is not None]
        band=[c for c in candidates if c['in_band']]
        valid=[c for c in band if c['structure_eligible']]
        winner=_ordinary(candidates)
        fallback=False
        if mode=='sparse10' and winner is not None:
            if valid:
                winner=min(valid,key=lambda c:(c['hidden_density'],c['mse_a'],c['r']))
            else:
                fallback=True
        reason='fallback_no_valid_structure' if fallback else 'no_valid_A' if winner is None else ''
        rec={k:first[k] for k in ('name','activation','recipe','data_seed')}
        rec.update({k:(winner[k] if winner is not None else None) for k in
                    ('r','gate','config_id','run_seed','mse_a','hidden_density','path_rate')})
        yield dict(rec,mode=mode,fallback=fallback,reason=reason,pool_size=len(subset),
                   n_valid=len(candidates),n_band=len(band),n_eligible=len(valid))


def choose(pairs,pilot=False):
    groups=defaultdict(list)
    for row,loss in pairs:
        groups[row['name'],row['data_seed']].append((row,loss))
    rows,choices=[],[]
    for pool in groups.values():
        pool.sort(key=lambda pair:pair[0]['r'])
        for c,_ in pool:
            expected=d.make(c['activation'],c['recipe'],c['data_seed'],c['r'],pilot)
            if any(c[k]!=expected[k] for k in KEYS):
                raise ValueError('Wrong pool member')
        size=10 if not pilot else (1 if pool[0][0]['recipe']=='A' else 2)
        if [c['r'] for c,_ in pool]!=list(range(size)):
            raise ValueError('Duplicate or incomplete candidate pool')
        scored=shortlist(pool)
        rows.extend(scored)
        choices.extend(decisions(scored))
    if (len(rows),len(groups),len(choices))!=((20,12,52) if pilot else (600,60,260)):
        raise ValueError('Incomplete candidate roster or A decisions')
    return rows,choices


def lock(root,pairs,revision,pilot=False,check=False):
    rows,choices=choose(pairs,pilot)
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
    rec=dict(revision=revision,groups=12 if pilot else 60,decisions=len(choices),
             choices_sha256=sha(path),a_sha256=ident(rows),missing=sum(c['r'] is None for c in choices),
             fallback=sum(c['fallback'] for c in choices))
    if check:
        if rec!=read(dest/'frozen.json'):
            raise ValueError('A lock mismatch')
    else:
        write(dest/'frozen.json',rec,True)
    return rows,choices
