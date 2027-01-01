"""One ordinary GH winner per pool. Only the A responses and 500-draw natural means are read."""
from collections import defaultdict
import gzip
import math
import os
import tempfile
from ..gh500 import selection as old

from . import RUN, design as d
from .protocol import folder, data_dir, read, write, sha, encode, ident


KEYS=(*old.KEYS,'group','source_data_seed','source_r','target_data_seed','pool_id')


def candidate(t,*args,**kwargs):
    return {**old.candidate(t,*args,**kwargs),**{k:t[k] for k in KEYS}}


def validation(root,t):
    dst=folder(root,t)
    info=read(dst/'done.json')
    return dict(old.validation(root,t),**{k:t[k] for k in KEYS if k not in old.KEYS},
                paired=info['paired'],prefix_issue=info.get('prefix_issue',''))


def decide(pool):
    # Each eligible source_r is the historical r, including on transferred data.
    if any(c['r']!=c['source_r'] for c in pool):
        raise ValueError('Changed source index')
    w=old.decide(pool)
    return dict(w,source_r=w['r'],**{k:pool[0][k] for k in
                ('group','source_data_seed','target_data_seed','pool_id')})


def choose(candidates,revision,pilot=False):
    expected=d.pilots() if pilot else d.tasks()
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

        row=dict(c,source='new',source_run=RUN,source_revision=revision)
        rows.append(row)
        if t['pool_id']:
            groups[t['pool_id']].append(row)
        else:
            row.update(rank_a=None,selected=False,exclude_reason='diagnostic_only',delta_mse=None)
    if len(groups)!=(4 if pilot else 19) or any(
            tuple(c['source_r'] for c in pool)!=((0,) if pilot else d.starts(pool[0]['source_data_seed']))
            for pool in groups.values()):
        raise ValueError('Incorrect source grouping')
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
             candidates=sum(c['pool_size'] for c in choices),history_groups=0 if pilot else 10,history_decisions=0 if pilot else 10)
    if check:
        if rec!=read(dest/'frozen.json'):
            raise ValueError('A lock mismatch')
    else:
        write(dest/'frozen.json',rec,True)
    return rows,choices
