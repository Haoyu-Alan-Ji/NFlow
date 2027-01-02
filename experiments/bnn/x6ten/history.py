"""Read-only reuse of the 25 GH175 X6 trajectories."""
import gzip
import json
import csv
import math
from statistics import fmean
from ..rwf_gating.pipeline import data_ref
from . import RUN,PRIOR,PRIOR_COMMIT,PRIOR_REV,design as d
from .protocol import sha,read,folder
from ..gh175 import protocol as previous


def resolve(root,t):
    if t['source_run']==RUN:
        return root,t,read(folder(root,t)/'done.json')['revision']
    raw=d.old.make('X6',t['data_seed'],t['r'])
    if (t['name']!='W1' or not t['fixed5'] or t['source_run']!=PRIOR or
            raw['physical_id']!=t['physical_id']):
        raise ValueError('Only original W1 X6 trajectories can be reused')
    return root.parent/PRIOR,raw,PRIOR_REV


def validate_tables(path):
    receipt=read(path/'receipt.json')
    if (receipt['run_id']!=PRIOR or receipt['source_commit']!=PRIOR_COMMIT
            or receipt['revision']!=PRIOR_REV or not receipt['recomputed']):
        raise ValueError('Unexpected historical X6 source')
    tables=receipt['published_tables_sha256']
    for name in ('choices.csv','runs.csv','candidates.csv','summary.json'):
        if sha(path/name)!=tables[name] or tables[name]!=receipt['files'][name]:
            raise ValueError('Changed GH175 output '+name)
    def rows(file):
        with (path/file).open(encoding='utf-8-sig',newline='') as f:
            return [r for r in csv.DictReader(f) if r['name']=='X6']
    old=rows('runs.csv')
    winners=rows('choices.csv')
    order={r['data_seed']:r for r in winners}
    if (len(old)!=25 or len(winners)!=5 or len(order)!=5
            or {r['physical_id'] for r in old}!={t['physical_id'] for t in d.historical()}
            or sum(r['corrected']=='True' for r in old)!=23
            or round(fmean(float(w['r2']) for w in winners),5)!=.85744
            or round(fmean(float(w['hidden_sparsity']) for w in winners)*100,2)!=59.73):
        raise ValueError('Historical X6 reference failed')
    for s in d.CONFIRM:
        pool=sorted([r for r in old if r['data_seed']==str(s)],key=lambda r:(float(r['mse_a']),int(r['r'])))
        win=pool[0]
        if (len(pool)!=5 or win['physical_id']!=order[str(s)]['physical_id']
                or any(r['eligible']!='True' for r in pool)
                or win['all_hidden']=='True' and any(r['all_hidden']=='False' and
                    float(r['mse_a'])<=1.10*float(win['mse_a']) for r in pool)):
            raise ValueError('Changed fixed-five assignment')
        if s==9310 and (win['run_seed']!='9318' or pool[2]['run_seed']!='9312' or pool[2]['all_hidden']!='False'):
            raise ValueError('Wrong 9310 reference')
    return dict(prior=PRIOR,revision=PRIOR_REV,prior_selection_sha=receipt['selection_sha'],
                frozen_sha=receipt['frozen_sha'],tables={f:tables[f] for f in
                ('choices.csv','runs.csv','candidates.csv','summary.json')})


def old_decisions(root):
    src=root.parent/PRIOR
    info=read(root/'prior.json')
    locked=src/'decisions/choices.json.gz'
    if (sha(locked)!=info['prior_selection_sha'] or sha(src/'decisions/frozen.json')!=info['frozen_sha']):
        raise ValueError('GH175 lock changed')
    rows=[c for c in json.loads(gzip.decompress(locked.read_bytes())) if c['name']=='X6']
    if len(rows)!=5:
        raise ValueError('Missing original five decisions')
    return {c['data_seed']:c for c in rows}


def verify_locks(root,choices):
    previous_choices=old_decisions(root)
    for mode in ('five_plain','five_sparse'):
        controls=[c for c in choices if c['name']=='W1' and c['mode']==mode]
        if len(controls)!=5 or any(any(c[k]!=previous_choices[c['data_seed']][k] for k in
                               ('r','run_seed','mse_a','physical_id')) for c in controls):
            raise ValueError('W1 fixed-five regression '+mode)


def preflight(root):
    from .selection import validation
    from ..depth_tuning.models import streams
    info=read(root/'prior.json')
    src=root.parent/PRIOR
    prior=read(src/'complete.json')
    if (prior['revision']!=PRIOR_REV or not prior['recomputed'] or
            any(sha(src/'compact'/f)!=digest for f,digest in info['tables'].items())):
        raise ValueError('Historical tables changed')
    winners=old_decisions(root)
    tags={}
    pools={s:[] for s in d.CONFIRM}
    for t in d.historical():
        src,raw,rev=resolve(root,t)
        data_ref(src,raw,deep=True)
        dest=folder(src,raw)
        pref=d.old.prefix_for(raw)
        if (not previous.valid(src,raw,rev) or not previous.replay_valid(src,raw,rev)
                or not previous.valid(src,pref,rev)):
            raise ValueError('Missing original X6 fit or prefix')
        row=validation(root,t)
        record=read(dest/'done.json')
        if not row['eligible'] or record['streams']!=streams(t['run_seed'],200):
            raise ValueError('Invalid prior trajectory')
        pools[t['data_seed']].append(row)
        audit=read(dest/'audit.json')
        tags[str(t['run_seed'])]={k:audit[k] for k in ('template_sha256','effective_init_sha256','tau0','tau0_original')}
    for s,pool in pools.items():
        win=min(pool,key=lambda c:(c['mse_a'],c['r']))
        if any(win[k]!=winners[s][k] for k in ('run_seed','mse_a','physical_id')):
            raise ValueError('Historical A validation mismatch')
    print('Verified GH175 X6 25 fits, prefixes, replay archives and five original decisions',flush=True)
    return tags


def compare_runs(root,runs):
    past={r['physical_id']:r for r in runs if r['source_run']==PRIOR}
    with (root.parent/PRIOR/'compact/runs.csv').open(encoding='utf-8-sig',newline='') as f:
        old=[c for c in csv.DictReader(f) if c['name']=='X6']
    if len(old)!=25 or len(past)!=25:
        raise ValueError('Incomplete history')
    for c in old:
        v=past[c['physical_id']]
        if (any(str(v[k])!=c[k] for k in ('corrected','all_hidden','K','fp','fn','n_h1','n_h2')) or
                any(not math.isclose(float(c[k]),v[k],rel_tol=1.e-10,abs_tol=1.e-10) for k in
                    ('mse_a','r2','hidden_paths','r2_int_5_6','r2_int_7_8','r2_int_9_10'))):
            raise ValueError('Historical endpoint did not reproduce '+c['physical_id'])
