"""Evaluate the frozen X6 rules, pairing within data seed. Each dataset has equal weight."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from ..depth_tuning.analysis import _csv
from ..depth_tuning.stats import finite, pick
from ..gh425.stats import count, diff
from ..u_init.stats import PAIRS
from . import design as d, selection
from .protocol import read, sha

CONTRASTS = (('five_plain','ten_plain'), ('five_sparse','ten_sparse'),
             ('five_plain','five_sparse'), ('ten_plain','ten_sparse'),
             ('ten_sparse','ten_majority'))
INTERACTIONS = tuple('r2_int_'+p for p in PAIRS)
BOTH = tuple('both_'+p for p in PAIRS)
RECOVERED = tuple('recovered_'+p for p in PAIRS)
FLAGS = ('corrected','scorable','unknown','exact','k2','k3','nonfull','all_hidden','full_open',
         'no_route','b_near_constant',*BOTH,*RECOVERED)
SCORES = ('mse_a','r2','K','hidden_paths','hidden_sparsity','n_x','n_h1','n_h2','fp','fn',*INTERACTIONS)
SUBSET_METRICS = ('mse_a','r2','K','hidden_paths','hidden_sparsity','fp','fn')
SUBSET_RATES = ('nonfull','corrected','switched','k2','k3')


def _mean(values):
    values = list(values)
    return fmean(values) if values and all(map(finite,values)) else None


def _summarize_rows(row, rows, prefix):
    for k in FLAGS:
        row[prefix+k] = count(rows,k)
    for k in SCORES:
        valid = [r[k] for r in rows if finite(r.get(k))]
        row[prefix+k+'_n'] = len(valid)
        row[prefix+k+'_mean'] = _mean(valid) if len(valid)==len(rows) else None
        row[prefix+'available_'+k+'_mean'] = _mean(valid)


def _winner(c, index):
    r = {} if c['missing'] else index[c['name'],c['run_seed']]
    if r and any(c[k]!=r[k] for k in ('r','mse_a','all_hidden','data_seed')):
        raise ValueError('Score and lock mismatch')
    return {**c, **pick(r, (*SCORES,*FLAGS,'prediction_path','failure_type','structure_valid'))}


def _pool_rows(pool, winners, pilot):
    for budget, method in [(5,'five_sparse'),(10,'ten_sparse')]:
        subset = pool if budget==10 or pilot else [r for r in pool if r['fixed5']]
        choice = winners[method]
        first = winners['five_plain' if budget==5 else 'ten_plain']
        row = dict(choice, first_r2=first['r2'],first_hidden_paths=first['hidden_paths'],
                   first_K=first['K'], pool_success=count(subset,'corrected'),
                   pool_scorable=count(subset,'scorable'), pool_unknown=count(subset,'unknown'),
                   pool_numeric_failure=count(subset,'numeric_failure'),
                   pool_K_n=sum(finite(r.get('K')) for r in subset),
                   dense_reason=choice['reason'] if choice['all_hidden'] else None)
        for k in ('corrected','k2','k3',*BOTH,*RECOVERED):
            row['pool_any_'+k] = any(r.get(k) for r in subset)
        row.update(pool_train_s=sum(r['train_s'] for r in subset),
                   pool_wall_s=sum(r['wall_s'] for r in subset))
        yield row


def _paired(a,b):
    row = dict(name=a['name'], data_seed=a['data_seed'], baseline=a['mode'], mode=b['mode'],
               old_run_seed=a['run_seed'], run_seed=b['run_seed'],
               changed=None if a['missing'] or b['missing'] else a['r']!=b['r'],
               old_mse_min=a['mse_min'],mse_min=b['mse_min'],old_limit=a['limit'],limit=b['limit'],
               old_reason=a['reason'],reason=b['reason'])
    for k in (*SCORES,*FLAGS):
        row['old_'+k] = a[k]
        row[k] = b[k]
        row['delta_'+k] = diff(b[k],a[k])
    return row


def _overview(runs,winners,mode,pilot):
    first = winners[0]
    pool = runs if first['budget']==10 or pilot else [r for r in runs if r['fixed5']]
    row = dict(name=first['name'],scenario=first['scenario'],mode=mode,budget=first['budget'],
               rule=first['rule'], planned=len(pool),planned_choices=len(winners),
               missing_pools=count(winners,'missing'), eligible=count(pool,'eligible'),
               numeric_failures=count(pool,'numeric_failure'), switched=count(winners,'switched'))
    _summarize_rows(row,pool,'')
    _summarize_rows(row,winners,'chosen_')
    for k in ('k2','k3','corrected',*BOTH,*RECOVERED):
        row['pool_any_'+k] = len({r['data_seed'] for r in pool if r[k]})
    for key in ('no_nonfull','outside_tolerance','no_strict_majority'):
        row[key] = sum(c['reason']==key for c in winners)
    return row


def _subset_summary(name,seed,rule,rows):
    valid = [c for c in rows if not c['missing']]
    row = dict(name=name, data_seed=seed, rule=rule, subsets=len(rows),
               selected=len(valid), missing=len(rows)-len(valid))
    for k in SUBSET_RATES:
        row[k+'_n'] = count(valid,k)
        row[k+'_rate'] = count(valid,k)/len(valid) if valid else None
    for k in SUBSET_METRICS:
        values = [r[k] for r in valid if finite(r[k])]
        row[k+'_n'] = len(values)
        row[k+'_mean'] = _mean(values)
        row[k+'_complete_mean'] = row[k+'_mean'] if len(values)==len(rows) else None
        points = np.quantile(values,[.25,.5,.75],method='linear').tolist() if values else (None,)*3
        for label,q in zip(('q25','median','q75'),points,strict=True):
            row[k+'_'+label] = q
    return row


def _summarize_subsets(subsets):
    groups = defaultdict(list)
    for c in subsets:
        groups[c['name'],c['rule'],c['data_seed']].append(c)
    records = []
    for name in d.ALL:
        for rule in ('ordinary','tolerance'):
            rows = [_subset_summary(name,s,rule,groups[name,rule,s]) for s in d.CONFIRM]
            if any(r['subsets']!=252 for r in rows):
                raise ValueError('Expected exactly 252 subsets in every pool')
            result = dict(name=name, data_seed=None, rule=rule)
            for k in rows[0]:
                if k not in result:
                    values = [r[k] for r in rows]
                    result[k] = sum(values) if k.endswith('_n') or k in ('subsets','selected','missing') else _mean(values)
            records.extend([*rows,result])
    return records


def _cost(name,runs):
    row = dict(name=name)
    for label,subset in (
            ('five',[r for r in runs if r['fixed5']]),('ten',runs),
            ('extra',[r for r in runs if not r['fixed5']]),
            ('history',[r for r in runs if r['source']=='history']),
            ('new',[r for r in runs if r['source']=='new'])):
        row[label+'_runs'] = len(subset)
        row[label+'_updates'] = sum(r['steps'] for r in subset)
        for k in ('wall_s','train_s'):
            row[label+'_'+k] = sum(r[k] for r in subset)
    return row


def tabulate(runs, choices, subsets, pilot=False):
    index, pools = {}, defaultdict(list)
    for candidate in runs:
        r = dict(candidate)
        if r['eligible'] and (not r['structure_valid'] or r['all_hidden'] != (r['n_h1']==r['n_h2']==20)):
            raise ValueError('A-visible hidden structure differs from the final natural draws')
        r['nonfull'] = not r['all_hidden'] if r.get('all_hidden') is not None else None
        for k,flag in zip(INTERACTIONS, RECOVERED, strict=True):
            r[flag] = r[k]>.5 if finite(r.get(k)) else None
        index[r['name'],r['run_seed']] = r
        pools[r['name'],r['data_seed']].append(r)
    if len(index)!=len(runs):
        raise ValueError('Duplicate physical run')
    winners = [_winner(c,index) for c in choices]
    selected = {(w['name'],w['data_seed'],w['mode']):w for w in winners}
    if len(selected)!=len(winners):
        raise ValueError('Duplicate rule or data seed')
    sub = [_winner(c,index) for c in subsets]
    pool_rows, paired, overview, cost = [], [], [], []
    for name in d.ALL:
        block = [r for r in index.values() if r['name']==name]
        cost.append(_cost(name,block))
        for s in ((d.PILOT,) if pilot else d.CONFIRM):
            opts = {m:selected[name,s,m] for m in selection.MODES.values()}
            pool_rows.extend(_pool_rows(pools[name,s],opts,pilot))
            paired.extend(_paired(opts[a],opts[b]) for a,b in CONTRASTS)
        for mode in selection.MODES.values():
            rows = [w for w in winners if w['name']==name and w['mode']==mode]
            overview.append(_overview(block,rows,mode,pilot))
    return {'overview.csv':overview, 'choices.csv':winners, 'pools.csv':pool_rows, 'paired.csv':paired,
            'cost.csv':cost, 'subsets.csv.gz':sub, 'subset_summary.csv':[] if pilot else _summarize_subsets(sub)}


def summarize(out, runs, choices, meta, pilot=False):
    from .report import render
    root = Path(meta['root'])/'decisions'
    lock = read(root/'frozen.json')
    if (lock['revision']!=meta['revision'] or sha(root/'choices.json.gz')!=lock['choices_sha256']
            or sha(root/'subsets.json.gz')!=lock['subsets_sha256']):
        raise ValueError('Choice archives do not match this job')
    frozen = json.loads(gzip.decompress((root/'choices.json.gz').read_bytes()))
    subsets = json.loads(gzip.decompress((root/'subsets.json.gz').read_bytes()))
    if frozen!=choices or selection.decisions(runs,pilot)!=(choices,subsets):
        raise ValueError('A rankings or hidden masks changed after selection')
    tables = tabulate(runs,choices,subsets,pilot)
    out.mkdir(exist_ok=True,parents=True)
    counts = {f:_csv(out/f, rows, None if rows else ('name','data_seed','rule')) for f,rows in tables.items()}
    overview = tables['overview.csv']
    primary = [r for r in overview if r['mode']==selection.MAIN]
    history = sum(r['source']=='history' for r in runs)
    summary = dict(runs=len(runs),history_runs=history,new_runs=len(runs)-history,
                   numeric_failures=count(runs,'numeric_failure'),missing_pools=sum(r['missing_pools'] for r in primary),
                   missing_decisions=count(choices,'missing'),tables=counts,overview=overview,
                   **selection.counts(runs,choices,subsets,pilot))
    render(out,tables,summary,pilot)
    return summary
