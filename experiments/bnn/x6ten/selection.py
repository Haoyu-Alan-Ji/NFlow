"""Freeze choices from noisy A and the two observable hidden-layer PIP masks."""
from collections import defaultdict
import gzip
from itertools import combinations
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..gh175 import selection as prior
from . import RUN, PRIOR, PRIOR_REV, design as d
from .protocol import folder, data_dir, read, write, sha, encode, ident

MODES = {(5, 'ordinary'): 'five_plain', (5, 'tolerance'): 'five_sparse',
         (10, 'ordinary'): 'ten_plain', (10, 'tolerance'): 'ten_sparse',
         (10, 'majority'): 'ten_majority'}
MAIN = 'ten_sparse'
KEYS = (*prior.KEYS, 'fixed5')


def hidden_full(gates, p):
    """A node at PIP exactly 0.5 is not selected."""
    if gates.dtype != np.bool_ or gates.shape != (500, p+40):
        raise ValueError('Expected 500 draws of input and hidden events')
    return bool((gates[:, p:].sum(axis=0) > 250).all())


def validation(root, t):
    from .history import resolve
    src, raw, _ = resolve(root, t)
    path = folder(src, raw)
    f = read(path/'done.json')
    cfg = t['config']
    with np.load(data_dir(src, raw)/'validation.npz', allow_pickle=False) as val, \
            np.load(path/'a.npz', allow_pickle=False) as z:
        row = prior.candidate(t, f['steps'], f['numeric_failure'], val['a'], z['pred'],
                              float(val['train_mean']))
    full = None
    if not f['numeric_failure'] and f['steps'] == t['endpoint']:
        # np.load opens the archive lazily. Only final gates are materialized here.
        with np.load(path/'arrays.npz', allow_pickle=False) as z:
            full = hidden_full(z['gates'], cfg['p'])
    return {**row, **{k: cfg[k] for k in ('init_rule','offset','base_lr','made_lr','ratio','cutoff','p','omega')},
            'paired': f.get('paired', True), 'prefix_issue': f.get('prefix_issue', ''),
            'prediction_path': t['source_run']+'/'+('pilot/' if t['cohort']=='pilot' else '')+'fits/'+d.key(raw),
            'tau0_original': d.original_m(t['run_seed'], cfg['p']), 'tau0': f['tau0'],
            'all_hidden': full, 'fixed5': t['fixed5']}


def _ranking(pool):
    valid = [c for c in pool if c['eligible']]
    if any(not isinstance(c['all_hidden'], (bool, np.bool_)) for c in valid):
        raise ValueError('Missing natural hidden-layer events')
    return sorted(valid, key=lambda c: (c['mse_a'], c['r']))


def decide(pool, budget, rule):
    """Each call uses the specified pool's own minimum, tie ordering and valid denominator."""
    valid = _ranking(pool)
    first = valid[0] if valid else {}
    limit = first['mse_a']*1.10 if valid else None
    sparse = [(i, c) for i, c in enumerate(valid, 1) if not c['all_hidden']]
    available = [(i, c) for i, c in sparse if c['mse_a'] <= limit]
    pos, alt = sparse[0] if sparse else (None, {})
    majority = 2*len(sparse) > len(valid)
    rank, winner = (1, first) if valid else (None, {})
    if not valid:
        reason = 'empty'
    elif not first['all_hidden']:
        reason = 'already_nonfull'
    elif not sparse:
        reason = 'no_nonfull'
    elif not available:
        reason = 'outside_tolerance'
    elif rule == 'ordinary':
        reason = 'ordinary_first'
    elif rule == 'majority' and not majority:
        reason = 'no_strict_majority'
    else:
        rank, winner = available[0]
        reason = 'switched'
    ratio = alt['mse_a']/first['mse_a'] if sparse and first['mse_a'] else None
    row = {k: pool[0][k] for k in ('name','scenario','config_id','group','pool_id','data_seed',
                                      'activation','gate','recipe','source_data_seed','target_data_seed')}
    row.update({k: winner.get(k) for k in ('r','run_seed','source_r','source_run','source_revision',
                                           'physical_id','mse_a','all_hidden')})
    return dict(row, budget=budget, rule=rule, mode=MODES[budget, rule], pool_size=len(pool),
                n_valid=len(valid), missing=not valid, rank_a=rank, reason=reason,
                switched=reason=='switched', first_run_seed=first.get('run_seed'),
                first_all_hidden=first.get('all_hidden'), mse_min=first.get('mse_a'), limit=limit,
                n_nonfull=len(sparse), n_nonfull_within=len(available), nonfull_majority=majority,
                first_nonfull_rank=pos, first_nonfull_run_seed=alt.get('run_seed'),
                first_nonfull_mse=alt.get('mse_a'), first_nonfull_ratio=ratio,
                first_nonfull_relative_loss=ratio-1 if ratio is not None else None)


def decisions(rows, pilot=False):
    """Return main decisions and all paired subset choices before B becomes available."""
    pools = defaultdict(list)
    for c in rows:
        pools[c['name'], c['data_seed']].append(c)
    choices, subsets = [], []
    for name in d.ALL:
        for s in ((d.PILOT,) if pilot else d.CONFIRM):
            ten = sorted(pools.pop((name, s)), key=lambda c:c['r'])
            five = ten if pilot else [c for c in ten if c['fixed5']]
            if ([c['r'] for c in ten] != ([0] if pilot else list(range(10))) or
                    not pilot and tuple(c['r'] for c in five) != tuple(d.starts(s))):
                raise ValueError('Incomplete ten-start or fixed-five pool')
            for budget, rule in MODES:
                choices.append(decide(five if budget==5 else ten, budget, rule))
            for block in combinations(ten, 5):
                subset = ''.join(str(c['r']) for c in block)
                for rule in ('ordinary', 'tolerance'):
                    choice = decide(block, 5, rule)
                    subsets.append(dict(subset=subset, **{k: choice[k] for k in
                        ('name','data_seed','rule','r','run_seed','mse_a','missing','rank_a','all_hidden',
                         'switched','reason','n_valid','mse_min','limit','n_nonfull','n_nonfull_within')}))
    if pools or (len(choices),len(subsets)) != ((20,0) if pilot else (100,10080)):
        raise ValueError('Wrong decision coverage')
    return choices, subsets


def _prepare(candidates, revision, pilot):
    expected = d.pilots() if pilot else d.candidates()
    got = {(c['name'],c['data_seed'],c['r']):c for c in candidates}
    if len(got) != len(candidates) or len(got) != len(expected):
        raise ValueError('Missing or duplicated candidate')
    rows = []
    pools = defaultdict(list)
    for t in expected:
        c = got.get((t['name'],t['data_seed'],t['r']))
        if not c or any(c[k]!=t[k] for k in KEYS) or t['source_run'] not in (RUN,PRIOR):
            raise ValueError('Mismatched candidate')
        if c['eligible'] != (c['steps']==t['endpoint'] and not c['numeric_failure']
                            and c['mse_a'] is not None and isfinite(c['mse_a']) and c['mse_a']>=0):
            raise ValueError('Inconsistent eligibility')
        past = t['source_run']==PRIOR
        row = dict(c, source='history' if past else 'new', source_revision=PRIOR_REV if past else revision)
        rows.append(row)
        pools[t['pool_id']].append(row)
    choices, subsets = decisions(rows, pilot)
    winners = {(c['pool_id'],c['mode']):c['r'] for c in choices}
    for pool in pools.values():
        valid = _ranking(pool)
        ranks = {c['r']: i for i,c in enumerate(valid,1)}
        for c in pool:
            c.update(rank_a=ranks.get(c['r']), exclude_reason=c.get('a_error',''),
                     delta_mse=c['mse_a']-valid[0]['mse_a'] if c['eligible'] else None)
            for mode in MODES.values():
                c['selected_'+mode] = c['r']==winners[c['pool_id'],mode]
            c['selected'] = c['selected_'+MAIN]
    return rows, choices, subsets


def choose(candidates, revision, pilot=False):
    rows, choices, _ = _prepare(candidates, revision, pilot)
    return rows, choices


def _seal(path, obj, check):
    packed = gzip.compress(encode(obj), compresslevel=4, mtime=0)
    if not check and not path.exists():
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            stream.write(packed)
        try:
            os.link(stream.name, path)
        finally:
            Path(stream.name).unlink()
    if path.read_bytes() != packed:
        raise ValueError('A choices changed '+path.name)
    return sha(path)


def counts(rows, choices, subsets, pilot):
    return dict(groups=len(choices)//5, decisions=len(choices), candidates=len(rows),
                history_decisions=0 if pilot else 5, new_decisions=len(choices)-(0 if pilot else 5),
                subsets=len(subsets)//2, subset_decisions=len(subsets))


def lock(root, pairs, revision, pilot=False, check=False):
    rows, choices, subsets = _prepare(pairs, revision, pilot)
    dest = root/'decisions'
    if not check:
        dest.mkdir(parents=True, exist_ok=True)
    rec = dict(revision=revision, a_sha256=ident(rows), missing=sum(c['missing'] for c in choices),
               choices_sha256=_seal(dest/'choices.json.gz', choices, check),
               subsets_sha256=_seal(dest/'subsets.json.gz', subsets, check),
               **counts(rows, choices, subsets, pilot))
    if check:
        if read(dest/'frozen.json') != rec:
            raise ValueError('A lock mismatch')
    else:
        write(dest/'frozen.json', rec, True)
    return rows, choices
