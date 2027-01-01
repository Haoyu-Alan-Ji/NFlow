"""Post-lock estimands for all starts, the two transfer directions and the A-only pools."""
from collections import Counter
from ..depth_tuning.stats import finite, mean, pick
from ..gh500.analysis import INTERACTIONS
from .design import GROUPS

KEY = ('group', 'source_data_seed', 'target_data_seed', 'source_r', 'run_seed')
METRICS = ('r2', 'K', 'worst_int', *INTERACTIONS, 'n_x', 'n_h1', 'n_h2', 'fp', 'fn',
           'hidden_paths', 'hidden_sparsity', 'path_rate')
FLAGS = ('corrected', 'r70', 'r80', 'r90', 'k2', 'k3', 'joint', 'exact', 'both_5_6', 'both_7_8',
         'both_9_10', 'all_input', 'all_hidden', 'full_open', 'empty', 'any_hidden_zero',
         'no_route', 'b_near_constant', 'negative', 'numeric_failure')
PAIR_FIELDS = (*METRICS, *FLAGS, 'mse_a', 'scorable', 'failure_type', 'tau0', 'c375',
               'c375_se', 'effective375', 'inputs375', 'inputs375_high')


def selected(rows, **filters):
    return [r for r in rows if all(r.get(k) == v for k, v in filters.items())]


def reasons(rows):
    errors = Counter(r['failure_type'] for r in rows if not r['corrected'])
    return ' '.join(f'{k}={n}' for k, n in sorted(errors.items()))


def count(rows, key):
    return sum(bool(r.get(key)) for r in rows)


def aggregate(rows):
    out = dict(planned=len(rows), scorable=count(rows, 'scorable'),
               missing=len(rows)-count(rows, 'scorable'), failure_reasons=reasons(rows),
               structure_valid=count(rows, 'structure_valid'))
    for key in FLAGS:
        out[key] = count(rows, key)
    for key in METRICS:
        values = [r.get(key) for r in rows if finite(r.get(key))]
        out[key+'_n'], out[key+'_mean'] = len(values), mean(values)
    for i in range(4):
        out[f'K_eq_{i}'] = len(selected(rows, K=i))
    for label in ('5_6', '7_8', '9_10'):
        scores = [r.get('r2_int_'+label) for r in selected(rows, **{'both_'+label: True})]
        out['both_scored_'+label] = sum(map(finite, scores))
        out['both_recovered_'+label] = sum(finite(v) and v > .5 for v in scores)
    return out


def overview(runs, choices):
    """Count hits anywhere and hits actually chosen. Empty pools remain in the denominator."""
    pools = {c['pool_id']: c for c in choices}
    if len(pools) != len(choices) or {r['pool_id'] for r in runs if r['pool_id']} != set(pools):
        raise ValueError('Conflicting pool labels or missing decision')
    for pool, choice in pools.items():
        rows = selected(runs, pool_id=pool)
        picked = selected(rows, selected=True)
        if (len(picked) != int(not choice['missing']) or
                (picked and picked[0]['run_seed'] != choice['run_seed'])):
            raise ValueError('A-locked model changed during scoring')
    result = []
    for group in ('L1', 'H2', *GROUPS):
        block = selected(runs, group=group)
        if not block:
            continue
        row = dict(group=group, **aggregate(block))
        locked = selected(block, selected=True)
        row.update(pools=sum(c['group'] == group for c in choices),
                   chosen=len(locked), chosen_scorable=count(locked, 'scorable'),
                   chosen_r2=mean(r.get('r2') for r in locked))
        for field in ('joint', 'corrected', 'k2', 'k3', 'r90'):
            row['any_'+field] = len({r['pool_id'] for r in block if r['pool_id'] and r.get(field)})
            row['chosen_'+field] = count(locked, field)
        result.append(row)
    return result


def difference(a, b):
    return a-b if finite(a) and finite(b) else None


def direction(x):
    return 'missing' if not finite(x) else 'positive' if x > 0 else 'negative' if x < 0 else 'zero'


def pair(runs, reference, pilot=False):
    """Retain unmatched rows for inspection. A reference may be used on four target datasets."""
    past = {(r['recipe'], r['source_data_seed'], r['source_r']): r for r in reference}
    if len(past) != len(reference) or len({tuple(r[k] for k in KEY) for r in runs}) != len(runs):
        raise ValueError('Duplicated reference or endpoint')
    out = []
    for new in runs:
        ref = past.get((new['recipe'], new['source_data_seed'], new['source_r']), {})
        if not pilot and ref.get('run_seed') != new['run_seed']:
            raise ValueError('Missing or renumbered source stream')
        ok = bool(ref and new['paired'])
        p = dict(pick(new, KEY), paired=ok, issue=new.get('prefix_issue', ''),
                 original_c_direction=direction(ref.get('c375')),
                 abs_tau0=abs(ref['tau0']) if finite(ref.get('tau0')) else None)
        for field in PAIR_FIELDS:
            a, b = ref.get(field), new.get(field)
            p['ref_'+field], p['new_'+field] = a, b
            if field == 'numeric_failure':
                a, b = bool(a), bool(b)
            if field not in ('failure_type', 'scorable'):
                p['delta_'+field] = difference(b, a) if ok else None
        p['transition'] = (str(int(ref['corrected']))+'→'+str(int(new['corrected']))) if ok else ''
        if new['group'] == '1':
            sign = direction(ref.get('tau0'))
            p.update(original_sign=sign, oriented=ok and sign in ('positive', 'negative'))
            if p['oriented']:
                if new.get('tau0') != -ref['tau0']:
                    raise ValueError('Initial threshold sign reversal changed its magnitude')
                pos, neg = (ref, new) if sign == 'positive' else (new, ref)
                for field in ('corrected', 'r2', 'c375', 'inputs375', 'K', 'joint'):
                    a, b = pos.get(field), neg.get(field)
                    p['pos_'+field], p['neg_'+field], p['pos_minus_neg_'+field] = a, b, difference(a, b)
                p['sign_transition'] = f"{int(neg['corrected'])}→{int(pos['corrected'])}"
        out.append(p)
    return out


def transitions(rows, sign=False):
    data = [p for p in rows if p.get('oriented' if sign else 'paired')]
    key = 'sign_transition' if sign else 'transition'
    out = dict(planned=len(rows), paired=len(data), unmatched=len(rows)-len(data))
    for name, label in (('gain', '0→1'), ('loss', '1→0'), ('both', '1→1'), ('neither', '0→0')):
        out[name] = sum(p[key] == label for p in data)
    out['net'] = out['gain']-out['loss']
    out['effect'] = out['net']/len(data) if data else None
    for field in (('r2', 'c375', 'inputs375', 'K', 'joint') if sign else
                  (*METRICS, *FLAGS, 'c375', 'effective375', 'inputs375')):
        name = ('pos_minus_neg_' if sign else 'delta_')+field
        diffs = [p[name] for p in data if finite(p.get(name))]
        out[name+'_n'], out[name+'_mean'] = len(diffs), mean(diffs)
    return out


def paired_summary(pairs):
    """Prespecify strata. Continuous changes use complete pairs, including negative R²."""
    result = []
    for group in GROUPS:
        rows = selected(pairs, group=group)
        strata = [('all', 'all', rows)]
        fields = ['source_data_seed' if group == '3A' else 'target_data_seed']
        fields += {'2A': ['original_c_direction'], '3B': ['run_seed']}.get(group, [])
        for key in fields:
            for value in sorted({p[key] for p in rows}):
                strata.append((key, value, selected(rows, **{key: value})))
        for field, value, block in strata:
            for subset in ('all', 'both_success'):
                sample = block if subset == 'all' else selected(block, transition='1→1')
                result.append(dict(group=group, stratum=field, value=value, subset=subset,
                                   **transitions(sample)))
            if group == '1':
                result.append(dict(group=group, stratum=field, value=value, subset='positive_vs_negative',
                                   **transitions(block, sign=True)))
    return result
