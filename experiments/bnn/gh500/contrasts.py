"""GH-only contrasts, comparing original starts or the two independent A winners."""
import statistics

from ..depth_tuning.stats import finite, mean, pick
from ..u_init.stats import PAIRS
from . import design as d

# Include C as a reference for every new setting, and all fixed-width comparisons.
DIRECT = (
    ('L1','B-GH'), ('C-GH','L2'), ('L2','B-GH'), ('C-GH','L1'),
    ('L3','C-GH'), ('L4','C-GH'), ('L2','L4'), ('L3','L4'), ('L3','L2'),
    ('W1','L1'), ('W2','C-GH'), ('W2','W1'), ('W2','L1'), ('W1','C-GH'),
    ('D1','L1'), ('D2','W2'), ('D1','C-GH'), ('D2','C-GH'),
    ('H1','C-GH'), ('H2','C-GH'), ('H2','H1'),
    ('L1','C-GH'), ('L2','C-GH'), ('B-GH','C-GH'))
DID = ('C-GH','L2','L1','B-GH')
FIELDS = ('corrected','r70','r80','r90','k1','k2','k3','joint','K','r2','r2_int','worst_int',
          *('r2_int_'+k for k in PAIRS),'c_h','r2_minus_c_h','g3','g5','fp','fn','exact','recall6',
          'n_x','n_h1','n_h2','n_h3','retained_hidden','all_input','all_hidden','full_open',
          'edges_pruned_mean','hidden_paths','path_sparsity_pct','path_rate',
          'warm_clip','pre_input','post_input','jump_input','post_full_input','switch_K','warm_K',
          'late_train','late_a','train_s','attempt_s','peak_rss_mb')
LOWER = {'fp','fn','all_input','all_hidden','full_open','hidden_paths','edges_pruned_mean',
         'train_s','attempt_s','peak_rss_mb'}
DIRECTED = LOWER | {'corrected','r70','r80','r90','k1','k2','k3','joint','K','r2','r2_int',
                    'worst_int','c_h','g3','g5','exact','recall6','path_sparsity_pct','path_rate'}


def _differences(units,tag,recipes,seed):
    blocks = [units[tag['activation']+'-'+c,seed,tag['mode']] for c in recipes]
    sets = list(zip(*blocks,strict=True))
    if tag['mode']=='single' and any(len({r['run_seed'] for r in block})!=1 for block in sets):
        raise ValueError('Different original starts paired')
    row = dict(tag,data_seed=seed,planned_n=len(sets))
    if tag['mode']=='gh5':
        for label,entry in zip(('left','right','left_ref','right_ref'),sets[0]):
            row[label+'_run_seed'] = entry.get('run_seed')
    both = [block for block in sets if all(r['corrected'] for r in block)]
    row['common_n'] = len(both)
    if len(recipes)==2:
        row['gained_n'] = sum(a['corrected'] and not b['corrected'] for a,b in sets)
        row['lost_n'] = sum(b['corrected'] and not a['corrected'] for a,b in sets)
    for prefix,block in (('delta_',sets),('common_delta_',both)):
        for k in FIELDS:
            if prefix=='common_delta_' and k not in ('r2','r2_int','c_h','K','hidden_paths','fp','fn'):
                continue
            values = [sum(sign*r[k] for r,sign in zip(items,(1,-1,-1,1)))
                      for items in block if all(finite(r.get(k)) for r in items)]
            row[prefix+k] = mean(values)
            row[prefix+k+'_n_obs'] = len(values)
    return row


def paired(units,seeds):
    pairs,detail = [],[]
    for recipes in (*DIRECT,DID):
        if any(('S-'+r,seeds[0],'single') not in units for r in recipes):
            continue
        name = recipes[0]+' - '+recipes[1] if len(recipes)==2 else '(C-GH - L2) - (L1 - B-GH)'
        for a in d.ACTIVATIONS:
            for mode in ('single','gh5'):
                tag = dict(activation=a,mode=mode,contrast=name,left=recipes[0],right=recipes[1],
                           left_ref=recipes[2] if len(recipes)>2 else '',right_ref=recipes[3] if len(recipes)>2 else '')
                rows = [_differences(units,tag,recipes,s) for s in seeds]
                detail += rows
                rec = dict(tag,data_n=len(seeds))
                for key in rows[0]:
                    if key.endswith(('_n','_n_obs')):
                        rec[key] = sum(r[key] for r in rows)
                    elif key.startswith(('delta_','common_delta_')):
                        vals = [r[key] for r in rows if finite(r[key])]
                        rec[key] = mean(vals)
                        rec[key+'_data_n'] = len(vals)
                        rec['except9320_'+key] = mean(r[key] for r in rows if r['data_seed']!=9320)
                        if key.startswith('delta_'):
                            field = key[6:]
                            rec[field+'_median'] = statistics.median(vals) if vals else None
                            if field in DIRECTED:
                                lower = field in LOWER
                                rec[field+'_improved_n'] = sum(v<0 if lower else v>0 for v in vals)
                                rec[field+'_worst'] = (max if lower else min)(vals,default=None)
                pairs.append(rec)
    return pairs,detail


def alignment(runs):
    """Sign is SiLU minus exact GELU throughout, without sorting on K or prediction quality."""
    key = lambda r:(r['recipe'],r['data_seed'],r['r'])
    gelu = {key(r):r for r in runs if r['activation']=='G'}
    for s in runs:
        if s['activation']!='S':
            continue
        g = gelu.pop(key(s))
        fields = ('K','r2','c_h','r2_int',*('r2_int_'+k for k in PAIRS))
        row = dict(pick(s,('recipe','data_seed','r','run_seed')),both_success=s['corrected'] and g['corrected'])
        for k in fields:
            x,y = s.get(k),g.get(k)
            row.update({'S_'+k:x,'G_'+k:y,'delta_'+k:x-y if finite(x) and finite(y) else None})
        if finite(row['delta_K']) and finite(row['delta_r2']):
            predicted = .11721*sum(row['delta_r2_int_'+k] for k in PAIRS)
            effect = row['delta_r2']
            row.update(expected=predicted,residual=effect-predicted,opposite=predicted*effect<0,
                       additional_pair_r2=(row['delta_K']*effect if abs(row['delta_K'])==1 else None))
        yield row
    if gelu:
        raise ValueError('Incomplete activation pairs')
