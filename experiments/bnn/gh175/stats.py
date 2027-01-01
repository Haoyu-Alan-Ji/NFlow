"""Balanced, paired GH175 contrasts. All winners have already been chosen using A."""
from math import isclose
from ..depth_tuning.stats import finite, pick
from ..gh425 import stats as single
from ..gh425.stats import ID, diff, count, avg, SCORES, OUTCOME
from . import design as d

INIT = (('L1','A5'),('B2','X1'),('B3','X2'),('C5','X3'),('X4','X6'),('X5','X7'))
GATE = (('L1','C5'),('A5','X3'),('B2','X4'),('B3','X5'),('X1','X6'),('X2','X7'))
SCALES = (('L1','B2','B3'),('A5','X1','X2'),('C5','X4','X5'),('X3','X6','X7'))
RATE = tuple((trio[i],trio[j]) for trio in SCALES for i,j in ((0,1),(0,2),(1,2)))
CONTRASTS = INIT + RATE + GATE + tuple(('L1',n) for n in d.NEW)
# (D-C) - (B-A) at the same dataset. Names specify the conditioning factors.
EFFECTS = (
    ('init_x_gate_ratio15', 'L1','C5','A5','X3'),
    ('init_x_gate_ratio10', 'B2','X4','X1','X6'),
    ('init_x_gate_ratio12', 'B3','X5','X2','X7'),
    ('init_x_ratio10_b0', 'L1','B2','A5','X1'),
    ('init_x_ratio12_b0', 'L1','B3','A5','X2'),
    ('init_x_ratio10_b05', 'C5','X4','X3','X6'),
    ('init_x_ratio12_b05', 'C5','X5','X3','X7'))
A_FIELDS = ('mse_a','mse_a_constant','a_r2','q_a')
POOL = ('corrected','k2','k3','joint','r80','r90')
METRICS = (*SCORES,*A_FIELDS)
DIAGNOSTICS = ('nonpositive','incomplete','b_near_constant','all_input','all_hidden','full_open',
               'empty','any_hidden_zero','no_route','unknown','numeric_failure')


def complete(rows,k):
    return avg(rows,k) if len(rows)==len(d.CONFIRM) and all(finite(x.get(k)) for x in rows) else None


def _winners(runs,choices):
    """Use the original locked row including all A diagnostics. Retain empty pools."""
    pools={}
    for r in runs:
        pools.setdefault(r['pool_id'],[]).append(r)
    selected=single.locks(runs,choices)
    for row in selected:
        pool=pools[row['pool_id']]
        win=next((r for r in pool if r['selected']),{})
        if row['missing']!=(not win):
            raise ValueError('Wrong empty-pool status')
        row.update(pick(win,(*A_FIELDS,'prediction_path','rank_a','structure_valid','nonpositive','incomplete')))
        row['pool_success']=count(pool,'corrected')
        row['pool_success_rate']=row['pool_success']/len(pool)
        row['pool_unknown']=count(pool,'unknown')
        row['pool_scorable']=count(pool,'scorable')
        row['pool_interactions_n']=sum(finite(x.get('K')) for x in pool)
        for f in POOL:
            row['pool_any_'+f]=any(r.get(f) for r in pool)
    return selected


def _overview(name,block,winners,base):
    row=single.overview(block,winners)
    row['source']={'L1':'GH500','C5':'GH103 2B'}.get(name,'GH425' if name in d.HISTORY else 'GH175')
    for f in A_FIELDS:
        row[f+'_mean']=avg(block,f)
        row['chosen_'+f+'_mean']=complete(winners,f)
        row['chosen_'+f+'_n']=sum(finite(r.get(f)) for r in winners)
    row.update(success_k=avg([r for r in block if r['corrected']],'K'),
               nonpositive=count(block,'nonpositive'),incomplete=count(block,'incomplete'),
               available_mse_a_mean=avg(winners,'mse_a'),
               per_data_success='/'.join(str(w['pool_success']) for w in winners))
    for w in winners:
        row['success_'+str(w['data_seed'])]=w['pool_success']
    row['delta_r2']=diff(row['chosen_r2_mean'],row['chosen_r2_mean'] if name=='L1'
                         else base.get('chosen_r2_mean'))
    return row


def _pair(a,b):
    if any(a[k]!=b[k] for k in ('data_seed','run_seed','r')):
        raise ValueError('Unpaired start')
    row=single.pair(a,b)
    row['missing_pair']=bool(a.get('unknown') or b.get('unknown')
                             or not a['scorable'] or not b['scorable'])
    if row['missing_pair']:
        row.update(both=False,gained=False,lost=False,neither=False)
    for k in A_FIELDS:
        row[k],row['old_'+k]=b.get(k),a.get(k)
        row['delta_'+k]=diff(b.get(k),a.get(k))
    row['old_prediction_path']=a.get('prediction_path')
    row['prediction_path']=b.get('prediction_path')
    return row


def _change(earlier,later,index):
    """Compare winners and both counterfactual start indices within the same dataset."""
    a,b=earlier['name'],later['name']
    seed=later['data_seed']
    if seed!=earlier['data_seed']:
        raise ValueError('Unpaired pools')
    same=index.get((b,seed,earlier['r']),{})
    reverse=index.get((a,seed,later['r']),{})
    row=dict(later,baseline=a,switched=(later['r']!=earlier['r'])
             if not (earlier['missing'] or later['missing']) else None)
    for k in ('r','run_seed','missing','prediction_path',*OUTCOME,*A_FIELDS):
        row['old_'+k]=earlier.get(k)
        row['new_at_old_'+k]=same.get(k)
        row['old_at_new_'+k]=reverse.get(k)
    for k in ('pool_success','pool_success_rate','pool_unknown'):
        row['old_'+k]=earlier[k]
        row['delta_'+k]=later[k]-earlier[k]
    for k in METRICS:
        total=row['delta_'+k]=diff(later.get(k),earlier.get(k))
        fixed=row['fixed_'+k]=diff(same.get(k),earlier.get(k))
        switch=row['switch_'+k]=diff(later.get(k),same.get(k))
        row['new_id_delta_'+k]=diff(later.get(k),reverse.get(k))
        if finite(total) and finite(fixed) and finite(switch) and not isclose(total,fixed+switch,abs_tol=1e-11):
            raise ValueError('Fixed-start and switching terms do not add up')
    row['contribution']=row['delta_r2']/len(d.CONFIRM) if finite(row['delta_r2']) else None
    return row


def _contrast(matched,by_data,seed=None):
    row=single.paired_summary(matched,seed)
    row.update(missing_pair=count(matched,'missing_pair'),switched=count(by_data,'switched'),
               chosen_n=sum(finite(w.get('delta_r2')) for w in by_data))
    if sum(row[k] for k in ('gained','lost','both','neither','missing_pair'))!=len(matched):
        raise ValueError('Pair denominators do not add up')
    for k in METRICS:
        for prefix in ('delta_','fixed_','switch_','new_id_delta_'):
            key=prefix+k
            row['chosen_'+key]=by_data[0][key] if seed is not None else complete(by_data,key)
    return row


def factorial(winners):
    """Per-dataset effects and equal-weight development-set means for signal and success."""
    index={(r['name'],r['data_seed']):r for r in winners}
    result=[]
    for label,a,b,c,e in EFFECTS:
        template=dict(effect=label,raw_start=a,raw_end=b,a5_start=c,a5_end=e)
        block=[]
        for seed in d.CONFIRM:
            cells=[index[n,seed] for n in (a,b,c,e)]
            row=dict(template,data_seed=seed)
            for k in ('r2','pool_success_rate'):
                x,y,z,w=(v.get(k) for v in cells)
                raw=row['raw_delta_'+k]=diff(y,x)
                moved=row['a5_delta_'+k]=diff(w,z)
                row['did_'+k]=diff(moved,raw)
            block.append(row)
        overall=dict(template,data_seed=None)
        for k in ('r2','pool_success_rate'):
            for prefix in ('raw_delta_','a5_delta_','did_'):
                overall[prefix+k]=complete(block,prefix+k)
            overall['n_'+k]=sum(finite(v['did_'+k]) for v in block)
        result.extend([overall,*block])
    return result


def cohorts(runs,index):
    """Follow fixed L1 and A5 identities. Never use these labels in model selection."""
    result=[]
    for r in runs:
        ident=r['data_seed'],r['r']
        base=index['L1',*ident]
        a5=index['A5',*ident]
        group='original' if base['corrected'] else 'rescued' if a5['corrected'] else 'remaining'
        row=pick(r,(*ID,'corrected','selected','rank_a','mse_a','r2','K','k2','k3','joint',
                    'fp','fn','hidden_paths','failure_type','prediction_path'))
        row['cohort_history']=group
        for tag,original in (('L1',base),('A5',a5)):
            for k in ('corrected','r2','K','selected'):
                row[tag+'_'+k]=original.get(k)
            for k in ('r2','K'):
                row['delta_'+tag+'_'+k]=diff(r.get(k),original.get(k))
        result.append(row)
    return result


def tabulate(runs,choices,pilot=False,historical=False):
    """Compute every contrast after locking. No rows are dropped for poor performance."""
    winners=_winners(runs,choices)
    names=d.NEW if pilot else d.HISTORY if historical else d.ALL
    seeds=(d.PILOT,) if pilot else d.CONFIRM
    index={(r['name'],r['data_seed'],r['r']):r for r in runs}
    win={(r['name'],r['data_seed']):r for r in winners}
    expected={(n,s,r) for n in names for s in seeds for r in ((0,) if pilot else d.starts(s))}
    if (len(index)!=len(runs) or set(index)!=expected or len(win)!=len(winners)
            or set(win)!={(n,s) for n in names for s in seeds}):
        raise ValueError('Incomplete candidate grid or duplicate pool')
    overview,failures,matched,details,contrasts=[],[],[],[],[]
    for name in names:
        block=[r for r in runs if r['name']==name]
        won=[win[name,s] for s in seeds]
        overview.append(_overview(name,block,won,overview[0] if overview else {}))
        for subset,rows in (('all',block),('chosen',won)):
            failures.append(dict(name=name,subset=subset,planned=len(rows),missing=count(rows,'missing'),
                                 unscorable=len(rows)-count(rows,'scorable'),failed=len(rows)-count(rows,'corrected'),
                                 **{k:count(rows,k) for k in DIAGNOSTICS}))
    if not pilot:
        by_name={r['name']:r for r in overview}
        for a,b in CONTRASTS:
            if historical and (a not in names or b not in names):
                continue
            pairs,changes=[],[]
            for s in seeds:
                block=[_pair(index[a,s,r],index[b,s,r]) for r in d.starts(s)]
                change=_change(win[a,s],win[b,s],index)
                pairs.extend(block)
                changes.append(change)
                contrasts.append(_contrast(block,[change],s))
            overall=_contrast(pairs,changes)
            if overall['chosen_delta_r2'] is not None:
                observed=diff(by_name[b]['chosen_r2_mean'],by_name[a]['chosen_r2_mean'])
                if (not isclose(observed,overall['chosen_delta_r2'],abs_tol=1e-12)
                        or not isclose(observed,sum(r['contribution'] for r in changes),abs_tol=1e-12)):
                    raise ValueError('Unbalanced contribution')
            matched.extend(pairs)
            details.extend(changes)
            contrasts.append(overall)
    return {'overview.csv':overview, 'choices.csv':winners,'by_data.csv':details,
            'paired.csv':matched,'paired_summary.csv':contrasts,'failures.csv':failures,
            'factorial.csv':[] if pilot or historical else factorial(winners),
            'cohorts.csv':[] if pilot else cohorts(runs,index)}
