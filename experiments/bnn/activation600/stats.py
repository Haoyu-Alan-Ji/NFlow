"""Pool-level reporting. Average within each dataset before comparing independent datasets."""
from statistics import median

from ..depth_tuning.stats import finite, groups, mean, pick, total
from ..u_init.stats import PAIRS
from . import design

NAMES = tuple(a+'-'+c for a in design.ACTIVATIONS for c in design.RECIPES)
RUN = ('name','activation','recipe')
POOL = (*RUN,'data_seed')
MODES = ('single','first5','best10','sparse10')
EXTRA = ('gx_single','gh_single','gx5','gh5')
GATES = ('G0','GX','GH')
FAILURES = ('numeric','unscorable','missing_structure','near_constant','full_open','no_route',
            'connected_nonpositive','success','missing_decision')
OUTCOMES = ('r2','c_h','r2_int',*(f'r2_int_{k}' for k in PAIRS),'g3','g5','relative3','relative5',
            'tp','fp','fn','tpr','fpr','fdp','exact','recall4','recall6','any_pair',
            *(f'both_{k}' for k in PAIRS),'n_x','n_h1','n_h2','keep_h1','keep_h2','hidden_density',
            'hidden_paths','path_sparsity_pct','path_rate','mse_a','train_mse','gap')
FLAGS = ('b_near_constant','full_open','all_input','all_hidden','only_input','only_hidden',
         'any_hidden_zero','all_hidden_zero','no_route','path_lt10','weak_positive','no_route_at_all_probes')
COST = ('train_s','diag_s','score_s','fit_wall_s','wall_s','attempt_s','replay_s','replay_attempt_s')
CONTRAST = ('corrected','success',*OUTCOMES,'no_route','b_near_constant','all_input','attempt_s')
LOWER = {'fp','fn','fpr','fdp','n_h1','n_h2','keep_h1','keep_h2','hidden_density','hidden_paths',
         'no_route','b_near_constant','all_input','mse_a','train_mse','attempt_s'}
STAGES = ('kept_positive','lost_positive','late_positive','not_positive')


def _eligible_pool(runs,mode):
    if mode=='first5':
        return [r for r in runs if r['r']<5]
    if mode in EXTRA:
        return [r for r in runs if r['gate']==mode[:2].upper()]
    return runs


def _selection(runs, choices, rows, pilot):
    """Resolve identifiers only; B accuracy and structure never change a decision."""
    blocks = groups(runs,'name','data_seed')
    decision = {(r['name'],r['data_seed'],r['mode']):r for r in choices}
    matches = {}
    winners, candidates, units = [], [], {}
    if len(blocks)!=(12 if pilot else 60) or len(decision)!=len(choices):
        raise ValueError('Missing or duplicated pool')
    for (name,seed), block in blocks.items():
        modes = MODES if name.endswith('-A') else MODES+EXTRA
        mapping = {r['r']: r for r in block}
        size = (1 if name.endswith('-A') else 2) if pilot else 10
        if sorted(mapping)!=list(range(size)) or len(block)!=size:
            raise ValueError('Wrong number of starts per pool')
        for mode in modes:
            pool = _eligible_pool(block,mode)
            if not pool:
                raise ValueError('Empty planned pool')
            if mode.endswith('single'):
                units[name,mode,seed] = pool
                continue
            lock = decision.pop((name,seed,mode))
            w = mapping.get(lock['r'])
            if lock['r'] is not None and (not w or not any(r['r']==lock['r'] for r in pool)
                    or any(lock[k]!=w[k] for k in ('run_seed','gate','mse_a','config_id'))):
                raise ValueError('Choice does not identify one eligible start')
            one = dict(w or dict(success=False,corrected=False,unknown=True,
                                 failure_type='missing_decision',reclassified=False))
            one.update(lock)
            one['missing'] = w is None
            for field in ('success','corrected'):
                present = any(r[field] for r in pool)
                one['any_'+field] = present
                one['missed_'+field] = bool(present and not one[field] and not one['unknown'])
                one['unknown_with_'+field] = bool(present and one['unknown'])
                if one[field] and not present:
                    raise ValueError('Selection coverage mismatch')
            matches[name,seed,mode] = one['r']
            units[name,mode,seed] = [one]
            winners.append(one)
    if decision:
        raise ValueError('Extra decisions outside this study')
    for c in rows:
        candidate = dict(c)
        for mode in ('first5','best10','sparse10','gx5','gh5'):
            k = (c['name'],c['data_seed'],mode)
            candidate[mode] = matches[k]==c['r'] if k in matches else None
        candidates.append(candidate)
    return units,winners,candidates


def _metric(out,field,values):
    vals = [v for v in values if finite(v)]
    out[field] = mean(vals)
    out[field+'_n_obs'] = len(vals)


def _collapse(out,by_data):
    for key in by_data[0]:
        if key.endswith('_n_obs'):
            field = key[:-6]
            out[key] = sum(r[key] for r in by_data)
            out[field] = mean(r[field] for r in by_data)
            out[field+'_data_n'] = sum(finite(r[field]) for r in by_data)
        elif key.endswith('_n'):
            out[key] = sum(r[key] for r in by_data)
    return out


def _cell(block,mode):
    tag = pick(block[0],POOL)
    out = dict(tag,mode=mode,planned_n=len(block))
    for k in ('success','corrected','unknown','reclassified','missing','fallback','missed_success',
              'missed_corrected','unknown_with_success','unknown_with_corrected'):
        out[k+'_n'] = sum(bool(r.get(k)) for r in block)
    for k in ('success','corrected'):
        out['any_'+k+'_n'] = int(any(r.get('any_'+k,r[k]) for r in block))
        out[k+'_rate'] = out[k+'_n']/len(block)
        if not mode.endswith('single') and (out['any_'+k+'_n']!=out[k+'_n']+out['missed_'+k+'_n']
                                            +out['unknown_with_'+k+'_n']):
            raise ValueError('Selection coverage does not partition the outcomes')
    out['in_band_n'] = sum(bool(r.get('in_band')) for r in block)
    out['eligible_in_band_n'] = sum(bool(r.get('in_band') and r.get('structure_eligible')) for r in block)
    for gate in GATES:
        out[gate+'_n'] = sum(r.get('gate')==gate for r in block)
    for prefix,scope in (('',block),('corrected_',[r for r in block if r['corrected']])):
        for k in OUTCOMES:
            _metric(out,prefix+k,(r.get(k) for r in scope))
    for k in (*FLAGS,*COST,'b_sd','clip_rate'):
        _metric(out,k,(r.get(k) for r in block))
    if mode=='sparse10':
        for prefix,field in (('fallback_',True),('sparse_found_',False)):
            subset = [r for r in block if not r['missing'] and r['fallback']==field]
            out[prefix+'n'] = len(subset)
            out[prefix+'corrected_n'] = sum(r['corrected'] for r in subset)
            for k in ('r2','fp','fn','path_rate','hidden_density','hidden_paths','r2_int','g3','g5'):
                _metric(out,prefix+k,(r.get(k) for r in subset))
    fp = [r['fp'] for r in block if finite(r.get('fp'))]
    out['fp_median'] = float(median(fp)) if fp else None
    out['fp_max'] = max(fp,default=None)
    out['fp_max_r'] = ' '.join(str(r['r']) for r in block if fp and r.get('fp')==out['fp_max'])
    valid = [r for r in block if r.get('selected_pairs') is not None]
    out.update(selected_pairs_n=sum(r['selected_pairs'] for r in valid),
               selected_nonpositive_n=sum(r['selected_nonpositive'] for r in valid),
               selected_runs_n=sum(r['selected_run'] for r in valid),
               any_selected_nonpositive_n=sum(r['any_selected_nonpositive'] for r in valid))
    for stage in STAGES:
        out[stage+'_n'] = sum(r.get('stage_'+k)==stage for r in block for k in PAIRS)
    return out


def _policy(units):
    data, result, failures = [], [], []
    for name in NAMES:
        for mode in MODES+EXTRA:
            cells = [v for (group,m,_),v in units.items() if (group,m)==(name,mode)]
            if not cells:
                continue
            estimates = [_cell(block,mode) for block in cells]
            data.extend(estimates)
            tag = dict(pick(estimates[0],RUN),mode=mode)
            out = _collapse(dict(tag,data_n=len(cells)),estimates)
            out['success_rate'] = mean(r['success_rate'] for r in estimates)
            out['corrected_rate'] = mean(r['corrected_rate'] for r in estimates)
            out['in_band_rate'] = mean(r['in_band_n']/r['planned_n'] for r in estimates)
            out['fp_median'] = mean(r['fp_median'] for r in estimates)
            maximum = max((r['fp_max'] for r in estimates if r['fp_max'] is not None),default=None)
            out['fp_max'] = maximum
            out['fp_extreme_seeds'] = ' '.join(str(r['data_seed']) for r in estimates
                                              if maximum is not None and r['fp_max']==maximum)
            if sum(out[g+'_n'] for g in GATES)+out['missing_n']!=out['planned_n']:
                raise ValueError('Unknown gate among selected models')
            result.append(out)
            types = [r['failure_type'] for block in cells for r in block]
            if set(types)-set(FAILURES):
                raise ValueError('Unknown failure category')
            failures.append(dict(tag,planned_n=len(types),**{f:types.count(f) for f in FAILURES}))
    return result,data,failures

def _comparisons():
    for c in design.RECIPES:
        for a in 'TSG':
            yield 'activation',a+'-'+c,'R-'+c
    for a in design.ACTIVATIONS:
        for left,right in (('B','A'),('C','B'),('C','A')):
            yield 'recipe',a+'-'+left,a+'-'+right


def _paired(left,right,mode,ref,tag):
    if mode.endswith('single'):
        # The compressed pilot uses one G0 and two gated starts with identical seeds.
        # Only the first is shared across recipes. Pilot pairs are never reported as results.
        if left[0]['cohort']=='pilot' and len(left)!=len(right):
            left, right = left[:1], right[:1]
        if mode!=ref or {r['r'] for r in left}!={r['r'] for r in right}:
            raise ValueError('Paired starts must share identifiers')
        by_r = {r['r']:r for r in right}
        matches = [(r,by_r[r['r']]) for r in left]
    else:
        matches = [(left[0],right[0])]
    common = [(x,y) for x,y in matches if x['corrected'] and y['corrected']]
    row = dict(tag,planned_n=len(matches),common_n=len(common),
               gained_n=sum(x['corrected'] and not y['corrected'] for x,y in matches),
               lost_n=sum(y['corrected'] and not x['corrected'] for x,y in matches),
               unknown_either_n=sum(bool(x['unknown'] or y['unknown']) for x,y in matches),
               changed_start_n=sum(x['r']!=y['r'] for x,y in matches
                                   if x.get('r') is not None and y.get('r') is not None))
    if len(matches)==1:
        row.update(r=left[0]['r'],reference_r=right[0]['r'],gate=left[0]['gate'],
                   reference_gate=right[0]['gate'],fallback=left[0].get('fallback',False))
    for prefix,subset,fields in (('delta_',matches,CONTRAST),('common_delta_',common,OUTCOMES)):
        for k in fields:
            _metric(row,prefix+k,(float(x[k])-float(y[k]) for x,y in subset
                                 if finite(x.get(k)) and finite(y.get(k))))
    return row


def _pairs(units,seeds):
    summary,detail = [], []
    cases = [(kind,a,b,m,m) for kind,a,b in _comparisons() for m in MODES+EXTRA
             if (a,m,seeds[0]) in units and (b,m,seeds[0]) in units]
    cases += [('sparsity',n,n,'sparse10','best10') for n in NAMES]
    for kind,a,b,m,ref in cases:
        tag = dict(contrast=kind,left=a,right=b,mode=m,reference_mode=ref)
        rows = [_paired(units[a,m,s],units[b,ref,s],m,ref,dict(tag,data_seed=s)) for s in seeds]
        detail.extend(rows)
        out = _collapse(dict(tag,data_n=len(seeds)),rows)
        for k in CONTRAST:
            v = [r['delta_'+k] for r in rows if finite(r['delta_'+k])]
            out[k+'_positive_n'] = sum(x>0 for x in v)
            out[k+'_negative_n'] = sum(x<0 for x in v)
            if k not in ('n_x','gap'):
                out[k+'_improved_n'] = sum(x<0 if k in LOWER else x>0 for x in v)
        summary.append(out)
    return summary,detail


def _overview(policy,units,seeds):
    lookup = {(r['name'],r['mode']):r for r in policy}
    rows = []
    for name in NAMES:
        tag = pick(lookup[name,'single'],RUN)
        r = dict(tag,coverage_n=lookup[name,'single']['any_corrected_n'],data_n=len(seeds))
        for mode in MODES+EXTRA:
            if (name,mode) not in lookup:
                continue
            col = lookup[name,mode]
            fields = ('planned_n','corrected_n','success_n','any_corrected_n','unknown_n','missing_n',
                      'fallback_n','missed_corrected_n','in_band_n','GX_n','GH_n','r2','r2_data_n',
                      'fp','fn','fp_max','fp_extreme_seeds','exact','recall6','hidden_paths',
                      'path_sparsity_pct','path_rate','r2_int','c_h','g3','g5','relative3','relative5')
            r.update({mode+'_'+k:col[k] for k in fields})
        for m,ref in (('best10','first5'),('sparse10','best10')):
            wins = [(units[name,m,s][0],units[name,ref,s][0]) for s in seeds]
            r[m+'_gained_n'] = sum(x['corrected'] and not y['corrected'] for x,y in wins)
            r[m+'_lost_n'] = sum(y['corrected'] and not x['corrected'] for x,y in wins)
            if r[m+'_gained_n']-r[m+'_lost_n']!=r[m+'_corrected_n']-r[ref+'_corrected_n']:
                raise ValueError('Net success count mismatch')
        rows.append(r)
    return rows


def _costs(runs):
    for name in NAMES:
        block = [r for r in runs if r['name']==name]
        pools = list(groups(block,'data_seed').values())
        out = dict(pick(block[0],RUN),starts=len(block),pools=len(pools))
        for k in COST:
            grouped = [total(r.get(k) for r in pool) for pool in pools]
            out[k+'_total'] = total(grouped)
            out[k+'_per_fit'] = mean(mean(r.get(k) for r in pool) for pool in pools)
            out[k+'_per_pool'] = mean(grouped)
            out[k+'_observed_pools'] = sum(finite(v) for v in grouped)
        yield out


def _traces(trace,fields):
    """Report each gate at each probe. Distinct final and probe MC streams never pool."""
    keys = (*RUN,'gate','step','draws','readout')
    for _,block in groups(trace,*keys).items():
        per_seed = list(groups(block,'data_seed').values())
        out = dict(pick(block[0],keys),n=len(block),data_n=len(per_seed))
        for k in fields:
            out[k] = mean(mean(x.get(k) for x in seed) for seed in per_seed)
            out[k+'_n'] = sum(finite(x.get(k)) for x in block)
        yield out


def summarize(runs,choices,rows,trajectory,fields,pilot):
    seeds = (design.PILOT,) if pilot else design.CONFIRM
    if len(runs)!=(20 if pilot else 600) or len(choices)!=(52 if pilot else 260):
        raise ValueError('Incomplete activation study')
    for block in groups(runs,'data_seed').values():
        if any(len({t.get(k) for t in block})!=1 for k in ('split_hash','data_hash')):
            raise ValueError('Paired data mismatch')
    units,winners,candidates = _selection(runs,choices,rows,pilot)
    policy,by_data,failures = _policy(units)
    paired,pairs_by_data = _pairs(units,seeds)
    overview = _overview(policy,units,seeds)
    return {'runs.csv':runs,'choices.csv':winners,'candidates.csv':candidates,'overview.csv':overview,
            'policy.csv':policy,'policy_by_data.csv':by_data,'failures.csv':failures,
            'paired.csv':paired,'paired_by_data.csv':pairs_by_data,'costs.csv':list(_costs(runs)),
            'trace_summary.csv':list(_traces(trajectory,fields)),
            'reclassified.csv':[r for r in runs if r['reclassified']]}
