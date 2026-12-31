"""Post-lock tables. Counts retain the planned denominator, continuous metrics use observed values."""
from statistics import median

from ..activation600.stats import _traces
from ..depth_tuning.stats import finite, groups, mean, pick, total
from ..u_init.stats import PAIRS
from . import design as d, contrasts

GROUP = ('origin','batch','name','recipe','activation')
META = (*GROUP,'hidden','made_lr','window','parameters','path_capacity','depth')
START = (*GROUP,'data_seed','r','run_seed','rank_a','mse_a','selected')
TARGETS = ('corrected','r70','r80','r90','k1','k2','k3','joint')
SCORE = ('r2','K','c_h','r2_minus_c_h','r2_int','worst_int',*('r2_int_'+j for j in PAIRS),
         'g3','relative3','g5','relative5','tp','fp','fn','exact','recall4','recall6',
         'n_x','n_h1','n_h2','n_h3','keep_h1','keep_h2','keep_h3','retained_hidden',
         'edges_mean','edges_pruned_mean','hidden_paths','path_sparsity_pct','path_rate')
PHASE = ('mse_a','train_mse','gap','clip_rate','warm_clip','warm_grad','warm_K','switch_train_K',
         'fixed375_K','switch_K','forced_final_K','warm_lost','switch_lost','switch_gained',
         'pre_input','post_input','jump_input','late_train','late_a','attempt_s','peak_rss_mb')
EVENTS = ('all_input','all_h1','all_h2','all_h3','all_hidden','full_open','no_route','b_near_constant',
          'connected_low','post_full_input','became_full_input','late_both_down','late_a_up')
FAIL = ('success','numeric','unscorable','missing_structure','near_constant','full_open',
        'no_route','connected_nonpositive','missing_decision')
COST = ('train_s','diag_s','score_s','fit_wall_s','wall_s','attempt_s','replay_s','replay_attempt_s')
MISS = (*START,'target','winner_run_seed','winner_mse_a','delta_mse','winner_hit','winner_missing','r2','K')
FOCUS = (*START,'fp','fn','n_h1','n_h2','n_h3','hidden_paths','corrected','r2','K','joint',
         *('r2_int_'+p for p in PAIRS))
EMPTY_HEADERS = {'missed.csv':MISS,'focus9320.csv':FOCUS,'trajectory.csv.gz':(*START,'step','draws','readout'),
                 'trace_summary.csv':(*GROUP,'step','draws','readout')}


def _match(runs,choices,pilot):
    """Recheck exact ties and eligibility using the same original r. No post-selection swaps."""
    decisions = {(c['name'],c['data_seed']):c for c in choices}
    units,winners,missed = {},[],[]
    if len(decisions)!=len(choices):
        raise ValueError('Duplicate GH decision')
    for (n,s),pool in groups(runs,'name','data_seed').items():
        pool.sort(key=lambda r:r['r'])
        if (tuple(r['r'] for r in pool)!=((0,) if pilot else d.starts(s))
                or any(r['run_seed']!=s+r['r'] or r['gate']!='GH' for r in pool)):
            raise ValueError('Unpaired original GH start')
        lock = decisions.pop((n,s))
        eligible = sorted((r for r in pool if r['steps']==r['endpoint'] and not r['numeric_failure']
                           and finite(r['mse_a'])), key=lambda r:(r['mse_a'],r['r']))
        ranks = {r['r']:i for i,r in enumerate(eligible,1)}
        winner = eligible[0] if eligible else None
        if (lock['mode']!='gh5' or lock['missing']!=bool(not winner) or lock['r']!=(winner or {}).get('r')
                or (winner and any(winner[k]!=lock[k] for k in ('mse_a','run_seed','config_id')))
                or any(r['rank_a']!=ranks.get(r['r']) or bool(r['selected'])!=(r is winner) for r in pool)):
            raise ValueError('Frozen A ranking does not identify the ordinary GH minimum')
        w = dict(winner or dict(origin=pool[0]['origin'],batch=pool[0]['batch'],selected=False,
                                success=False,corrected=False,failure_type='missing_decision'))
        w.update(lock)
        for target in TARGETS:
            available = [r for r in pool if r.get(target)]
            w['available_'+target] = bool(available)
            if available and not w.get(target):
                for r in available:
                    gap = (r['mse_a']-w['mse_a'] if finite(r['mse_a']) and finite(w['mse_a']) else None)
                    missed.append(dict(pick(r,START),target=target,winner_run_seed=w.get('run_seed'),
                                       winner_mse_a=w['mse_a'],delta_mse=gap,winner_hit=w.get(target),
                                       winner_missing=w['missing'],r2=r.get('r2'),K=r.get('K')))
        winners.append(w)
        units[n,s,'single'] = pool
        units[n,s,'gh5'] = [w]
    if decisions:
        raise ValueError('Unexpected GH choice')
    return units,winners,missed


def _measure(out,block,key,field):
    x = [r[field] for r in block if finite(r.get(field))]
    out[key] = mean(x)
    out[key+'_obs'] = len(x)


def _cell(pool,mode,seed,block):
    rec = dict(pick(pool[0],META),mode=mode,data_seed=seed,planned_n=len(block))
    if mode=='gh5':
        rec.update(pick(block[0],('r','run_seed','reason')))
    for k in (*TARGETS,*EVENTS):
        rec[k+'_n'] = sum(bool(r.get(k)) for r in block)
        rec[k+'_valid_n'] = sum(r.get(k) is not None for r in block)
    for k in TARGETS:
        rec[k+'_coverage_n'] = int(rec[k+'_n']>0)
    for j in range(4):
        rec[f'K{j}_n'] = sum(r.get('K')==j for r in block)
    rec['K_missing_n'] = sum(r.get('K') is None for r in block)
    rec['missing_n'] = sum(bool(r.get('missing')) for r in block)
    rec['numeric_n'] = sum(bool(r.get('numeric_failure')) for r in block)
    rec['unscorable_n'] = sum(not finite(r.get('r2')) for r in block)
    for prefix,data,fields in (('',block,(*SCORE,*PHASE)),('corrected_',[r for r in block if r['corrected']],SCORE)):
        for k in fields:
            _measure(rec,data,prefix+k,k)
    return rec


def _collapse(rows):
    rec = dict(pick(rows[0],(*META,'mode')),data_n=len(rows))
    for k in rows[0]:
        if k.endswith('_n'):
            rec[k] = sum(r[k] for r in rows)
        if k.endswith('_obs'):
            field = k[:-4]
            v = [r[field] for r in rows if finite(r[field])]
            rec[field] = mean(v)
            rec[k] = sum(r[k] for r in rows)
            rec[field+'_data_n'] = len(v)
            if field in ('r2','r2_int','K','c_h','corrected_r2','fp','fn','hidden_paths'):
                rec[field+'_median'] = median(v) if v else None
                rec[field+'_min'] = min(v,default=None)
                rec[field+'_max'] = max(v,default=None)
    rec['four_of_five_n'] = sum(r['corrected_n']>=4 for r in rows)
    rec['twenty_of_25'] = rec['corrected_n']>=20 if rec['planned_n']==25 else None
    for k in TARGETS:
        rec[k+'_rate'] = rec[k+'_n']/rec['planned_n']
    return rec


def _overview(meta,cells):
    rec = pick(meta,META)
    for mode in ('single','gh5'):
        row = cells[mode]
        keys = ('planned_n','numeric_n','missing_n','unscorable_n','K_missing_n',
                'K0_n','K1_n','K2_n','K3_n',*(k+'_n' for k in TARGETS),
                'r2','r2_obs','r2_median','r2_min','corrected_r2','c_h','K','r2_int','worst_int',
                'fp','fn','exact','all_input_n','all_hidden_n','no_route_n','hidden_paths',
                'path_sparsity_pct','edges_pruned_mean','attempt_s','peak_rss_mb')
        rec.update({mode+'_'+k:row[k] for k in keys})
    one,chosen = cells['single'],cells['gh5']
    rec.update(four_of_five_n=one['four_of_five_n'],twenty_of_25=one['twenty_of_25'])
    for k in TARGETS:
        coverage = one[k+'_coverage_n']
        rec[k+'_coverage_n'] = coverage
        rec[k+'_not_found_n'] = one['data_n']-coverage
        rec[k+'_not_chosen_n'] = coverage-chosen[k+'_n']
        if rec[k+'_not_chosen_n']<0:
            raise ValueError('Chosen count exceeds pool coverage')
    return rec


def _pair_support(tag,block):
    for p in PAIRS:
        pairs = [(r['both_'+p],r['r2_int_'+p]>.5) for r in block
                 if r.get('both_'+p) is not None and finite(r.get('r2_int_'+p))]
        out = dict(tag,pair=p,planned_n=len(block),observed_n=len(pairs))
        for a in (0,1):
            for b in (0,1):
                out[f'selected{a}_recovered{b}'] = pairs.count((a,b))
        yield out


def _recovery(tag,block):
    for k in (0,1,2,3,None):
        data = [r for r in block if r.get('K')==k]
        row = dict(tag,K=k,planned_n=len(block),n=len(data),corrected_n=sum(r['corrected'] for r in data))
        for field in ('r2','c_h','r2_minus_c_h','fp','fn','hidden_paths'):
            vals = [r.get(field) for r in data if finite(r.get(field))]
            per_seed = [mean(r.get(field) for r in seed) for seed in groups(data,'data_seed').values()]
            row[field+'_obs'] = len(vals)
            row[field+'_pooled'] = mean(vals)
            row[field] = mean(per_seed)
            row[field+'_data_n'] = sum(finite(v) for v in per_seed)
        yield row


def _costs(meta,block):
    out = dict(pick(meta,META),starts=len(block),pools=len(groups(block,'data_seed')))
    for k in COST:
        by_seed = [total(r.get(k) for r in pool) for pool in groups(block,'data_seed').values()]
        vals = [r[k] for r in block if finite(r.get(k))]
        out[k+'_per_fit'] = mean(vals)
        out[k+'_per_pool'] = mean(by_seed)
        out[k+'_total'] = total(by_seed)
        out[k+'_observed_n'] = len(vals)
    out['peak_rss_max_mb'] = max((r['peak_rss_mb'] for r in block if finite(r.get('peak_rss_mb'))),default=None)
    return out


def _focus(units):
    for (name,seed,mode),block in units.items():
        if seed!=9320 or mode!='single':
            continue
        ref = block[0]['activation']+'-C-GH'
        reference = units[ref,seed,mode]
        winner = units[name,seed,'gh5'][0]
        ordinary = units[ref,seed,'gh5'][0]
        for r,b in zip(block,reference,strict=True):
            out = pick(r,FOCUS)
            out.update(winner_seed=winner.get('run_seed'),reference_winner_seed=ordinary.get('run_seed'))
            for k in ('r2','K','r2_int','r2_int_5_6','r2_int_7_8','r2_int_9_10','fp','fn','hidden_paths'):
                for prefix,x,y in (('same_start_',r,b),('winner_',winner,ordinary)):
                    out[prefix+k] = x.get(k)
                    out[prefix+'reference_'+k] = y.get(k)
                    out[prefix+'delta_'+k] = x[k]-y[k] if finite(x.get(k)) and finite(y.get(k)) else None
            yield out


def summarize(runs,choices,rows,trajectory,fields,pilot=False):
    seeds = (d.PILOT,) if pilot else d.CONFIRM
    recipes = d.RECIPES if pilot else d.ALL
    if len(runs)!=(20 if pilot else 600) or len(choices)!=(20 if pilot else 120):
        raise ValueError('Incomplete study')
    for data in groups(runs,'data_seed').values():
        for field in ('data_hash','split_hash','replacement_sha'):
            if len({r[field] for r in data})!=1:
                raise ValueError('Mismatched paired inputs for '+field)
    units,winners,missed = _match(runs,choices,pilot)
    policy,detail,overview,failures,costs,recovery,support = [],[],[],[],[],[],[]
    for c in recipes:
        for a in d.ACTIVATIONS:
            name = a+'-'+c
            meta = units[name,seeds[0],'single'][0]
            full = {}
            for mode in ('single','gh5'):
                cells = [_cell(units[name,s,'single'],mode,s,units[name,s,mode]) for s in seeds]
                detail.extend(cells)
                full[mode] = dict(_collapse(cells),scope='all')
                policy.append(full[mode])
                if not pilot:
                    policy.append(dict(_collapse([r for r in cells if r['data_seed']!=9320]),scope='except9320'))
                block = [r for s in seeds for r in units[name,s,mode]]
                tag = dict(pick(meta,GROUP),mode=mode)
                reasons = [r['failure_type'] for r in block]
                if set(reasons)-set(FAIL):
                    raise ValueError('Unknown failure type')
                fail = dict(tag,planned_n=len(block),**{k:reasons.count(k) for k in FAIL})
                fail.update({k+'_n':sum(bool(r.get(k)) for r in block) for k in EVENTS})
                failures.append(fail)
                support.extend(_pair_support(tag,block))
                recovery.extend(_recovery(tag,block))
                if mode=='single':
                    costs.append(_costs(meta,block))
            overview.append(_overview(meta,full))
    for mode,block in (('single',runs),('gh5',winners)):
        recovery.extend(_recovery(dict(name='all',mode=mode),block))
    pairs,by_data = contrasts.paired(units,seeds)
    traces = list(_traces(trajectory,fields))
    for r in traces:
        r['since_switch'] = r['step']-d.boundaries(d.config(r['activation'],r['recipe']),pilot)[1]
    return {'runs.csv':runs,'candidates.csv':rows,'choices.csv':winners,'overview.csv':overview,
            'policy.csv':policy,'policy_by_data.csv':detail,'paired.csv':pairs,'paired_by_data.csv':by_data,
            'failures.csv':failures,'costs.csv':costs,'trace_summary.csv':traces,
            'focus9320.csv':list(_focus(units)),'missed.csv':missed,'recovery.csv':recovery,
            'alignment.csv':list(contrasts.alignment(runs)),'pair_support.csv':support}
