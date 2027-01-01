"""GH425 estimands. Candidate identity and all A decisions are frozen on entry."""
from math import isclose, sqrt

from ..depth_tuning.stats import finite, mean, pick
from ..gh500.analysis import INTERACTIONS
from ..u_init.stats import PAIRS
from . import design as d

ID = ('name','group','config_id','pool_id','physical_id','data_seed','r','run_seed')
PARAM = ('init_rule','offset','base_lr','made_lr','ratio','cutoff')
FLAGS = ('corrected','scorable','numeric_failure','unknown','negative','b_near_constant','all_input',
         'all_hidden','full_open','empty','any_hidden_zero','no_route','exact','r80','r90','k2','k3',
         'joint',*(f'both_{p}' for p in PAIRS),*(f'recovered_{p}' for p in PAIRS))
SCORES = ('r2','K','hidden_paths','hidden_sparsity','path_rate','n_x','n_h1','n_h2','tp','fp','fn',
          *INTERACTIONS)
OUTCOME = (*FLAGS,*SCORES,'mse_a','failure_type','source','tau0','physical_id')
EXTRA = (('A2','A3'),('A3','A4'),('A1','A5'),('A3','A5'),('B6','B7'),('B5','B7'))


def diff(x,y):
    return x-y if finite(x) and finite(y) else None


def count(block,field):
    return sum(bool(x.get(field)) for x in block)


def avg(block,field):
    return mean(x.get(field) for x in block)


def locks(runs,choices):
    """Attach endpoints to the supplied choices, including empty or unscorable pools."""
    pools = {}
    for r in runs:
        pools.setdefault(r['pool_id'],[]).append(r)
    if len(choices)!=len(pools) or {c['pool_id'] for c in choices}!=set(pools):
        raise ValueError('A lock coverage changed')
    scored = []
    for c in choices:
        p = pools[c['pool_id']]
        winner = [x for x in p if x['selected']]
        if (len(p)!=c['pool_size'] or len(winner)!=int(not c['missing']) or
                any((r['name'],r['data_seed'])!=(c['name'],c['data_seed']) for r in p) or
                any(w[k]!=c[k] for w in winner for k in ('r','run_seed','mse_a'))):
            raise ValueError('A lock and candidate identity disagree')
        scored.append(dict(c,**pick(winner[0] if winner else {},OUTCOME)))
    return scored


def overview(block,winners):
    row = pick(block[0],('name','group','config_id',*PARAM))
    name = row['name']
    tau = [r['tau0'] for r in block if finite(r.get('tau0'))]
    mu = mean(tau)
    row.update(source={'L1':'GH500','A1':'GH500+GH103 post hoc','C5':'GH103 2B'}.get(name,'GH425'),
               planned=len(block),planned_choices=len(winners),unique_trajectories=len({x['physical_id'] for x in block}),
               tau0_n=len(tau),tau0_mean=mu,tau0_sd=sqrt(mean((v-mu)**2 for v in tau)) if tau else None,
               positive=sum(v>0 for v in tau),positive_rate=mean(v>0 for v in tau),
               missing_pools=count(winners,'missing'),success_r2=avg([r for r in block if r['corrected']],'r2'))
    for subset,prefix in ((block,''),(winners,'chosen_')):
        row.update({prefix+f:count(subset,f) for f in FLAGS})
        for field in SCORES:
            row[prefix+field+'_mean'] = avg(subset,field)
            row[prefix+field+'_n'] = sum(finite(r.get(field)) for r in subset)
    row['available_r2_mean'] = row['chosen_r2_mean']
    row['complete'] = row['chosen_r2_n']==len(d.CONFIRM)==len(winners)
    if not row['complete']:
        row['chosen_r2_mean'] = None
    for f in ('corrected','r80','r90','k2','k3','joint'):
        row['pool_any_'+f] = len({x['pool_id'] for x in block if x.get(f)})
    return row


def pair(original,current):
    """Do not condition a primary contrast on either model's success."""
    old_ok,new_ok = bool(original['corrected']),bool(current['corrected'])
    r = dict(pick(current,ID),baseline=original['name'],old_physical_id=original['physical_id'],
             same_trajectory=original['physical_id']==current['physical_id'],
             gained=not old_ok and new_ok,lost=old_ok and not new_ok,both=old_ok and new_ok,
             neither=not old_ok and not new_ok)
    for key in (*OUTCOME,'selected'):
        r['old_'+key],r[key] = original.get(key),current.get(key)
    for key in SCORES:
        r['delta_'+key] = diff(current.get(key),original.get(key))
    return r


def paired_summary(rows,seed=None):
    both = [r for r in rows if r['both']]
    out = dict(name=rows[0]['name'],baseline=rows[0]['baseline'],data_seed=seed,planned=len(rows),
               scored_pairs=sum(finite(r['delta_r2']) for r in rows))
    for f in ('same_trajectory','gained','lost','both','neither'):
        out[f]=count(rows,f)
    for key in SCORES:
        out['delta_'+key]=avg(rows,'delta_'+key)
        out['both_delta_'+key]=avg(both,'delta_'+key)
    return out


def winner_change(w,old,index):
    """Decompose relative to the original winner. Hold the new model fixed to measure switching."""
    seed,name = w['data_seed'],w['name']
    prev = index.get((name,seed,old.get('r')),{})
    back = index.get(('L1',seed,w.get('r')),{})
    out = dict(w,switched=w['r']!=old.get('r') if not w['missing'] and old and not old['missing'] else None)
    for key in ('r','run_seed','missing',*OUTCOME):
        out['old_'+key]=old.get(key)
        out['new_at_old_'+key]=prev.get(key)
        out['old_at_new_'+key]=back.get(key)
    for key in SCORES:
        out['delta_'+key]=diff(w.get(key),old.get(key))
        out['fixed_'+key]=diff(prev.get(key),old.get(key))
        out['switch_'+key]=diff(w.get(key),prev.get(key))
        out['new_id_delta_'+key]=diff(w.get(key),back.get(key))
    out['contribution']=out['delta_r2']/len(d.CONFIRM) if finite(out['delta_r2']) else None
    return out


def tabulate(runs,choices):
    selected = locks(runs,choices)
    index = {(r['name'],r['data_seed'],r['r']):r for r in runs}
    if len(index)!=len(runs):
        raise ValueError('Duplicate logical candidate')
    names = [n for n in d.ALL if any(x['name']==n for x in runs)]
    baseline = {w['data_seed']:w for w in selected if w['name']=='L1'}
    details = [winner_change(w,baseline.get(w['data_seed'],{}),index) for w in selected]
    summary,failures,pairs,contrasts = [],[],[],[]
    for name in names:
        block = [x for x in runs if x['name']==name]
        winners = [x for x in details if x['name']==name]
        rec = overview(block,winners)
        rec.update(switched=count(winners,'switched'),delta_r2=diff(rec['chosen_r2_mean'],
                   (summary[0] if baseline and summary else rec).get('chosen_r2_mean')))
        if finite(rec['delta_r2']) and not isclose(
                rec['delta_r2'],sum(x['contribution'] for x in winners),abs_tol=1e-12):
            raise ValueError('Dataset contributions and locked means disagree')
        summary.append(rec)
        for part,rows in (('all',block),('chosen',winners)):
            failures.append(dict(name=name,subset=part,planned=len(rows),
                                 missing=count(rows,'missing'),unscorable=len(rows)-count(rows,'scorable'),
                                 failed=len(rows)-count(rows,'corrected'),
                                 **{k:count(rows,k) for k in FLAGS[:12]}))
        if name=='L1' or not baseline:
            continue
        for ref in ('L1',*(x for x,y in EXTRA if y==name and x in names)):
            matched = [pair(index[ref,r['data_seed'],r['r']],r) for r in block]
            if ref=='L1':
                pairs.extend(matched)
                rec.update(gained=count(matched,'gained'),lost=count(matched,'lost'))
            contrasts.append(paired_summary(matched))
            for seed in sorted({r['data_seed'] for r in matched}):
                contrasts.append(paired_summary([r for r in matched if r['data_seed']==seed],seed))
    return {'overview.csv':summary, 'choices.csv':selected,'by_data.csv':details,'paired.csv':pairs,
            'paired_summary.csv':contrasts,'failures.csv':failures}
