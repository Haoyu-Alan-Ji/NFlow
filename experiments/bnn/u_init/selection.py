"""Only completed training and A fields are visible here. Ties use locked recipe order."""
from collections import defaultdict
import math

from . import design as d
from ..depth_tuning.selection import _start


def groups(rows):
    by=defaultdict(list)
    for t in rows:
        by[t['cohort'],t['scenario'],t['config_id'],t['data_seed']].append(t)
    for (cohort,scene,cid,s),block in sorted(by.items()):
        block.sort(key=lambda t:t['r'])
        n={'pilot':1,'dev':5,'confirm':10}[cohort]
        if len(block)!=n or any(t['r']!=i or t['run_seed']!=s+i for i,t in enumerate(block)):
            raise ValueError('Incomplete or duplicate A group')
        yield dict(cohort=cohort,scenario=scene,config_id=cid,data_seed=s),[_start(t) for t in block]


def choose(rows):
    for group,starts in groups(rows):
        all_mask=(1<<len(starts))-1
        order=sorted((t for t in starts if t['scorable']),key=lambda t:(t['mse_a'],t['r']))
        for mask in range(1 if group['cohort']=='confirm' else all_mask,all_mask+1):
            win=next((t for t in order if mask & (1<<t['r'])),{})
            yield dict(group,mask=mask,k=mask.bit_count(),r=win.get('r'),mse_a=win.get('mse_a'),
                       q_a=win.get('q_a'),a_valid=win.get('a_valid',False))


def rank(cfg,rows,label):
    block=[r for r in rows if r['cohort']=='dev' and r['config_id']==cfg['id']]
    wins=list(choose(block))
    if tuple(w['data_seed'] for w in wins)!=d.DEV:
        raise ValueError('Missing development dataset')
    ok=[w for w in wins if w['r'] is not None]
    q=[w['q_a'] for w in ok if w['q_a'] is not None]
    mean=math.fsum(q)/len(q) if q and len(ok)==len(q) else None
    return dict(label=label,config_id=cfg['id'],coverage=len(ok),valid_winners=sum(w['a_valid'] for w in wins),
                q_n=len(q),mean_q_a=mean,valid_starts=sum(_start(t)['a_valid'] for t in block),
                planned=len(block),data_n=len(wins),by_data=wins)


def priority(r):
    return (-r['coverage'],-r['valid_winners'],-r['mean_q_a'] if r['mean_q_a'] is not None else math.inf,
            -r['valid_starts'])


def decide(result,rows,key,options):
    candidates=[rank(c,rows,label) for label,c in options]
    ordered=sorted(candidates,key=priority)
    if not ordered[0]['coverage']:
        raise ValueError('No scorable development candidate '+key)
    result['rankings'][key]=ordered
    result[key]=ordered[0]['label']


def plan(stage,rows):
    if stage not in d.STAGES:
        raise ValueError(stage)
    decisions=dict(rankings={},rankings_baselines={})
    seen={d.key(t):t for t in rows}
    if len(seen)!=len(rows):
        raise ValueError('Repeated result key')
    prior=set()
    for current in d.STAGES:
        if current=='dev1':
            grid=[d.osc(u) for u in d.FIRST]
        elif current=='dev2':
            decide(decisions,rows,'u4',[(u,d.osc(u)) for u in d.STRENGTHS])
            decisions['alpha']=d.STRENGTHS[decisions['u4']]
            grid=[d.osc(u,alpha=decisions['alpha']) for u in ('U6','U7')]
        elif current=='dev3':
            decide(decisions,rows,'u_star',[(u,d.osc(u)) for u in ('U1','U2','U3',decisions['u4'])])
            decisions['rankings_baselines']['U0']=rank(d.osc(),rows,'U0')
            grid=[d.osc(u,j) for u in ('U0',decisions['u_star']) for j in d.LATE]
        elif current=='confirm':
            star=decisions['u_star']
            decide(decisions,rows,'l_star',[(j,d.osc(star,j)) for j in d.LATE])
            decisions['rankings_baselines']['L0']=rank(d.osc(star),rows,'L0')
            decisions['u0_schedules']=[rank(d.osc('U0',j),rows,j) for j in d.LATE]
            grid=[d.osc(u,alpha=decisions['alpha']) for u in
                  ('U0','U1','U2','U3',decisions['u4'],'U5','U6','U7')]
            grid.extend(d.osc(u,decisions['l_star']) for u in ('U0',star))
            grid.extend(d.high(h,j) for h in d.HIGH_NETS for j in ('H0','H1','H2'))
            decisions['confirmation']=grid
        else:
            grid=[]
        ts=d.tasks(grid,'confirm' if current=='confirm' else 'dev')
        keys={d.key(t) for t in ts}
        if len(ts)!=d.LIMITS[current] or len(keys)!=len(ts) or prior & keys:
            raise ValueError('Stage keys or budget changed')
        if current==stage:
            if prior!=seen.keys():
                raise ValueError('Unexpected history')
            reused=50 if current=='dev3' else 0
            return dict(stage=stage,tasks=ts,configs=grid,decisions=decisions,
                        counts=dict(logical=len(ts)+reused,unique=len(ts),reused=reused))
        for t in ts:
            row=seen.get(d.key(t))
            if (not row or any(row[k]!=v for k,v in t.items()) or not 0<=row['steps']<=2000
                    or not isinstance(row['numeric_failure'],str) or (row['steps']!=2000 and not row['numeric_failure'])):
                raise ValueError('Missing or unfinished '+d.key(t))
        prior.update(keys)
