"""Independent target datasets, unchanged source streams and fixed pools."""
from collections import Counter
from ..gh500 import design as old
from ..gh500.design import CONFIRM, SMOOTH, key, starts, boundaries, diff
from ..msi_bnn.common import ident
from . import RUN

SCENARIO=SMOOTH
PILOT,PILOT_OTHER,PILOT_STEPS=9470,9480,12
GROUPS=('1','2A','2B','3A','3B')
BRANCHES=('2A','2B')
STEPS=(0,1,5,10,25,50,100,150,200,225,226,250,275,300,325,350,375,376,380,390,
       400,450,500,750,1000,1500,1750,2000)
UPDATES=196625


def config(group):
    if group not in (*GROUPS,'prefix'):
        raise ValueError('Unknown group')
    return old.config('S','H2' if group in ('3A','3B') else 'L1')


def checkpoints(cfg,pilot=False):
    if pilot or cfg['recipe']=='H2':
        return old.checkpoints(cfg,pilot)
    return list(STEPS)


def make(group,source_data_seed,source_r,target_data_seed=None,pilot=False):
    cfg=config(group)
    s,r=source_data_seed,source_r
    target=s if target_data_seed is None else target_data_seed
    if pilot:
        pair=(PILOT_OTHER,PILOT) if group=='3A' else (PILOT,PILOT_OTHER) if group=='3B' else (PILOT,PILOT)
        allowed=r==0 and (s,target)==pair
    else:
        allowed=(s in CONFIRM and r in starts(s) and target in CONFIRM and
                 ((s!=9320 and target==9320) if group=='3A' else
                  (s==9320 and r in (5,9) and target!=9320) if group=='3B' else target==s))
    if not allowed:
        raise ValueError('Unregistered stream or data assignment')
    _,end,total=boundaries(cfg,pilot)
    cid=ident([RUN,group,s,target,cfg['id'],pilot])[:16]
    pool='' if group in ('3B','prefix') else f'{group}-from{s}-to{target}'
    return dict(name=group,group=group,config=cfg,config_id=cid,activation='S',gate='GH',
                recipe=cfg['recipe'],scenario=SMOOTH,cohort='pilot' if pilot else 'confirm',
                data_seed=target,target_data_seed=target,source_data_seed=s,r=r,source_r=r,
                run_seed=s+r,pool_id=pool,endpoint=end if group=='prefix' else total,
                updates=end if group=='prefix' else total-end if group in BRANCHES else total)


def pilots():
    return [make(g,PILOT,0,pilot=True) for g in GROUPS[:3]]+[
        make('3A',PILOT_OTHER,0,PILOT,True),make('3B',PILOT,0,PILOT_OTHER,True)]


def prefixes(pilot=False):
    return ([make('prefix',PILOT,0,pilot=True)] if pilot else
            [make('prefix',s,r) for s in CONFIRM for r in starts(s)])


def prefix_for(t):
    if t['group'] not in (*BRANCHES,'prefix','1','L1'):
        raise ValueError('No L1 prefix')
    return make('prefix',t['source_data_seed'],t['source_r'],pilot=t['cohort']=='pilot')


def prior_tasks():
    return [old.make('S',c,s,r) for c in ('L1','H2') for s in CONFIRM for r in starts(s)]


def original(t):
    return old.make('S',t['recipe'],t['source_data_seed'],t['source_r'])


def tasks():
    rows=[make(g,s,r) for g in GROUPS[:3] for s in CONFIRM for r in starts(s)]
    rows.extend(make('3A',s,r,9320) for s in CONFIRM if s!=9320 for r in starts(s))
    rows.extend(make('3B',9320,r,s) for r in (5,9) for s in CONFIRM if s!=9320)
    pools=Counter(t['pool_id'] for t in rows if t['pool_id'])
    physical=rows+prefixes()
    if (Counter(t['group'] for t in rows)!=dict(zip(GROUPS,(25,25,25,20,8))) or
        len({key(t) for t in physical+prior_tasks()})!=178 or len(pools)!=19 or set(pools.values())!={5}
        or sum(t['updates'] for t in physical)!=UPDATES):
        raise ValueError('The GH103 design changed')
    return rows
