"""Five original GH indices per dataset. Only the ten new rows can be dispatched."""
from collections import Counter
from itertools import product
from ..activation600 import design as old
from ..activation600.design import CONFIRM, SMOOTH, STEPS, key
from ..msi_bnn.common import ident
from . import RUN

SCENARIO = SMOOTH
ACTIVATIONS = ('S','G')
PILOT, PILOT_STEPS = 9460, 12
HISTORY = ('B-GH','C-GH')
ROWS = {
    'B-GH': ((20,20),3e-4,150), 'C-GH': ((20,40),2e-5,150),
    'L1': ((20,20),2e-5,150), 'L2': ((20,40),3e-4,150),
    'L3': ((20,40),1e-5,150), 'L4': ((20,40),5e-5,150),
    'W1': ((40,20),2e-5,150), 'W2': ((40,40),2e-5,150),
    'D1': ((20,20,20),2e-5,150), 'D2': ((40,40,40),2e-5,150),
    'H1': ((20,40),2e-5,75), 'H2': ((20,40),2e-5,300),
}
ALL = tuple(ROWS)
RECIPES = ALL[2:]


def starts(seed):
    return tuple(range(1-CONFIRM.index(seed)%2,10,2))


def config(activation, recipe):
    if activation not in ACTIVATIONS or recipe not in ALL:
        raise ValueError((activation, recipe))
    hidden,lr,window=ROWS[recipe]
    base=dict(scenario=SMOOTH,p=200,hidden=list(hidden),warmup=225,delta=2.25,jitter=.05,
              clip=40000.,scale_clip=3.,made=64,init='U0',base_lr=3e-4)
    cfg=dict(base,base_id=ident(base)[:16],activation=activation,recipe=recipe,gate='GH',
             schedule='GH',window=window,made_lr=lr,lr=lr,policy='made',shift_adam_factor=.5)
    return dict(cfg,id=ident([RUN,cfg])[:16])


def configs():
    return [config(a,c) for a,c in product(ACTIVATIONS,RECIPES)]


def boundaries(cfg,pilot=False):
    w=cfg.get('window',150)
    if w not in (75,150,300) or cfg.get('gate')!='GH':
        raise ValueError('Unexpected GH window')
    return (3,3+w//75,PILOT_STEPS) if pilot else (225,225+w,2000)


def diff(cfg,pilot=False):
    return tuple(sorted(set((*boundaries(cfg,pilot),5 if pilot else 375))))


def checkpoints(cfg,pilot=False):
    if pilot:
        return list(range(PILOT_STEPS+1))
    _,t,_=boundaries(cfg)
    return sorted(set((*STEPS,t,t+1,t+25)))


def make(activation,recipe,data_seed,r,pilot=False):
    if (recipe not in RECIPES or (pilot and (data_seed,r)!=(PILOT,0)) or
            (not pilot and (data_seed not in CONFIRM or r not in starts(data_seed)))):
        raise ValueError('Unregistered GH task')
    cfg=config(activation,recipe)
    return dict(name=activation+'-'+recipe,activation=activation,recipe=recipe,gate='GH',
                scenario=SMOOTH,config=cfg,config_id=cfg['id'],data_seed=data_seed,r=r,
                run_seed=data_seed+r,endpoint=PILOT_STEPS if pilot else 2000,
                cohort='pilot' if pilot else 'confirm')


def pilots():
    return [make(a,c,PILOT,0,True) for a,c in product(ACTIVATIONS,RECIPES)]


def prior_tasks():
    return [old.make(a,c[0],s,r) for a,c,s in product(ACTIVATIONS,HISTORY,CONFIRM) for r in starts(s)]


def historical(t):
    if t!=old.make(t['activation'],t['recipe'],t['data_seed'],t['r']) or (
            t['activation'] not in ACTIVATIONS or t['recipe'] not in ('B','C') or t['gate']!='GH'):
        raise ValueError('Unexpected historical candidate')
    return dict(t,recipe=t['recipe']+'-GH',name=t['name']+'-GH')


def tasks():
    rows=[make(a,c,s,r) for a,c,s in product(ACTIVATIONS,RECIPES,CONFIRM) for r in starts(s)]
    if (len(rows)!=500 or len(set(map(key,rows+prior_tasks())))!=600 or
            Counter(t['recipe'] for t in rows)!=dict.fromkeys(RECIPES,50) or
            Counter(t['run_seed'] for t in rows)!={s+r:20 for s in CONFIRM for r in starts(s)}
            or len({t['config_id'] for t in rows})!=20):
        raise ValueError('Wrong dispatch plan')
    return rows
