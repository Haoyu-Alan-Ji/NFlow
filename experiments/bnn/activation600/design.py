"""Frozen 4 x 3 study on the original Smooth dataset; pools are not individual gates."""
from collections import Counter
from itertools import product

from ..depth_tuning.design import key
from ..multistart550.protocol import SMOOTH
from ..msi_bnn.common import ident

CONFIRM = (9300, 9310, 9320, 9330, 9340)
PILOT, PILOT_STEPS = 9450, 12
ACTIVATIONS = ('R', 'T', 'S', 'G')
RECIPES = ('A','B','C')
STEPS = (0,25,50,100,150,200,225,226,250,300,350,375,376,400,500,750,1000,1500,1750,2000)
DIFF = (225,375,2000)
PILOT_DIFF = (3,5,12)
SCENARIO = SMOOTH


def config(activation, recipe, gate):
    if (activation not in ACTIVATIONS or recipe not in RECIPES or
            gate not in (('G0',) if recipe == 'A' else ('GX','GH'))):
        raise ValueError('Invalid activation, recipe or gate')
    hidden = [20,40 if recipe == 'C' else 20]
    lr = 2e-5 if recipe == 'C' else 3e-4
    base = dict(scenario=SMOOTH, p=200, hidden=hidden, warmup=225, delta=2.25, jitter=.05,
                clip=40000., scale_clip=3., made=64, init='U0', base_lr=3e-4)
    cfg = dict(base, base_id=ident(base)[:16], activation=activation, recipe=recipe,
               gate=gate, schedule=recipe, made_lr=lr, lr=lr,
               policy='made' if recipe=='C' else 'fixed',
               shift_adam_factor=1. if recipe=='A' else .5)
    return dict(cfg,id=ident(cfg)[:16])


def configs():
    return [config(a,c,g) for a,c in product(ACTIVATIONS, RECIPES)
            for g in (('G0',) if c=='A' else ('GX','GH'))]


def make(activation, recipe, data_seed, r, pilot=False):
    if data_seed not in ((PILOT,) if pilot else CONFIRM) or not 0 <= r < (2 if pilot else 10):
        raise ValueError('Unregistered seed or start')
    if pilot and recipe=='A' and r:
        raise ValueError('One G0 pilot per activation')
    d = 0 if pilot else CONFIRM.index(data_seed)
    gate = 'G0' if recipe=='A' else ('GX' if (r+d)%2==0 else 'GH')
    cfg = config(activation,recipe,gate)
    # Only the compressed paired-prefix check uses identical noise for GX/GH.
    return dict(name=activation+'-'+recipe, activation=activation, recipe=recipe, gate=gate,
                scenario=SMOOTH, config=cfg, config_id=cfg['id'], data_seed=data_seed, r=r,
                run_seed=data_seed if pilot else data_seed+r,
                endpoint=PILOT_STEPS if pilot else 2000, cohort='pilot' if pilot else 'confirm')


def pilots():
    return [make(a,c,PILOT,r,True) for a,c in product(ACTIVATIONS, RECIPES)
            for r in range(1 if c=='A' else 2)]


def tasks():
    rows = [make(a,c,s,r) for a,c,s,r in product(ACTIVATIONS,RECIPES,CONFIRM,range(10))]
    if (len(rows)!=600 or len({key(t) for t in rows})!=600 or
            len({t['config_id'] for t in rows})!=20 or
            Counter(t['activation'] for t in rows)!=dict.fromkeys(ACTIVATIONS,150) or
            Counter(t['recipe'] for t in rows)!=dict.fromkeys(RECIPES,200) or
            Counter(t['gate'] for t in rows)!=dict.fromkeys(('G0','GX','GH'),200) or
            Counter(t['run_seed'] for t in rows)!=dict.fromkeys(range(9300,9350),12)):
        raise ValueError('Incorrect physical cohort')
    return rows
