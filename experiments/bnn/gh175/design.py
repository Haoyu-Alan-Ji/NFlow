"""The paired 2 x 3 x 2 grid and its five unique zero-cutoff training prefixes."""
from collections import Counter
from itertools import product
from ..gh425 import design as single
from ..gh425.design import (SMOOTH, SCENARIO, CONFIRM, PILOT, PILOT_STEPS, key, starts,
                            boundaries, checkpoints, diff, original_m)
from ..msi_bnn.common import ident
from . import RUN, SINGLE, OLD, PRIOR

HISTORY=('L1','A5','B2','B3','C5')
NEW=('X1','X2','X3','X4','X5','X6','X7')
ALL=HISTORY+NEW
PREFIXES=('P1','P2','P3','P4','P5')
PARENT=dict(zip(NEW,('P1','P2','P3','P4','P5','P1','P2'),strict=True))
MATCH={'P3':'A5','P4':'B2','P5':'B3'}
GROUPS=('prefix','X')
UPDATES=331250
FACTORS=dict(zip(ALL,(
    (False,15,0.),(True,15,0.),(False,10,0.),(False,12,0.),(False,15,.05),
    (True,10,0.),(True,12,0.),(True,15,.05),(False,10,.05),(False,12,.05),
    (True,10,.05),(True,12,.05)),strict=True))


def config(name):
    row=dict(zip(PREFIXES,('X1','X2','A5','B2','B3'),strict=True)).get(name,name)
    if row not in FACTORS:
        raise ValueError('Unregistered factorial cell')
    positive,ratio,cutoff=FACTORS[row]
    source=single.config({10:'B2',12:'B3',15:'L1'}[ratio])
    c=dict(source,name=name,init_rule='abs_shift' if positive else 'raw',offset=.05 if positive else 0.,
           cutoff=cutoff)
    del c['id']
    return dict(c,id=ident([RUN,c])[:16])


def origin(name,s,r):
    if name in ('L1','C5'):
        return single.origin(name,s,r)
    if name in ('B2','B3','A5'):
        return SINGLE,single.make(name,s,r)
    raise ValueError('No historical trajectory')


def make(name,s,r,pilot=False):
    cfg=config(name)
    if (pilot and ((s,r)!=(PILOT,0) or name in HISTORY)) or (
            not pilot and (s not in CONFIRM or r not in starts(s))):
        raise ValueError('Expected the original assigned seed and start')
    prefix=name in PREFIXES
    group='prefix' if prefix else 'X' if name in NEW else 'L1' if name=='L1' else name[0]
    _,anchor,end=boundaries(cfg,pilot)
    t=dict(name=name,group=group,config=cfg,config_id=cfg['id'],activation='S',gate='GH',recipe='L1',
           scenario=SMOOTH,cohort='pilot' if pilot else 'confirm',data_seed=s,source_data_seed=s,
           target_data_seed=s,r=r,source_r=r,run_seed=s+r,pool_id='' if prefix else f'{name}-{s}',
           endpoint=anchor if prefix else end,updates=anchor if prefix else end-anchor if name in NEW else 0)
    run,raw=origin(name,s,r) if name in HISTORY else (RUN,t)
    return dict(t,source_run=run,physical_id=run+'/'+key(raw))


def prefix_for(t):
    return make(PARENT[t['name']],t['data_seed'],t['r'],pilot=t['cohort']=='pilot')


def _grid(names,pilot=False):
    if pilot:
        return [make(n,PILOT,0,True) for n in names]
    return [make(n,s,r) for n in names for s in CONFIRM for r in starts(s)]


def prefixes(pilot=False):
    return _grid(PREFIXES,pilot)


def pilots():
    return _grid(NEW,True)


def historical():
    return _grid(HISTORY)


def tasks():
    return _grid(NEW)


def candidates():
    rows=_grid(ALL)
    all_keys={key(t) for t in (*prefixes(),*rows)}
    branches=Counter(key(prefix_for(t)) for t in rows if t['name'] in NEW)
    if (set(FACTORS.values())!=set(product((False,True),(15,10,12),(0.,.05)))
            or len(all_keys)!=425 or len({t['physical_id'] for t in rows})!=300
            or Counter(branches.values())!={2:50,1:75}
            or set(branches)!=set(map(key,prefixes()))
            or sum(t['updates'] for t in (*prefixes(),*rows))!=UPDATES
            or Counter(Counter(t['pool_id'] for t in rows).values())!={5:60}):
        raise ValueError('Incorrect factorial or prefix manifest')
    return rows
