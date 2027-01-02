"""Fixed GH175 X6, ten distinct starts per pool with the original nested five."""
from collections import Counter
from functools import lru_cache
from ..msi_bnn.common import ident
from ..gh175 import design as old
from ..gh175.design import (CONFIRM, SMOOTH, PILOT, PILOT_STEPS, starts, key,
                            boundaries, checkpoints, diff)
from . import RUN, PRIOR

SCENARIOS={'W1':(SMOOTH,200,1),'W2':('osc_p200_r0_w2',200,2),
           'W3':('osc_p200_r0_w3',200,3),'P1000':('high_p1000_r0_w1',1000,1)}
ALL=tuple(SCENARIOS)
UPDATES=350000


def config(name):
    scene,p,omega=SCENARIOS[name]
    cfg=dict(old.config('X6'),name=name,scenario=scene,p=p,omega=omega)
    del cfg['id']
    return dict(cfg,id=ident([RUN,cfg])[:16])


@lru_cache(None)
def original_m(run_seed,p=200):
    import torch
    from ..depth_tuning.models import streams,_template
    from ..gh500.model import layout
    index,width=_template(layout(p,[20,20]))
    seed=streams(run_seed,p)['jitter_seed']
    z=torch.randn(1,width,device='cpu',dtype=torch.float32,generator=torch.Generator().manual_seed(seed))
    return float(.05*z[0,index[-2]])


def make(name,s,r,pilot=False):
    cfg=config(name)
    if (pilot and (s,r)!=(PILOT,0)) or (not pilot and (s not in CONFIRM or r not in range(10))):
        raise ValueError('Invalid data or start identity')
    fixed=pilot or r in starts(s)
    past=not pilot and fixed and name=='W1'
    end=boundaries(cfg,pilot)[2]
    t=dict(name=name,group='X6',config=cfg,config_id=cfg['id'],activation='S',gate='GH',recipe='L1',
           scenario=cfg['scenario'],p=cfg['p'],omega=cfg['omega'],cohort='pilot' if pilot else 'confirm',
           data_seed=s,source_data_seed=s,target_data_seed=s,r=r,source_r=r,run_seed=s+r,
           fixed5=fixed,pool_id=f'{name}-{s}',endpoint=end,updates=0 if past else end,
           source_run=PRIOR if past else RUN)
    raw=old.make('X6',s,r) if past else t
    return dict(t,physical_id=t['source_run']+'/'+key(raw))


def pilots():
    return [make(n,PILOT,0,True) for n in ALL]


def candidates():
    grid=[make(n,s,r) for n in ALL for s in CONFIRM for r in range(10)]
    if (len({t['physical_id'] for t in grid})!=200 or len(set(map(key,grid)))!=200
            or Counter(t['name'] for t in grid if t['source_run']==RUN)!={'W1':25,'W2':50,'W3':50,'P1000':50}
            or sum(t['updates'] for t in grid)!=UPDATES
            or Counter(Counter(t['pool_id'] for t in grid if t['fixed5']).values())!={5:20}):
        raise ValueError('Ten-start design drift')
    return grid


def tasks():
    return [t for t in candidates() if t['source_run']==RUN]


def historical():
    return [t for t in candidates() if t['source_run']==PRIOR]
