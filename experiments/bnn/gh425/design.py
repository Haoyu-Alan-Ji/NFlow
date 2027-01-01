"""Three separate one-factor comparisons. Logical candidates carry physical identities."""
from collections import Counter
from functools import lru_cache

from ..gh500 import design as gh500
from ..gh103 import design as gh103
from ..gh103.design import CONFIRM, SMOOTH, PILOT, PILOT_STEPS, key, starts, boundaries, diff, checkpoints
from ..msi_bnn.common import ident
from . import RUN, OLD, PRIOR

SCENARIO=SMOOTH
GROUPS=('A','B','C')
UPDATES=793750
INIT={'A1':('abs',0.), 'A2':('shift',.05), 'A3':('shift',.10),
      'A4':('shift',.15), 'A5':('abs_shift',.05)}
RATES={'B1':(1.2e-4,2e-5),'B2':(2e-4,2e-5),'B3':(2.4e-4,2e-5),
       'B4':(4e-4,2e-5),'B5':(6e-4,2e-5),'B6':(1.5e-4,1e-5),'B7':(3e-4,1e-5)}
CUTOFFS={'C1':-.05,'C2':-.02,'C3':.01,'C4':.02,'C5':.05,'C6':.10,'C7':.20}
ALL=('L1',*INIT,*RATES,*CUTOFFS)
HISTORY=('L1','A1','C5')
NEW=tuple(n for n in ALL if n not in HISTORY)


def config(name):
    if name not in ALL:
        raise ValueError('Unregistered configuration')
    base=gh500.config('S','L1')
    rule,offset=INIT.get(name,('raw',0.))
    eta,made=RATES.get(name,(base['base_lr'],base['made_lr']))
    cfg=dict(base,name=name,init_rule=rule,offset=offset,base_lr=eta,made_lr=made,lr=made,
             ratio=round(eta/made,10),cutoff=CUTOFFS.get(name,0.))
    return dict(cfg,id=ident([RUN,cfg])[:16])


@lru_cache(None)
def original_m(run_seed):
    """Exact GH500 jitter coordinate, before any training or access to outcomes."""
    import torch
    from ..depth_tuning.models import streams, _template
    from ..gh500.model import layout
    index,width=_template(layout(200,[20,20]))
    seed=streams(run_seed,200)['jitter_seed']
    z=torch.randn(1,width,device='cpu',dtype=torch.float32,generator=torch.Generator().manual_seed(seed))
    return float(.05*z[0,index[-2]])


def origin(name,s,r):
    if name=='L1' or (name=='A1' and original_m(s+r)>=0):
        return OLD,gh500.make('S','L1',s,r)
    if name in ('A1','C5'):
        return PRIOR,gh103.make('1' if name=='A1' else '2B',s,r)
    raise ValueError('Not a historical candidate')


def make(name,data_seed,r,pilot=False):
    s=data_seed
    if (pilot and ((s,r)!=(PILOT,0) or name not in NEW)) or (
            not pilot and (s not in CONFIRM or r not in starts(s))):
        raise ValueError('Unregistered seed or pilot configuration')
    cfg=config(name)
    _,anchor,end=boundaries(cfg,pilot)
    group='L1' if name=='L1' else name[0]
    t=dict(name=name,group=group,config=cfg,config_id=cfg['id'],activation='S',gate='GH',recipe='L1',
           scenario=SMOOTH,cohort='pilot' if pilot else 'confirm',data_seed=s,source_data_seed=s,
           target_data_seed=s,r=r,source_r=r,run_seed=s+r,pool_id=f'{name}-{s}',endpoint=end,
           updates=0 if name in HISTORY else end-anchor if group=='C' else end)
    source,raw=origin(name,s,r) if name in HISTORY else (RUN,t)
    return dict(t,physical_id=source+'/'+key(raw),source_run=source)


def prefix_for(t):
    return gh103.make('prefix',t['data_seed'],t['r'],pilot=t['cohort']=='pilot')


def _grid(names):
    return [make(n,s,r) for n in names for s in CONFIRM for r in starts(s)]


def pilots():
    return [make(n,PILOT,0,pilot=True) for n in NEW]


def historical():
    return _grid(HISTORY)


def tasks():
    rows=_grid(NEW)
    if (Counter(t['group'] for t in rows)!={'A':100,'B':175,'C':150}
            or len(set(map(key,rows)))!=425 or sum(t['updates'] for t in rows)!=UPDATES):
        raise ValueError('Changed physical training plan')
    return rows


def candidates():
    rows=_grid(ALL)
    old=historical()
    pools=Counter(t['pool_id'] for t in rows)
    if (len({t['config_id'] for t in rows})!=20 or len(set(map(key,rows)))!=500
            or len(pools)!=100 or set(pools.values())!={5}
            or len({t['physical_id'] for t in old})!=64 or len({t['physical_id'] for t in rows})!=489
            or sum(t['source_run']==OLD for t in old if t['name']=='A1')!=11):
        raise ValueError('Historical recombination or candidate grid changed')
    return rows
