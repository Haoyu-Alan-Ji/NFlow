"""Physical recipes. Configuration IDs never encode the training stage or data seed."""
from ..depth_tuning import design as old
from ..msi_bnn.common import ident

OSC,HIGH=old.OSC,old.HIGH
DEV=tuple(range(8100,8150,10))
CONFIRM=tuple(range(8200,8300,10))
PILOT=8350
STAGES=('dev1','dev2','dev3','confirm','final')
LIMITS=dict(dev1=225,dev2=50,dev3=200,confirm=1600,final=0)
STRENGTHS=dict(U4a=.01,U4b=.05,U4c=.10,U4d=.20)
FIRST=('U0','U1','U2','U3',*STRENGTHS,'U5')
LATE=('L1','L2','L3','L4')
HIGH_NETS=((20,40),(20,20,20))
WIDTHS=(200,1000)
key=old.key


def osc(u='U0',schedule='L0',alpha=None):
    if u not in (*FIRST,'U6','U7') or schedule not in ('L0',*LATE):
        raise ValueError('Invalid oscillatory recipe')
    if u in ('U6','U7') and alpha not in STRENGTHS.values():
        raise ValueError('Controls must share the locked strength')
    a=alpha if u in ('U6','U7') else STRENGTHS.get(u,0.)
    base=old.config(OSC,(20,40),warmup=300,policy='window',lr=5e-5,delta=3)
    return recipe(base,u,schedule,a,'de0306bcbbd8352c')


def high(hidden=(20,40),schedule='H0'):
    if tuple(hidden) not in HIGH_NETS or schedule not in ('H0','H1','H2'):
        raise ValueError('Invalid high-dimensional recipe')
    base=old.config(HIGH,hidden,policy='made',lr=2e-5)
    return recipe(base,'U0',schedule,0.,'e964793d27bdcfa4' if len(hidden)==2 else '31042d09b21225d7')


def recipe(base,u,schedule,a,expected):
    if base.pop('id')!=expected:
        raise ValueError('Reference recipe mismatch')
    cfg=dict(base,base_id=expected,u=u,schedule=schedule,alpha=a)
    return dict(cfg,id=ident(cfg)[:16])


def tasks(cfgs,cohort):
    seeds,n,steps={'dev':(DEV,5,2000),'confirm':(CONFIRM,10,2000),'pilot':((PILOT,),1,12)}[cohort]
    return [old.task(c,s,r,steps,cohort) for c in cfgs for s in seeds for r in range(n)]


def pilots():
    # Pilot measurements, including both controls, do not choose a strength or a schedule.
    return tasks([*(high(h,j) for h in HIGH_NETS for j in ('H0','H1','H2')),
                  *(osc(u,alpha=.1) for u in (*FIRST,'U6','U7')),
                  osc('U0','L3'),osc('U4c','L3')],'pilot')
