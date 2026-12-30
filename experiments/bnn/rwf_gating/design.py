"""Physical settings: order is also the immutable Slurm task index."""
from collections import Counter
from ..depth_tuning.design import key, task
from ..msi_bnn.common import ident
from ..u_init.design import OSC, HIGH, HIGH_NETS, osc, high

CONFIRM = tuple(range(9100, 9200, 10))
PILOT, PILOT_STEPS = 9250, 12
GATES = ('G0','GX','GH','GL','TX','TH','TB')
BOOT_SEED = 835092
STEPS = (0,25,50,100,150,200,250,300,301,325,350,375,400,450,451,475,500,550,575,600,750,1000,1500,2000)
HIGH_STEPS = (0,25,50,100,150,200,225,226,250,300,350,375,376,400,450,500,501,575,750,1000,1500,2000)
DIFF = (300,450,575,1000,2000)
PILOT_DIFF = (3,5,6,8,12)


def config(base, rwf, gate):
    if rwf not in ('R0','R1','R2','R3') or gate not in GATES:
        raise ValueError('Unknown arm')
    if base['p']==1000 and (rwf!='R0' or (len(base['hidden'])==2 and gate.startswith('T'))):
        raise ValueError('Outside high-dimensional cohort')
    if rwf!='R0' and gate not in ('G0','GH'):
        raise ValueError('Outside factorial subset')
    w = base['warmup']
    c = dict(base, rwf=rwf, gate=gate, t_x=w+150*(gate in ('GH','GL')),
             t_h=w+150*(gate in ('GX','GL')), anneal_x=gate in ('TX','TB'),
             anneal_h=gate in ('TH','TB'), beta_start=.5, beta_steps=275,
             log_scale_mean=1. if rwf in ('R2','R3') else 0.,
             log_scale_sd=.1 if rwf in ('R2','R3') else 0.,
             learn_scale=rwf in ('R1','R3'), base_lr=.0003,
             shift_adam_factor=.5 if base['schedule']=='H2' else 1.)
    c.pop('id')
    return dict(c, id=ident(c)[:16])


def configs():
    cfgs = [config(osc(),'R0',g) for g in GATES]
    cfgs += [config(osc(),r,g) for r in ('R1','R2','R3') for g in ('G0','GH')]
    cfgs += [config(high(h,'H2'),'R0',g) for h in HIGH_NETS for g in (GATES[:4] if len(h)==2 else GATES)]
    if len({c['id'] for c in cfgs})!=24:
        raise ValueError('Duplicate recipe')
    return cfgs


def tasks():
    rows = [task(c,s,r,2000,'confirm') for c in configs() for s in CONFIRM for r in range(10)]
    counts = Counter((t['scenario'],len(t['config']['hidden'])) for t in rows)
    if (counts!={(OSC,2):1300,(HIGH,2):400,(HIGH,3):700} or len(set(map(key,rows)))!=2400
            or len({(t['config_id'],t['data_seed']) for t in rows})!=240):
        raise ValueError('Incorrect physical cohort')
    return rows


def pilots():
    return [task(c,PILOT,0,PILOT_STEPS,'pilot') for c in configs()]
