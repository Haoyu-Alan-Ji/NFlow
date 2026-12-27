"""Frozen design and the integrity checks shared by Slurm and the collector."""
from pathlib import Path
from collections import Counter

from ..msi_bnn.common import ident, now, read, sha, write
from . import RUN

ROOT = Path(__file__).resolve().parents[4]  # .../run/src/experiments/bnn/multistart550
PRIOR = 'ab4_20261226_5e9b8c6_a'
BASE = 'e3f2501b69f410b7f993ed1a1db9ffd754841278'
METHODS = {1:'Dense BNN', 2:'DSS-LVR (ordinary IAF)', 3:'DSS-LVR (role-aware IAF)',
           4:'DSS-LVR Full'}
DIMS = (200, 500, 1000, 4000)
PILOT = 99
SCENARIOS = {}
for family, p, rho, omega in [('smooth',200,0,1), ('osc',200,0,2),
                              *(('corr',200,r,1) for r in (.25,.5,.75)),
                              *(('high',p,0,1) for p in DIMS[1:])]:
    name = f'{family}_p{p}_r{int(100*rho)}_w{omega}'
    SCENARIOS[name] = dict(p=p,rho=float(rho),omega=omega,
                           support=list(range(9,190,20)) if rho else list(range(10)))
SMOOTH = next(iter(SCENARIOS))
STEPS = (0,50,100,200,225,226,250,300,500,750,1000,1500,1750,2000)
EVIDENCE = ('a.npz','b.npz','structure.npz','diagnostics.json','audit.json')


def tasks(pilot=False):
    out = []
    for name,c in SCENARIOS.items():
        if pilot and c['p']==200 and name!=SMOOTH:
            continue
        for m in METHODS if name==SMOOTH else (4,):
            for d in [PILOT] if pilot else range(10):
                s=6100+10*d
                for r in range(1 if pilot else 5):
                    out.append(dict(scenario=name,method=m,d=d,r=r,p=c['p'],rho=c['rho'],
                                    omega=c['omega'],data_seed=s,run_seed=s+r))
    return sorted(out,key=lambda t:-t['p']) if pilot else out


def key(t):
    return '{scenario}-m{method}-d{d}-r{r}'.format(**t)


def data_key(t):
    return '{scenario}-d{d}'.format(**t)


def plan():
    from .engine import streams, BLOCKS, READ_BLOCK
    from .datasets import seed_map
    grid=tasks()
    count=Counter(data_key(t) for t in grid)
    if len(set(map(key,grid)))!=550 or Counter(count.values())!={20:10,5:70}:
        raise ValueError('Unexpected design')
    return dict(run_id=RUN,tasks=grid,pilot=tasks(True),scenarios=SCENARIOS,
                data_streams={str(t['data_seed']):seed_map(t['data_seed']) for t in grid+tasks(True)},
                training_blocks={str(p):v for p,v in BLOCKS.items()},readout_block=READ_BLOCK,
                coupling='Full paired within (p,d,r), Dense shares U noise, independent stream bands across p',
                historical_check='No matching BNN datasets found for 6100:10:6190 in available configs, manifests and CSVs',
                methods={str(k):v for k,v in METHODS.items()},
                random_streams={key(t):streams(t['run_seed'],t['p']) for t in grid+tasks(True)},
                row_split='4000/1000 permute s+123456, A first 1000 of s+90000000',
                dgp='sine, independent N(0,1) noise; fixed population calibration.json, zero-based support',
                prior='iid N(0,1)',likelihood='Gaussian, variance 1',kl=1.,
                groups='outgoing without bias, thresholds input / both hidden; dense U only',
                latent='Dense 4461; sparse 21p+503',gate='smooth_step',delta=2.25,
                network=['p',20,20,1],activation='relu',width=[64,64],flows=6,scale_clip=3.,
                ordering='ordinary 1/2, UVT VTU TUV twice 3/4, boundary only 4',
                init_sd=.5,slab_sd_ratio=.1,slab_bias_sd=.02,log_sd=[-5,2],jitter=.05,
                adam=[.0003,.9,.999,1e-8,0.],steps=2000,full_batch=True,mc=256,draws=500,
                global_norm=40000,sparse_likelihood_warmup=225,dtype='float32',tf32=False,device='cuda',
                checkpoints=list(STEPS),pilot_checks=[0,8,9,16],
                selection='all 31 within-d subsets, minimum float64 noisy A MSE, tie smaller r; no B replacement',
                success='positive signal R2, sparse needs valid joint draws, not all-selected and some route',
                timing='synchronized training, diagnostics and posterior readout separately, seconds')


def verify(root=ROOT):
    meta=read(root/'source.json')
    if root.name!=RUN or meta['run_id']!=RUN or ident(meta['sources'])!=meta['revision']:
        raise ValueError('Wrong frozen source')
    for base,files in ((root/'src',meta['sources']),(root,meta['artifacts'])):
        for rel,digest in files.items():
            if sha(base/rel)!=digest:
                raise ValueError('Changed snapshot: '+rel)
    if read(root/'manifest.json')['tasks']!=tasks():
        raise ValueError('Invalid key grid')
    return meta


def valid(root,t,revision,record=None,strict=True):
    folder=root/'fits'/key(t)
    try:
        d=read(folder/'done.json')
        if any(d[k]!=v for k,v in t.items()) or d['revision']!=revision:
            return False
        if record is None:
            record=read(root/'datasets.json')[data_key(t)]
        if any(record[k]!=d[k] for k in ('data_hash','split_hash')):
            return False
        steps=16 if t['d']==PILOT else 2000
        if (not isinstance(d['numeric_failure'],str) or not 0<=d['steps']<=steps or
            (d['steps']!=steps and not d['numeric_failure']) or set(d['files'])!=set(EVIDENCE)):
            return False
        return not strict or all(sha(folder/k)==v for k,v in d['files'].items())
    except (OSError,KeyError,ValueError,TypeError):
        return False


def missing(root,revision):
    if not (root/'datasets.json').is_file():
        return list(range(550))
    data=read(root/'datasets.json')
    return [i for i,t in enumerate(tasks()) if not valid(root,t,revision,data.get(data_key(t),{}))]
