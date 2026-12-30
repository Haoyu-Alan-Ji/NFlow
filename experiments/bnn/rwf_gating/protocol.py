"""Immutable inputs and per-task archive verification for training and replay."""
from pathlib import Path
from ..msi_bnn.common import now, sha, read, write, ident, encode
from ..depth_tuning.protocol import folder, data_dir
from . import CPU, RUN, BASE, PRIOR, design as d

ROOT=Path(__file__).resolve().parents[4]
FILES={'a.npz','arrays.npz','probes.json.gz','audit.json','xi.npz'}
REPLAY={'corners.npz'}


def random_plan():
    from ..multistart550.datasets import seed_map
    from ..depth_tuning.models import streams
    offsets=[100003*i+sum((j+1)*ord(c) for j,c in enumerate(role))
             for i in range(1,7) for role in ('U','V','tau')]
    ranges=[(d.BOOT_SEED,d.BOOT_SEED)]
    data,models,scales,replacement={},{},{},{}
    for s in (*d.CONFIRM,d.PILOT):
        data[str(s)]=seed_map(s)
        replacement[str(s)]=3_700_000_000+s
        ranges.extend((v,v) for v in (*data[str(s)].values(),replacement[str(s)]))
        for r in range(1 if s==d.PILOT else 10):
            rs=s+r
            scales[str(rs)]=3_600_000_000+rs
            ranges.append((scales[str(rs)],)*2)
            for p in (200,1000):
                u=models[f'{p}/{rs}']=streams(rs,p)
                ranges.extend((v,v+2000 if k=='mc_seed' else v) for k,v in u.items())
                ranges.extend((u['flow_seed']+v,)*2 for v in offsets)
    ranges.sort()
    if any(a[1]>=b[0] for a,b in zip(ranges,ranges[1:])):
        raise ValueError('RNG collision')
    return dict(data=data,models=models,permutation_offsets=offsets,scale=scales,
                replacement=replacement,bootstrap=d.BOOT_SEED)


def source_plan():
    return dict(run_id=RUN,head=BASE,prior=PRIOR,configs=d.configs(),tasks=d.tasks(),pilot=d.pilots(),
                streams=random_plan(),device='cpu' if CPU else 'cuda',dtype='float32',tf32=False,
                dgp='paired multistart550 population calibration, 4000 train, 1000 noisy A, 1000 signal B',
                method='Full DSS-LVR, identity slab, ReLU, iid N(0,1), unit noise, full KL, two thresholds',
                flow='six affine IAF, UVT VTU TUV twice, boundary MADE 64x64, clip 3',
                optimizer=dict(name='Adam',betas=[.9,.999],eps=1e-8,weight_decay=0,global_clip=40000,
                               L0='3e-4 except steps 301..575 at 5e-5',
                               H2='3e-4 base, 2e-5 MADE, half Adam step for W1 shift rows'),
                mc=256,steps=2000,draws=500,diagnostic=64,osc=list(d.STEPS),high=list(d.HIGH_STEPS),
                interactions=list(d.DIFF),boot_reps=10000,fits=2400,groups=240,subsets=245520,
                gate='through t_x/t_h forced only in likelihood; beta=.5**(1-clip((t-W)/275,0,1)) if enabled',
                rwf='U0 first layer q0 location only. PCG64 normal 20, shared R2/R3. No Jacobian.',
                a='Completed finite noisy-A MSE then r. Freeze all subsets before any B scoring.')


def verify(root=ROOT):
    meta=read(root/'source.json')
    if root.name!=RUN or meta['run_id']!=RUN or ident(meta['sources'])!=meta['revision'] or meta['head']!=BASE:
        raise ValueError('Wrong source snapshot')
    for base,files in ((root/'src',meta['sources']),(root,meta['artifacts'])):
        for k,v in files.items():
            if sha(base/k)!=v:
                raise ValueError('Frozen file changed '+k)
    return meta


def replay_dir(root,t):
    return root/'replay'/d.key(t)


def valid(root,t,rev,strict=True):
    path=folder(root,t)
    try:
        r=read(path/'done.json')
        if (r['task']!=t or r['revision']!=rev or not isinstance(r['numeric_failure'],str)
            or not 0<=r['steps']<=t['endpoint'] or (not r['numeric_failure'] and r['steps']!=t['endpoint'])
            or set(r['files'])!=FILES or r['stage']!=t['cohort']):
            return False
        if not strict:
            return True
        ref=read(data_dir(root,t)/'data.json')
        return (r['data_hash']==ref['data_hash'] and r['split_hash']==ref['split_hash']
                and all(sha(path/k)==v for k,v in r['files'].items()))
    except (OSError,KeyError,ValueError,TypeError):
        return False


def replay_valid(root,t,rev,strict=True):
    path=replay_dir(root,t)
    try:
        r=read(path/'done.json')
        if t['scenario']!=d.OSC or r['task']!=t or r['revision']!=rev or set(r['files'])!=REPLAY:
            return False
        return not strict or (r['fit_sha']==sha(folder(root,t)/'done.json')
                and r['lock_sha']==sha(root/'decisions/frozen.json')
                and all(sha(path/k)==v for k,v in r['files'].items()))
    except (OSError,KeyError,ValueError,TypeError):
        return False
