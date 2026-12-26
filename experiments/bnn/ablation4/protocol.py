"""Shared immutable protocol, source and record checks. Training imports are lazy."""
from pathlib import Path
from ..msi_bnn.common import now, write, read, sha, ident
from . import RUN

SEEDS = range(400, 500)
PILOT = 999
METHODS = {
    1: 'Dense BNN',
    2: 'DSS-LVR',
    3: 'DSS-LVR + Role-aware IAF',
    4: 'DSS-LVR + Role-aware IAF + Single-channel role-boundary MADE',
}
ROOT = Path(__file__).resolve().parents[4]


def order(seed):
    return [1 + (seed-400+j) % 4 for j in range(4)]


def task(method, seed):
    from .engine import streams
    return dict(method=method, name=METHODS[method], seed=seed, split_seed=seed+123456,
                a_seed=seed+90000000, group5=1+(seed-400)//5, group10=1+(seed-400)//10,
                position=1+order(seed).index(method), streams=streams(seed), dgp='sine',
                mask='boundary' if method==4 else 'uniform', latent=4461 if method==1 else 4703,
                ordering='ordinary' if method<=2 else 'UVT VTU TUV UVT VTU TUV')


def plan():
    return dict(run_id=RUN, tasks=[task(m,s) for s in SEEDS for m in METHODS],
                prior='iid N(0,1)', likelihood='Gaussian, sigma squared = 1', kl=1.,
                group='outgoing excluding bias, thresholds input / both hidden, dense U only',
                gate='smooth_step', delta=2.25, network=[200,20,20,1], activation='relu',
                width=[64,64], flows=6, scale_clip=3., init_sd=.5, slab_sd_ratio=.1,
                slab_bias_sd=.02, log_sd=[-5,2], jitter=.05, adam=[.0003,.9,.999,1e-8,0.],
                steps=2000, full_batch=True, mc=256, draws=500, global_norm=40000,
                sparse_likelihood_warmup=225, dtype='float32', tf32=False, device='cuda',
                dgp='design.generate(seed,sine), 4000 train, 1000 noisy A, 1000 signal B',
                pilot_seed=PILOT, history='RAT-Flow 400-499 (different DGP), BNN test flow_seed 417. '
                'No BNN data overlap found in available archives. Not a never-used project seed cohort.',
                timing='GPU synchronized training including warmup, excludes data and final scoring',
                selection='max unrounded A within fixed 5; pass preferred, fallback marked, tie smaller seed',
                keep='finite positive B R2 and for sparse, valid draws, not full 200/20/20 and at least one route',
                paths='1 - mean(H1*H2)/400, joint draws only; exclude input')


def verify(root=ROOT):
    meta=read(root/'source.json')
    if root.name!=RUN or meta['run_id']!=RUN or ident(meta['sources'])!=meta['revision']:
        raise ValueError('Wrong frozen source')
    for rel,digest in meta['sources'].items():
        if sha(root/'src'/rel)!=digest:
            raise ValueError('Source changed: '+rel)
    for name,h in meta['artifacts'].items():
        if sha(root/name)!=h:
            raise ValueError('Changed input: '+name)
    manifest=read(root/'manifest.json')
    if [(t['method'],t['seed']) for t in manifest['tasks']] != [(m,s) for s in SEEDS for m in METHODS]:
        raise ValueError('Invalid key grid')
    return meta


def dataset(seed):
    from ..msi_bnn.evaluation import inputs
    a=inputs(dict(seed=seed,a_seed=seed+90000000,dgp='sine'))
    return {k:a[k] for k in ('x','y','ax','ay','bx','bf','train_idx','test_idx','scale')}


def signature(data):
    from ..fit import fingerprint
    return dict(data_hash=fingerprint(*(data[k] for k in sorted(data))),
                split_hash=fingerprint(data['train_idx'],data['test_idx']))


def base(root,seed,m):
    return root/'fits'/f'{seed}-{m}'


def valid(root,seed,m,revision,strict=True):
    """An interrupted attempt without a sealed record may be retried. Never overwrite it."""
    p=base(root,seed,m)
    try:
        d=read(p/'done.json')
        if (d['seed'],d['method'],d['revision'])!=(seed,m,revision):
            return False
        if not d['numeric_failure'] and d['steps']!=(16 if seed==PILOT else 2000):
            return False
        if not isinstance(d['files'],dict) or set(d['files'])!={'a.npz','b.npz','structure.npz'}:
            return False
        if strict and any(sha(p/name)!=digest for name,digest in d['files'].items()):
            return False
        return bool(d['files'])
    except (OSError,KeyError,ValueError,TypeError):
        return False


def missing(root,revision):
    return [(s,m) for s in SEEDS for m in METHODS if not valid(root,s,m,revision)]
