"""Frozen inputs and archive contract for the Smooth CPU study."""
from pathlib import Path
from ..msi_bnn.common import now, sha, read, write, ident, encode
from ..depth_tuning.protocol import folder, data_dir
from ..rwf_gating.protocol import FILES, REPLAY, valid, replay_dir
from . import RUN, BASE, PRIOR, design as d

ROOT = Path(__file__).resolve().parents[4]


def random_plan():
    from ..multistart550.datasets import seed_map
    from ..depth_tuning.models import streams
    from Python.bnn.flow import StackedIAF
    offsets = [100003*i+StackedIAF._stable_role_code(role)
               for i in range(1,7) for role in ('U','V','tau')]
    data, models, replacement, ranges = {}, {}, {}, []
    for s in (*d.CONFIRM,d.PILOT):
        data[str(s)] = {k:v for k,v in seed_map(s).items() if k in ('base','split','a')}
        replacement[str(s)] = 3_700_000_000+s
        ranges.extend((v,v) for v in (*data[str(s)].values(),replacement[str(s)]))
        for r in range(1 if s==d.PILOT else 10):
            rs = s+r
            u = models[str(rs)] = streams(rs,200)
            ranges.extend((v,v+2000 if k=='mc_seed' else v) for k,v in u.items())
            ranges.extend((u['flow_seed']+v,)*2 for v in offsets)
    ranges.sort()
    if any(a[1]>=b[0] for a,b in zip(ranges,ranges[1:])):
        raise ValueError('Overlapping random streams')
    return dict(data=data,models=models,permutation_offsets=offsets,replacement=replacement)


def source_plan():
    return dict(run_id=RUN,head=BASE,prior=PRIOR,configs=d.configs(),tasks=d.tasks(),pilot=d.pilots(),
                streams=random_plan(),device='cpu',dtype='float32',tf32=False,mkl_cbwr='AVX2',
                dgp=d.SMOOTH,omega=1,p=200,variance=3.526250997596287,signal_sd=1.5,
                train_n=4000,a_n=1000,b_n=1000,a='noisy first 1000 independent CPU Torch draws',
                b='noiseless held-out signal after A lock',prior_model='Full DSS-LVR, identity slab, iid N(0,1), U0',
                likelihood='Gaussian unit variance',kl_weight=1,thresholds=2,delta=2.25,inverse_temperature=1,
                flow='six affine IAF UVT VTU TUV twice, boundary MADE 64x64 ReLU, clip 3',
                optimizer=dict(name='Adam',betas=[.9,.999],eps=1e-8,weight_decay=0,global_clip=40000,
                               shift='B/C only W1 shift output rows and their row biases half proposal'),
                predictive_activations=dict(R='relu',T='tanh',S='silu',G='gelu exact'),
                mc=256,steps=2000,draws=500,diagnostic=64,probes=list(d.STEPS),interactions=list(d.DIFF),
                activation_probe_indices=[i*4000//128 for i in range(128)],
                pilot_steps=d.PILOT_STEPS,pilot_diff=list(d.PILOT_DIFF),gate_switch=[226,376],
                fits=600,groups=60,decisions=260,
                selection='A float64 MSE; paired one SE then valid hidden density, MSE, start; no B filter')


def verify(root=ROOT):
    meta=read(root/'source.json')
    if root.name!=RUN or meta['run_id']!=RUN or ident(meta['sources'])!=meta['revision'] or meta['head']!=BASE:
        raise ValueError('Wrong source snapshot')
    for base,files in ((root/'src',meta['sources']),(root,meta['artifacts'])):
        for k,v in files.items():
            if sha(base/k)!=v:
                raise ValueError('Frozen file changed '+k)
    return meta


def replay_valid(root,t,rev,strict=True):
    path=replay_dir(root,t)
    try:
        r=read(path/'done.json')
        if (t['scenario']!=d.SMOOTH or r['task']!=t or r['revision']!=rev or set(r['files'])!=REPLAY
                or r['activation']!=t['activation']):
            return False
        return not strict or (r['fit_sha']==sha(folder(root,t)/'done.json')
                and r['lock_sha']==sha(root/'decisions/frozen.json')
                and all(sha(path/k)==v for k,v in r['files'].items()))
    except (OSError,KeyError,ValueError,TypeError):
        return False
