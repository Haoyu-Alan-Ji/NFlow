"""Frozen inputs and archive contract for the Smooth CPU study."""
from pathlib import Path
from ..msi_bnn.common import now, sha, read, write, ident, encode
from ..depth_tuning.protocol import folder, data_dir
from ..rwf_gating.protocol import FILES, REPLAY, replay_dir
from ..activation600.protocol import replay_valid
from . import RUN, BASE, PRIOR, PRIOR_REV, PRIOR_COMMIT, design as d

ROOT = Path(__file__).resolve().parents[4]


def random_plan():
    from ..multistart550.datasets import seed_map
    from ..depth_tuning.models import streams
    from Python.bnn.flow import StackedIAF
    from .latent import extra_seeds
    offsets = [100003*i+StackedIAF._stable_role_code(role)
               for i in range(1,7) for role in ('U','V','tau')]
    data, models, replacement, ranges = {}, {}, {}, []
    for s in (*d.CONFIRM,d.PILOT,d.PILOT_OTHER):
        data[str(s)] = {k:v for k,v in seed_map(s).items() if k in ('base','split','a')}
        replacement[str(s)] = 3_700_000_000+s
        ranges.extend((v,v) for v in (*data[str(s)].values(),replacement[str(s)]))
        for r in ((0,) if s not in d.CONFIRM else d.starts(s)):
            rs = s+r
            u = models[str(rs)] = streams(rs,200)
            ranges.extend((v,v+2000 if k=='mc_seed' else v) for k,v in u.items())
            ranges.extend((v,v) for v in extra_seeds(rs).values())
            ranges.extend((u['flow_seed']+v,)*2 for v in offsets)
    ranges.sort()
    if any(a[1]>=b[0] for a,b in zip(ranges,ranges[1:])):
        raise ValueError('Overlapping random streams')
    return dict(data=data,models=models,extra={k:extra_seeds(int(k)) for k in models},permutation_offsets=offsets,replacement=replacement)


def source_plan():
    return dict(run_id=RUN,head=BASE,prior=PRIOR,prior_revision=PRIOR_REV,prior_commit=PRIOR_COMMIT,
                configs={k:d.config(k) for k in d.GROUPS},tasks=d.tasks(),prefixes=d.prefixes(),
                pilot=d.pilots(),pilot_prefixes=d.prefixes(True),
                streams=random_plan(),device='cpu',dtype='float32',tf32=False,mkl_cbwr='AVX2',
                dgp=d.SMOOTH,omega=1,p=200,variance=3.526250997596287,signal_sd=1.5,
                train_n=4000,a_n=1000,b_n=1000,a='noisy first 1000 independent CPU Torch draws',
                b='noiseless held-out signal after A lock',prior_model='Full DSS-LVR, identity slab, iid N(0,1), U0',
                likelihood='Gaussian unit variance',kl_weight=1,thresholds=2,delta=2.25,inverse_temperature=1,
                flow='six affine IAF UVT VTU TUV twice, boundary MADE 64x64 ReLU, clip 3',
                optimizer=dict(name='Adam',betas=[.9,.999],eps=1e-8,weight_decay=0,global_clip=40000,
                               shift='W1 shift output rows and their row biases half proposal'),
                predictive_activations=dict(S='silu'),base_lr=3e-4,made_lr=2e-5,jitter=.05,
                mc=256,steps=2000,draws=500,diagnostic=64,high=4096,estimate=16384,check=4096,
                high_steps=[0,225,375,400],updates=d.UPDATES,
                probes={k:d.checkpoints(d.config(k)) for k in d.GROUPS},
                activation_probe_indices=[i*4000//128 for i in range(128)],
                pilot_steps=d.PILOT_STEPS,pilot_seeds=[d.PILOT,d.PILOT_OTHER],
                interventions={'1':'negate only initial input tau q0.loc',
                    '2A':'detached translation after the final flow from state 375',
                    '2B':'strict input event V-tau>0.05 and amplitude g(V-tau-0.05)',
                    '3A':'transfer full original H2 random streams into 9320',
                    '3B':'transfer 9325 and 9329 into four other datasets'},
                gates='All forced 1-225, inputs forced until 375 (L1) or 525 (H2) inclusive',
                fits=103,groups=19,candidates=95,decisions=19,history_fits=50,history_decisions=10,
                history_tasks=d.prior_tasks(),selection='A float64 MSE then original source_r; 3B has no pool')


def verify(root=ROOT):
    meta=read(root/'source.json')
    if root.name!=RUN or meta['run_id']!=RUN or ident(meta['sources'])!=meta['revision'] or meta['head']!=BASE:
        raise ValueError('Wrong source snapshot')
    for base,files in ((root/'src',meta['sources']),(root,meta['artifacts'])):
        for k,v in files.items():
            if sha(base/k)!=v:
                raise ValueError('Frozen file changed '+k)
    return meta


def files_for(t,failure=False):
    extra={'prefix.pt'} if t['group']=='prefix' else {'branch.pt'} if t['group'] in d.BRANCHES else set()
    return FILES | (extra if not failure else set())


def valid(root,t,rev,strict=True):
    path=folder(root,t)
    try:
        row=read(path/'done.json')
        fail=row['numeric_failure']
        if (row['task']!=t or row['revision']!=rev or row['stage']!=t['cohort']
                or not isinstance(fail,str) or not 0<=row['steps']<=t['endpoint']
                or (not fail and row['steps']!=t['endpoint']) or
                set(row['files']) not in (files_for(t,fail),files_for(t))):
            return False
        if not strict:
            return True
        ds=read(data_dir(root,t)/'data.json')
        if t['group'] in d.BRANCHES and row['prefix_receipt']!=sha(folder(root,d.prefix_for(t))/'done.json'):
            return False
        return (all(row[k]==ds[k] for k in ('data_hash','split_hash'))
                and all(sha(path/k)==v for k,v in row['files'].items()))
    except (OSError,KeyError,ValueError,TypeError):
        return False
