"""Locked physical design, seeds, and immutable stage receipts."""
from pathlib import Path

from ..msi_bnn.common import now,sha,read,write,ident,encode
from ..depth_tuning.protocol import folder,data_dir
from . import CPU,RUN,BASE,PRIOR,design as d
from .design import LIMITS,pilots

ROOT=Path(__file__).resolve().parents[4]
FILES={'a.npz','b.npz','events.npz','audit.json','diagnostics.json.gz','probe.npz'}


def random_plan():
    from ..multistart550.datasets import seed_map
    from ..depth_tuning.models import streams
    from .scoring import stream
    data={}
    models={}
    initial={}
    offsets=[100003*i+sum((j+1)*ord(c) for j,c in enumerate(role))
             for i in range(1,7) for role in ('U','V','tau')]
    intervals=[]
    for s in (*d.DEV,*d.CONFIRM,d.PILOT):
        data[str(s)]=seed_map(s)
        intervals.extend((v,v) for v in data[str(s)].values())
        for r in range(5 if s in d.DEV else 10 if s in d.CONFIRM else 1):
            rs=s+r
            for p in ((200,) if s in d.DEV else d.WIDTHS):
                u=models[f'{p}/{rs}']=streams(rs,p)
                intervals.extend((v,v+2000 if k=='mc_seed' else v) for k,v in u.items())
                intervals.extend((u['flow_seed']+v,)*2 for v in offsets)
            purposes=([1,2,3,4,5,14,18,22,26,40] if r==0 else [])+list(range(41,48))
            initial[str(rs)]={str(k):stream(rs,k) for k in purposes}
            intervals.extend((v,v) for v in initial[str(rs)].values())
    intervals.sort()
    if any(a[1]>=b[0] for a,b in zip(intervals,intervals[1:])):
        raise ValueError('Random stream collision')
    return dict(data=data,models=models,initial=initial,permutation_offsets=offsets)


def source_plan():
    from . import selection
    return dict(run_id=RUN,prior=PRIOR,stages=list(d.STAGES),limits=LIMITS,pilot=pilots(),
                dev1=selection.plan('dev1',[]),streams=random_plan(),
                dgp='multistart550 identical population calibration; 4000 training / 1000 noisy A / 1000 signal B',
                method='Full, ReLU, identity slab, iid N(0,1), unit Gaussian noise, KL=1, two thresholds',
                flow='6 affine IAF, UVT VTU TUV twice, boundary MADE 64x64, scale clip=3',
                init='Original jitter .05, common ambient template; only W1 q0.loc changed for oscillatory',
                adam=dict(base_lr=.0003,betas=[.9,.999],eps=1e-8,weight_decay=0,clip=40000),
                device='cpu' if CPU else 'cuda',dtype='float32',tf32=False,steps=2000,mc=256,diagnostic=64,draws=500,
                a='Only training status and A metrics for development. Full precision MSE then r.',
                strength=d.STRENGTHS,common_prefix=575,dev=475,confirm=1600,subsets=163680,
                bootstrap=dict(seed=835091,replicates=10000,unit='dataset'))


def verify(root=ROOT):
    meta=read(root/'source.json')
    if root.name!=RUN or meta['run_id']!=RUN or ident(meta['sources'])!=meta['revision']:
        raise ValueError('Wrong source snapshot')
    for base,files in ((root/'src',meta['sources']),(root,meta['artifacts'])):
        for k,v in files.items():
            if sha(base/k)!=v:
                raise ValueError('Frozen file changed '+k)
    return meta


def plans(root):
    result={}
    for stage in d.STAGES:
        path=root/'plans'/(stage+'.json')
        if not path.exists():
            break
        result[stage]=read(path)
    return result


def valid(root,t,rev,strict=True):
    path=folder(root,t)
    try:
        r=read(path/'done.json')
        if (r['task']!=t or r['revision']!=rev or not isinstance(r['numeric_failure'],str)
            or not 0<=r['steps']<=t['endpoint'] or (not r['numeric_failure'] and r['steps']!=t['endpoint'])
            or set(r['files'])!=FILES or r['stage'] not in (*d.STAGES,'pilot')):
            return False
        if not strict:
            return True
        ref=read(data_dir(root,t)/'data.json')
        return (r['data_hash']==ref['data_hash'] and r['split_hash']==ref['split_hash']
                and r['score_hash']==ref['score_hash'] and all(sha(path/k)==v for k,v in r['files'].items()))
    except (OSError,KeyError,ValueError,TypeError):
        return False
