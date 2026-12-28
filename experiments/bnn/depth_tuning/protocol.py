"""Immutable inputs, task IDs and seals shared by training, the planner and status."""
from pathlib import Path
from ..msi_bnn.common import write, read, ident, sha, now, encode
from . import RUN, PRIOR, BASE
from . import design as d

ROOT=Path(__file__).resolve().parents[4]
FILES={'a.npz','b.npz','events.npz','audit.json','diagnostics.json.gz','probe.json'}
LIMITS=dict(s1=1815,s2a=600,s2b=210,ext4=60,ext8=60,confirm=700,long=200,transfer=40,final=0)


def pilots():
    # The largest legal transfer first. Also time default MADE at both large widths.
    return [d.task(c,d.PILOT,0,12,'pilot') for c in [
        d.config(d.SCALE,(40,40,40),policy='made',lr=1e-5,made=256,jitter=d.corrected_jitter(4000)),
        d.config(d.SCALE),d.config(d.HIGH,(40,40,40),policy='made',lr=1e-5,made=256),
        d.config(d.HIGH,(40,40,40)),d.config(d.HIGH,(20,40),policy='made',lr=1e-4),
        d.config(d.OSC,(64,64),policy='window',lr=2e-5,made=128),
        d.config(d.OSC,(40,40,40),policy='window',lr=1e-5),
        d.config(d.OSC,(20,20))]]


def source_plan():
    from . import engine,selection
    from ..multistart550.datasets import seed_map
    streams={}
    seeds=(*d.DEV,*d.CONFIRM,*d.SHORT,*d.TRANSFER,d.PILOT)
    for s in seeds:
        for p in ((200,1000,4000) if s==d.PILOT else (4000,) if s in d.SHORT+d.TRANSFER else (200,1000)):
            for r in range(1 if s==d.PILOT else 5):
                streams[f'{p}/{s+r}']=engine.streams(s+r,p)
    first=selection.plan('s1',[])
    if len(set(map(d.key,first['tasks'])))!=1815 or len(d.s1())!=121:
        raise ValueError('Unexpected screening budget')
    return dict(run_id=RUN,prior_run=PRIOR,stages=list(d.STAGES),limits=LIMITS,pilot=pilots(),
                s1=first,seed_map={str(s):seed_map(s) for s in seeds},streams=streams,
                dgp='original multistart550 design and population calibration; independent rows; 4000 train, 1000 A, 1000 B',
                network='Full, outgoing source groups, bias ungated, input and shared hidden thresholds; ReLU',
                prior='iid N(0,1), identity slab; original Gaussian ELBO, noise variance=KL weight=1',
                flow='6 affine IAF UVT, VTU, TUV twice, boundary MADE; smooth_step',
                initial='SD .5, fan-in weights .1, biases .02, log SD [-5,2], jitter .05 except first weights by config',
                adam=dict(betas=[.9,.999],eps=1e-8,weight_decay=0,base_lr=.0003),
                steps=[2000,4000,8000],mc=256,draws=500,probe_draws=64,tf32=False,device='cuda',dtype='float32',
                extension='Rebuild exact prefix, check model/Adam/stream fingerprints before proceeding. Charge replay separately.',
                selection='min validation MSE then r; promotion and length only on development A; no B or support before all choices locked')


def verify(root=ROOT):
    meta=read(root/'source.json')
    if root.name!=RUN or meta['run_id']!=RUN or ident(meta['sources'])!=meta['revision']:
        raise ValueError('Wrong source snapshot')
    for base,files in ((root/'src',meta['sources']),(root,meta['artifacts'])):
        for k,v in files.items():
            if sha(base/k)!=v:
                raise ValueError('Frozen file changed '+k)
    return meta


def data_dir(root,t):
    return root/'data'/f"{t['scenario']}-{t['data_seed']}"


def folder(root,t):
    return root/'fits'/d.key(t)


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
            or set(r['files'])!=FILES):
            return False
        if not strict:
            return True
        ref=read(data_dir(root,t)/'data.json')
        return (r['data_hash']==ref['data_hash'] and r['split_hash']==ref['split_hash']
                and all(sha(path/k)==v for k,v in r['files'].items()))
    except (OSError,KeyError,ValueError,TypeError):
        return False
