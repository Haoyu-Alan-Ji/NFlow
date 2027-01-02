"""Coupled CPU Torch data and population (not sample) scaling at w=1, 2, 3."""
import hashlib
import math
import shutil
import numpy as np
from ..design import generate
from ..multistart550.datasets import _extend, _signal, seed_map
from ..multistart550.pipeline import save
from ..rwf_gating.pipeline import data_ref
from ..rwf_gating.analysis import replacements,truth_diff
from . import design as d,PRIOR
from .protocol import read,write,ident,sha,data_dir


def calibration():
    specs={}
    for scene,p,w in d.SCENARIOS.values():
        a=2.5*w
        b,c=math.sin(a)/a,math.sin(2*a)/(2*a)
        variance=3*(1-c*c)+.5+2*b*b*(1-c)
        specs[scene]=dict(p=p,omega=w,rho=0.,support=list(range(10)),center=0.,
                          variance=variance,scale=1.5/math.sqrt(variance))
    return dict(scenarios=specs,signal_variance=2.25,noise_variance=1.)


def generate_group(seed,cal):
    if cal!=calibration():
        raise ValueError('Calibration drift')
    seeds=seed_map(seed)
    base,val=(generate(seeds[k],'sine') for k in ('base','a'))
    tr,te=(base[k].astype(np.int64,copy=False) for k in ('train_idx','test_idx'))
    if not np.array_equal(np.r_[tr,te],np.random.default_rng(seeds['split']).permutation(5000)):
        raise ValueError('Changed split')
    x,xa=base['X'],val['X'][:1000]
    out={}
    for name,(scene,p,w) in d.SCENARIOS.items():
        spec=cal['scenarios'][scene]
        if w==1:
            f,y,ya=base['signal'],base['y'],val['y'][:1000]
            if abs(spec['scale']-base['signal_scale'])>1.e-14:
                raise ValueError('Changed reference scale')
        else:
            f=_signal(x,spec)
            y,ya=f+base['noise'],_signal(xa,spec)+val['noise'][:1000]
        wide=_extend(x,seeds['append'])[:,:p] if p>200 else x
        aw=_extend(xa,seeds['append_a'])[:,:p] if p>200 else xa
        out[name]=dict(x=wide[tr],y=y[tr],xa=np.ascontiguousarray(aw),ya=ya,xb=wide[te],b=f[te],
                       train_idx=tr,test_idx=te)
    ref=out['W1']
    for name,block in out.items():
        if any(not np.array_equal(block[k][:,:200],ref[k]) for k in ('x','xa','xb')):
            raise ValueError('Changed paired inputs')
        if name=='P1000' and any(not np.array_equal(block[k],ref[k]) for k in ('y','ya','b')):
            raise ValueError('High-dimensional response drift')
    return out


def prepare(root,pilot=False):
    cal=read((root.parent if pilot else root)/'calibration.json')
    cohort='pilot' if pilot else 'confirm'
    records={}
    for seed in ((d.PILOT,) if pilot else d.CONFIRM):
        for name,raw in generate_group(seed,cal).items():
            scene=d.SCENARIOS[name][0]
            task=dict(scenario=scene,data_seed=seed,cohort=cohort)
            dest=data_dir(root,task)
            dest.mkdir(parents=True,exist_ok=True)
            parts={'fit':{k:raw[k] for k in ('x','y','xa','ya','xb')},
                   'validation':dict(a=raw['ya'],train_mean=raw['y'].mean(dtype=np.float64)),
                   'truth':dict(b=raw['b']),'split':{k:raw[k] for k in ('train_idx','test_idx')}}
            reuse=name=='W1' and not pilot
            if reuse:
                prior=root.parent/PRIOR
                record=data_ref(prior,task,deep=True)
            files={}
            for part,arrays in parts.items():
                path=dest/(part+'.npz')
                if not path.exists():
                    if reuse:
                        shutil.copyfile(data_dir(prior,task)/path.name,path)
                    else:
                        save(path,**arrays)
                with np.load(path,allow_pickle=False) as z:
                    for k,v in arrays.items():
                        np.testing.assert_array_equal(z[k],v)
                files[path.name]=sha(path)
            if reuse:
                if record['files']!=files or record['data_hash']!=ident(files):
                    raise ValueError('Original W1 archive changed')
            else:
                record=dict(data_hash=ident(files),split_hash=files['split.npz'],files=files,
                            streams=seed_map(seed),scenario=scene,data_seed=seed,cohort=cohort)
            write(dest/'data.json',record,True)
            records[dest.name]=record
    if len({r['data_hash'] for r in records.values()})!=(4 if pilot else 20):
        raise ValueError('Incorrect paired data coverage')
    write(root/'datasets'/(cohort+'.json'),records,True)
    print('Verified',cohort,len(records),'paired datasets',flush=True)


def scoring_data(root,t,cal):
    spec=cal['scenarios'][t['scenario']]
    dst=data_dir(root,t)
    with np.load(dst/'truth.npz',allow_pickle=False) as z:
        b=z['b'].astype(float)
    with np.load(dst/'fit.npz',allow_pickle=False) as z:
        x,y=z['xb'],z['y'].astype(float)
    if (spec['omega']!=t['omega'] or x.shape!=(1000,t['p']) or
            not np.allclose(_signal(x,spec),b,rtol=2e-6,atol=2e-6)):
        raise ValueError('Incorrect B truth or frequency')
    xp=replacements(t['data_seed'],len(x))
    return dict(b=b,y=y,diff=truth_diff(x,xp,spec),replacement_sha=hashlib.sha256(xp.tobytes()).hexdigest())
