"""A is a fresh noisy validation set. Test B cannot affect success or a training update."""
from pathlib import Path
import os

import numpy as np
import torch

from .. import design
from ..fit import fingerprint
from .common import DRAWS


def inputs(unit):
    t = 1.0 if unit["dgp"] == "product" else "sine"
    d = design.generate(unit["seed"], t)
    v = design.generate(unit["a_seed"], t)
    if t == "sine":
        f = v["signal"][:1000]
        y = v["y"][:1000]
    else:
        f = ((v["g"][:1000]-d["g_mean"])*d["signal_scale"]).astype(np.float32)
        y = (f.astype(np.float64)+v["noise"][:1000]).astype(np.float32)
    tr, te = d["train_idx"], d["test_idx"]
    assert len(tr)==4000 and len(te)==1000 and unit["seed"]!=unit["a_seed"]
    return dict(x=d["X"][tr], y=d["y"][tr], ax=v["X"][:1000], ay=y, af=f,
                bx=d["X"][te], bf=d["signal"][te], train_idx=tr, test_idx=te,
                center=np.asarray(d.get("g_mean",0.)),scale=np.asarray(d["signal_scale"]))


def signature(d):
    return fingerprint(*(d[k] for k in sorted(d)))


def save(path, **arrays):
    path = Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(".tmp."+str(os.getpid()))
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def judge(p, y, train_y):
    p,y = [np.asarray(a,dtype=np.float64) for a in (p,y)]
    if p.shape != y.shape or not np.isfinite(y).all():
        raise ValueError("Invalid validation data")
    baseline = float(np.sum((y-np.mean(train_y,dtype=np.float64))**2))
    if not np.isfinite(p).all():
        return dict(success=False,reason="nonfinite_A",nonfinite=True,near_constant=False,
                    a_sd=None,a_sse=None,a_baseline=baseline)
    sd,sse=float(p.std()),float(np.sum((y-p)**2))
    why=[]
    if sd<1e-4:
        why.append("near_constant")
    if sse>=baseline:
        why.append("not_better_than_train_mean")
    return dict(success=not why,reason="+".join(why),nonfinite=False,near_constant=sd<1e-4,
                a_sd=sd,a_sse=sse,a_baseline=baseline)


def test_b(p, f):
    p, f = np.asarray(p,dtype=float), np.asarray(f,dtype=float)
    if p.shape != f.shape or not np.isfinite(f).all() or f.var()<=0:
        raise ValueError("Invalid test data")
    if not np.isfinite(p).all():
        return dict(b_error="nonfinite_B",r2=None,mse=None)
    mse=float(np.mean((p-f)**2))
    return dict(b_error="",mse=mse,r2=float(1-mse/f.var(ddof=0)))


@torch.no_grad()
def evaluate(net, xi, d, directory, full=False):
    assert tuple(xi.shape)==(DRAWS,4703) and torch.isfinite(xi).all()
    dec=net.decoder
    active=dec.events(xi)["active"].cpu().numpy()
    pip=active.mean(0)
    selected=pip>.5
    x,h1,h2=[a.sum(1).astype(np.int64) for a in np.split(active,[200,220],axis=1)]
    nx,n1,n2=[int(a.sum()) for a in np.split(selected,[200,220])]
    tp=int(selected[:10].sum())
    fp=nx-tp
    paths=x*h1*h2
    basic=dict(tp=tp,fn=10-tp,fp=fp,tpr=tp/10,fpr=fp/190,n_selected=nx,all_selected=nx==200,
        empty=nx==0,exact=tp==10 and fp==0,first4_recall=float(selected[:4].mean()),
        last6_recall=float(selected[4:10].mean()),h1=float(h1.mean()),h2=float(h2.mean()),
        x_open=float(x.mean()),h1_selected=n1,h2_selected=n2,
        dparam=(nx*n1+n1*n2+n2)/4420,network_density=float((x*h1+h1*h2+h2).mean()/4420),
        path_density=float(paths.mean()/80000),no_path=float((paths==0).mean()))
    arrays=dict(pip=pip,paths=paths,selected=np.flatnonzero(selected[:200])+1)
    def predict(x,opened):
        features=torch.as_tensor(x,device=xi.device)
        return torch.cat([dec(features,draw,force_all_on=opened) for draw in xi.split(50)]).mean(0).cpu().numpy()
    rows=[]
    for mode in (("natural","open") if full else ("natural",)):
        pa=predict(d["ax"],mode=="open")
        outcome=judge(pa,d["ay"],d["y"])
        pb=predict(d["bx"],mode=="open")
        b=test_b(pb,d["bf"])
        if b["b_error"]:
            # Keep the A result fixed. Check the same draws a second time without changing the readout.
            other=predict(d["bx"],mode=="open")
            if not np.array_equal(pb,other,equal_nan=True):
                raise RuntimeError("Inconsistent B evaluation")
        rows.append(dict(readout=mode,**outcome,**b,**basic))
        arrays["a_"+mode]=pa
        arrays["b_"+mode]=pb
    save(Path(directory)/"predictions.npz",**arrays)
    return rows
