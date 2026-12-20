"""Read back each fitted object, verify CV splits, decoded draws and paired identities."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch

from . import common as c, estimate as est, basis, run, predictors, evaluate, guided
from ..recovery.projection_predict import decoder

eq = np.testing.assert_array_equal
close = np.testing.assert_allclose


def check_poly(case, data):
    dst = c.folder(*case)/"poly"
    terms = basis.indices()
    if case[0]=="oracle":
        from .oracle import restrict
        terms = terms[restrict(data,terms)]
    t = data["train"]
    a = basis.dictionary(data["X"][t],terms)
    y = data["y"][t].astype(float)
    methods = predictors.methods(case[0])
    parts = []
    for i in range(6):
        part = c.read(dst/("full.npz" if i==5 else f"fold{i}.npz"))
        cfg = json.loads(part["config"])
        assert cfg["case"] == list(case)
        assert cfg["train_hash"]==c.fingerprint(data["X"][t],data["y"][t])
        tr = np.flatnonzero(data["fold"]!=i)
        valid = np.flatnonzero(data["fold"]==i)
        eq(part["train"],tr)
        eq(part["valid"],valid)
        mean,scale = a[tr].mean(0),a[tr].std(0)
        close(part["mean"],mean,rtol=1e-12,atol=1e-12)
        close(part["scale"],scale,rtol=1e-12,atol=1e-12)
        close(part["response"],y[tr].mean())
        x = (a[valid]-mean)/scale
        if i==5:
            full = part
            break
        for key in methods:
            for name in est.CANDIDATES:
                k = key+name
                stop = est.amount(terms,name)
                b = part[k+"_b"] if stop else np.empty((0,1))
                assert len(b)==stop
                close(part[k+"_oof"],x[:,:stop]@b+y[tr].mean(),atol=1e-10,rtol=1e-10)
                if stop and key=="P2":
                    eq(b[:,0],part[k+"_pip"]*part[k+"_mean_active"])
                if stop and key=="P3":
                    meta = json.loads(part[k+"_meta"])
                    assert meta["seed"]==est.polyseed(case[2],i,name)
                    assert meta["inherited"]==(0 if name in ("joint","1") else
                        est.amount(terms,est.plan(name)[-2]))
                    assert len(meta["neg_elbo"])==25 and meta["draws"]==5000
        parts.append(part)
    for key in methods:
        sel = est.select(parts,y,key)
        for v in predictors.variants(case[0]):
            frozen = c.read(dst/(predictors.label(key,v)+".npz"))
            chosen = sel[v]
            assert json.loads(frozen["selection"])==json.loads(json.dumps(sel))
            expected = est.freeze(full,terms,key,chosen)
            for k,b in expected.items():
                if k=="intercept":
                    close(frozen[k],b,atol=1e-12)
                else:
                    eq(frozen[k],b)
            t = basis.Teacher.load(frozen)
            pred = t(data["X"][data["test"]])
            with np.load(dst.parent/"scores"/(predictors.label(key,v)+".npz")) as s:
                close(pred,s["test_pred"],atol=1.e-10)


@torch.no_grad()
def check_nn(case, data):
    dst = c.folder(*case)
    initials = {p.stem:c.read(p) for p in (dst/"starts").glob("*.npz")}
    masks = {}
    ordinary = {}
    common = None
    dec = decoder(20,"cpu")
    x = torch.as_tensor(data["X"][data["test"]])
    nets = run.comparisons(case)
    if run.timed(case):
        nets.update(T2=(None,None,None),T6=(None,None,None))
    for name,(source,b,mode) in nets.items():
        arch = c.read(run.path(case,name))
        t = torch.as_tensor(arch["xi"])
        assert t.shape==(500,923) and torch.isfinite(t).all()
        pip = dec.events(t)["active"].double().mean(0).numpy()
        with np.load(dst/"scores"/(name+".npz")) as s:
            close(dec(x,t).double().mean(0).numpy(),s["test_pred"],atol=2.e-5,rtol=2.e-5)
            eq(np.rint(500*pip),np.rint(500*np.r_[s["pip"],s["hidden_pip"]]))
            assert json.loads(str(s["config"]))["function"]==c.fingerprint(arch["xi"])
        if mode is None:
            assert arch["steps"]>=1000 and arch["train_s"]>=arch["budget_s"]
            assert arch["eps_hash"]==common[1]
            continue
        cfg = json.loads(arch["config"])
        assert cfg["method"]==name and cfg["case"]==list(case)
        assert cfg["train_hash"]==c.fingerprint(data["X"][data["train"]],data["y"][data["train"]])
        row = [arch[k] for k in ("order_hash","eps_hash","start_rng","end_rng")]
        if common is not None:
            assert row==common
        common = row
        if arch["guide_fallback"]:
            assert predictors.load(case,source).constant
            mode = "cp"
        eq(arch["step"],run.training.STEPS)
        close(np.stack((arch["t"],arch["lam"]),1),[guided.schedule(mode,int(s)) for s in arch["step"]])
        eq(arch["auxiliary"],arch["lam"]>0)
        assert arch["trace"].shape==(1000,5)
        assert all(np.isfinite(arch[k]).all() for k in ("early_xi","objective","trace"))
        close(arch["objective"],arch["ll"]-arch["kl"],atol=.01,rtol=1.e-5)
        close(arch["trace"][:,0],arch["trace"][:,2]-arch["trace"][:,3],atol=.01,rtol=1.e-5)
        close(arch["fit_s"],arch["pre_s"]+arch["init_s"]+arch["setup_s"]+arch["natural_s"]+arch["cp_s"])
        if b:
            source_loc = initials[source][b].copy()
            if mode!="natural":
                for sl in dec.layout.blocks[-1]:
                    source_loc[sl]=0.
            eq(arch["initial_loc"],source_loc)
        if mode!="natural":
            for sl in dec.layout.blocks[-1]:
                eq(arch["initial_log_sd"][sl],0.)
                eq(arch["initial_loc"][sl],0.)
            group = (source if b else None,b)
            if group in masks:
                assert arch["init_hash"]==masks[group]
            masks[group]=arch["init_hash"]
        if case[0]=="development" and name=="N0":
            old = c.ROOT/"data/bnn/recovery"/case[1]/str(case[2])/str(case[3])/"M50/fit.npz"
            if old.exists():
                with np.load(old) as ref:
                    eq(arch["xi"],ref["xi"][-1])
                    eq(arch["trace"],ref["trace"][:,:5])
        if name in ("N0","N1"):
            ordinary[mode]=arch["xi"]
        if (arch["guide_fallback"] or arch["start_fallback"]) and mode in ordinary:
            eq(arch["xi"],ordinary[mode])

def verify(study):
    maximum = 0.
    count = 0
    for case in c.cases(study):
        folder = c.folder(*case)
        data = c.read(folder/"data.npz")
        original = c.design.generate(*case[1:])
        for k in original:
            eq(original[k],data[k])
        eq(data["fold"],basis.folds(case[-1],case[2]))
        assert not np.intersect1d(data["train"],data["test"]).size
        check_poly(case,data)
        check_nn(case,data)
        names = [*predictors.names(study),*run.comparisons(case)]
        if run.timed(case):
            names.extend(["T2","T6"])
        assert sorted(p.stem for p in (folder/"scores").glob("*.npz"))==sorted(names)
        for name in names:
            d = c.read(folder/"scores"/(name+".npz"))
            eq(d["test_signal"],data["signal"][data["test"]])
            eq(d["test_y"],data["y"][data["test"]])
            assert d["a"].shape==(8,len(d["c"])) and d["points_each"]==16384
            assert d["sobol_seed"]==(evaluate.FORMAL_SEED if study=="formal" else evaluate.DEV_SEED)
            assert np.isfinite(d["loss"]).all() and np.isfinite(d["a"]).all()
            if "polynomial_exact_r2" in d:
                maximum=max(maximum,abs(1.-d["loss"].mean()/2.25-d["polynomial_exact_r2"]))
            count += 1
    print(study,"scores",count,"max abs QMC - polynomial exact",maximum,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("study",choices=(*c.STUDIES,"all"),default="all",nargs="?")
    args=p.parse_args()
    torch.set_num_threads(4)
    start=perf_counter()
    for s in c.STUDIES if args.study=="all" else (args.study,):
        verify(s)
    print("verification seconds",round(perf_counter()-start,2))
