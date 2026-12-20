"""Cache fold-specific estimators and freeze each chosen function once."""
import argparse
from time import perf_counter
import json

import numpy as np

from . import basis, common as com, estimate as est

SOURCES = ("design","basis","estimate","vem","dss","predictors",
           "Python/model.py","Python/ratflow/mfvb.py","experiments/bnn/small_n/design.py",
           "experiments/bnn/hidden_layers/starts.py","experiments/bnn/nonlinear/shapes.py")


def variants(study):
    return ("selected","path","joint") if study=="development" else ("selected",)


def methods(study):
    return ("P2","P3") if study=="oracle" else ("P1","P2","P3")


def label(key, variant):
    return key if variant=="selected" else key+"_"+variant


def names(study):
    out = [label(k,v) for k in methods(study) for v in variants(study)]
    return out + (["truth"] if study=="oracle" else [])


def load(case, name):
    with np.load(com.folder(*case)/"poly"/(name+".npz")) as f:
        return basis.Teacher.load(f)


def estimate(case):
    study, _, seed, n = case
    data = com.dataset(case)
    tr, fold = data["train"], data["fold"]
    x, y = data["X"][tr],data["y"][tr].astype(float)
    dst = com.folder(*case)/"poly"
    restricted = study=="oracle"
    cfg = com.signature(case,data,SOURCES+(("oracle","geometry") if restricted else ()))
    cfg.update(vem=est.vem.SETTINGS, dss=est.dss.SETTINGS, ridge=est.RHO.tolist(),
               expansion=list(est.PATH), tol=est.TOL, columns="fold population SD, free intercept",
               device="cuda; MFVB f64, RAT f32, Ridge CPU f64",
               shared="same-fold P2 for P3; identical D6 Ridge; full refits shared by prefix")
    if all((dst/(name+".npz")).exists() for name in names(study)):
        for name in names(study):
            com.get(dst/(name+".npz"),cfg,None)
        return
    start = perf_counter()
    terms = basis.indices()
    if restricted:
        from . import oracle
        b0, beta = oracle.coefficients(data,terms)
        com.get(dst/"truth.npz",cfg,lambda:dict(terms=terms,intercept=b0,beta=beta,
                candidate="truth",degree=6,fit_s=0.,actual_s=0.,dictionary_s=0.,cv_s=0.,refit_s=0.))
        terms = terms[oracle.restrict(data,terms)]
    a = basis.dictionary(x, terms)
    cost = com.get(dst/"dictionary.npz",cfg,lambda:dict(terms=terms,dictionary_s=perf_counter()-start))
    np.testing.assert_array_equal(terms,cost["terms"])
    keys = methods(study)
    parts = []
    fresh = []
    for i in range(5):
        path = dst/f"fold{i}.npz"
        req = dict.fromkeys(keys,est.CANDIDATES)
        if not path.exists():
            fresh.append(i)
        parts.append(com.get(path,cfg,lambda:est.fit_fold(a,y,terms,seed,i,
                    np.flatnonzero(fold!=i),np.flatnonzero(fold==i),req)))
    selection = {k:est.select(parts,y,k) for k in keys}
    req = {k:sorted({c for v in variants(study) for c in est.plan(s[v][0])}) for k,s in selection.items()}
    full = com.get(dst/"full.npz",dict(cfg,request=req),lambda:est.fit_fold(
        a,y,terms,seed,5,np.arange(n),np.empty(0,int),req))
    times = {}
    for k in keys:
        cv = sum(est.times(part,k,est.CANDIDATES) for part in parts)
        record = selection[k]
        for v in variants(study):
            choice = record[v]
            def finalize():
                before = perf_counter()
                fitted = est.freeze(full,terms,k,choice)
                post = perf_counter()-before
                stages = est.plan(choice[0])
                refit = est.times(full,k,stages)+post
                # Actual incremental estimator cost, charging shared design to P1
                # and the P2 path once. Extra P2 stages used only by P3 go to P3.
                actual = cv+refit+float(cost["dictionary_s"])
                if k != keys[0]:
                    actual -= float(cost["dictionary_s"])+sum(p["standardize_s"] for p in parts)
                    actual -= full["standardize_s"]
                if k=="P3":
                    actual -= sum(est.times(p,"P2",est.CANDIDATES)-p["standardize_s"] for p in parts)
                    overlap = set(stages).intersection(est.plan(selection["P2"][v][0]))
                    actual -= est.times(full,"P2",overlap)-full["standardize_s"]
                return dict(**fitted,selection=json.dumps(record),variant=v,cv_s=cv,refit_s=refit,
                            dictionary_s=cost["dictionary_s"],fit_s=cv+refit+cost["dictionary_s"],
                            actual_s=actual,post_s=post)
            archive = com.get(dst/(label(k,v)+".npz"),cfg,finalize)
            if v=="selected":
                times[k] = (str(archive["candidate"]),round(float(archive["fit_s"]),2))
    print(*case, "polynomials",times,"new folds",len(fresh),"elapsed",round(perf_counter()-start,2),flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("study",choices=com.STUDIES)
    p.add_argument("--pilot",action="store_true")
    args = p.parse_args()
    com.setup()
    for case in com.cases(args.study):
        if not args.pilot or case[1:3]==("square",811):
            estimate(case)


if __name__=="__main__":
    main()
