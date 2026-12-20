"""Run natural training first, then CP, matched-time continuations and scoring."""
import argparse
import json
from time import perf_counter

import numpy as np

from . import common as com, design, evaluate, predictors, starts, training, formal
from ..fit import fingerprint

SOURCES = ("starts","guided","training","basis","run","common",
           "experiments/bnn/small_n/engine.py","experiments/bnn/hidden_layers/starts.py",
           "experiments/bnn/hidden_layers/engine.py","experiments/bnn/recovery/conditional.py",
           "experiments/bnn/recovery/training.py")
EVALUATION = ("evaluate","geometry","design","experiments/bnn/recovery/projection_math.py",
              "experiments/bnn/recovery/projection_predict.py")


def comparisons(case):
    study, shape, _, _ = case
    if study == "formal":
        return formal.COMPARISONS.copy()
    if study=="oracle":
        return {name+suffix:(name,"B3",mode) for suffix,mode in
                (("_B3","natural"),("_C2","function")) for name in ("P2","P3","truth")}
    result = {k:com.COMPARISONS[k] for k in ("N0","N2","N6")}
    for name in ("P2","P3"):
        for b in ("B1","B2"):
            result[name+"_"+b] = (name,b,"natural")
    if shape in ("square","product","sin_product"):
        result.update({k:com.COMPARISONS[k] for k in ("N3","N5","N7","N9")})
        result.update(N5_train=("P2","B3","train"),N9_train=("P3","B3","train"))
    return result


def timed(case):
    return case[0]=="formal" and case[2] in com.FRESH[:3]


def path(case, name):
    return com.folder(*case)/"bnn"/(name+".npz")


def score(case, data, name, teacher=None, xi=None):
    cfg = com.signature(case,data,EVALUATION)
    cfg["target"] = fingerprint(data["X"],data["signal"],data["groups"],data["test"])
    cfg["name"] = name
    cfg["function"] = (fingerprint(teacher.terms,teacher.beta,np.asarray(teacher.intercept),
                        *([] if teacher.pip is None else [teacher.pip,teacher.group_pip]))
                       if teacher is not None else fingerprint(xi))
    dest = com.folder(*case)/"scores"/(name+".npz")
    if dest.exists():
        with np.load(dest) as f:
            if json.loads(str(f["config"])) != cfg:
                raise ValueError("Different scoring source or fit "+str(dest))
        return
    com.get(dest,cfg,lambda:evaluate.score(data,teacher=teacher,xi=xi,formal=case[0]=="formal"))


def start_cost(a, b):
    if b is None:
        return 0.
    return float(a["setup_s"]+(a["structure_s"] if b in ("B1","B3") else 0.)
                 +(a[b+"_s"] if b in ("B2","B3") else 0.))


def polynomial(case):
    predictors.estimate(case)
    data = com.dataset(case)
    for name in predictors.names(case[0]):
        score(case,data,name,teacher=predictors.load(case,name))


def train(case, stage):
    study, _, seed, n = case
    data = com.dataset(case)
    tr = data["train"]
    x,y = data["X"][tr],data["y"][tr]
    cfg = com.signature(case,data,SOURCES+(("formal", "protocol", "experiments/bnn/poly_transfer/protocol.json") if study=="formal" else ()))
    cfg.update(settings=starts.settings(seed,"cuda"),auxiliary=starts.streams(seed),
               m50=.5, steps=list(training.STEPS), lam="1 until 20, linear exit 40",
               progress="0 through 40, linear exit 120", cp="unit residual, float64 triangular",
               structure=dict(rows=starts.OMP_ROWS, nodes=starts.NODES, groups=starts.GROUPS,
                              knots=starts.KNOTS,readout=starts.READ_DRAWS,ridge=starts.RIDGE),
               function=dict(updates=starts.UPDATES,batch=starts.BATCH,lr=starts.LR,
                             bases=starts.BASES,check=starts.CHECK_ROWS))
    # Before selecting B2 the development dispatcher used B3 also for a
    # proposed formal matrix. Development and Oracle calculations are unchanged.
    old_dispatcher = "968dfc2d663da062634efca41e0453f06a192e191e4e90a89592230c2ce01236"
    def archive_get(dest,config,calc):
        if study!="formal" and dest.exists():
            with np.load(dest) as f:
                stored = json.loads(str(f["config"]))
            entry = "experiments/bnn/poly_transfer/run.py"
            if stored["sources"][entry]==old_dispatcher:
                config = dict(config,sources={**config["sources"],entry:old_dispatcher})
        return com.get(dest,config,calc)
    for method,(source,b,mode) in comparisons(case).items():
        if (mode=="natural") != (stage=="natural"):
            continue
        teacher = None
        loc = None
        initial = None
        pref = 0.
        teacher_id = None
        if source:
            teacher = predictors.load(case,source)
            teacher_id = fingerprint(teacher.terms,teacher.beta,np.asarray(teacher.intercept))
            with np.load(com.folder(*case)/"poly"/(source+".npz")) as donor:
                pref = float(donor["fit_s"])
            if b:
                dst = com.folder(*case)/"starts"/(source+".npz")
                initial = archive_get(dst,dict(cfg,teacher_id=teacher_id,source=source),
                     lambda:formal.prepare(x,y,seed,teacher) if study=="formal" else
                     starts.prepare(x,y,seed,teacher,ablate=study=="development"))
                loc = initial[b].copy()
        archive = path(case,method)
        chk = archive.with_suffix(".pt") if method=="N0" and timed(case) else None
        info = dict(cfg,method=method,mode=mode,source=source,teacher_id=teacher_id,initial=b,
                    loc_hash=fingerprint(loc) if b else None)
        def compute():
            fit = training.fit(x,y,seed,loc=loc,mode=mode,checkpoint=chk,
                               teacher=teacher if mode in ("function","train") else None)
            init = start_cost(initial,b)
            fit.update(fit_s=pref+init+fit["train_s"],pre_s=pref,init_s=init,
                       start_fallback=bool(b and initial["fallback"]))
            return fit
        fitted = archive_get(archive,info,compute)
        score(case,data,method,xi=fitted["xi"])


def equal(case):
    if not timed(case):
        return
    data = com.dataset(case)
    seed = case[2]
    dest = com.folder(*case)/"bnn"
    budgets = {}
    for name in ("N2","N6"):
        with np.load(path(case,name)) as f:
            budgets["T"+name[-1]] = float(f["fit_s"])
    cfg = dict(com.signature(case,data,SOURCES),budgets=budgets)
    tr = data["train"]
    result = None
    for name in budgets:
        def compute():
            nonlocal result
            if result is None:
                result = training.extend(data["X"][tr],data["y"][tr],seed,dest/"N0.pt",budgets)
            rec = result[name]
            return dict(rec,fit_s=rec["train_s"])
        fit = com.get(path(case,name),dict(cfg,method=name),compute)
        score(case,data,name,xi=fit["xi"])


def phase(study, stage):
    start = perf_counter()
    for i,case in enumerate(com.cases(study),1):
        if stage=="equal" and not timed(case):
            continue
        t = perf_counter()
        if stage=="poly":
            polynomial(case)
        elif stage=="equal":
            equal(case)
        else:
            train(case,stage)
        print(stage,i,*case,"elapsed",round(perf_counter()-t,2),"sum",round(perf_counter()-start,1),
              flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("study",choices=com.STUDIES)
    p.add_argument("stage",nargs="?",choices=("poly","natural","cp","equal","all"),default="all")
    args = p.parse_args()
    com.setup()
    stages = ["poly","natural","cp"]
    if args.study=="formal":
        stages.append("equal")
    for stage in stages if args.stage=="all" else [args.stage]:
        phase(args.study,stage)


if __name__=="__main__":
    main()
