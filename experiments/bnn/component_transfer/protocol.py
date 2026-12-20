"""Freeze after all development fits, before generating any formal inputs."""
import argparse
from functools import lru_cache
import json

import numpy as np
from Python.bnn.flow import StackedIAF
from ..fit import key, CONSTANT_SD
from ..poly_transfer import common as old, predictors, run as legacy, estimate, paired
from . import base as c, evaluate, prepare, network, run, tables

LOCK = c.HERE / "protocol.json"
SOURCES = ("training", "network", "structure", "prefit", "prepare", "run", "evaluate",
           "protocol", "tables")


def sources():
    names = set(legacy.SOURCES + legacy.EVALUATION + predictors.SOURCES +
                ("formal","experiments/bnn/fit.py","experiments/bnn/run.py",
                 "experiments/bnn/design.py","Python/bnn/model.py","Python/bnn/train.py",
                 "Python/bnn/flow.py","Python/bnn/metrics.py"))
    return dict(current=c.hashes(*SOURCES), previous=old.sources(sorted(names)))


def derived(seed):
    """All random seeds for one paired data seed, including internal role permutations."""
    cfg = network.settings(seed,20,"cuda")
    flow = cfg["model"]["flow_seed"]
    values = [seed+j for j in (0,10000,20000,30000,40000,710000,720000,3000000)]
    values += list(c.streams(seed).values())
    values += [cfg[name] for name in ("fit_seed","jitter_seed","train_seed","diagnostic_seed")]
    values += [flow] + [flow+100003*layer+StackedIAF._stable_role_code(role)
                       for layer in range(1,7) for role in ("U","V","tau")]
    if len(values)!=len(set(values)):
        raise ValueError(f"Internal stream collision at {seed}")
    return set(values)


def seeds():
    taken = {c.BOOT, paired.BOOT_SEED}
    for start in (evaluate.DEV_SEED, evaluate.FORMAL_SEED, 383120, 1383120):
        taken.update(range(start,start+8))
    for s in (*c.DEV,*old.FRESH):
        taken.update(derived(s))
    chosen = []
    for s in range(32001,32020):  # checked historical source, CSV and local archives
        values = derived(s)
        if values.isdisjoint(taken):
            taken.update(values)
            chosen.append(s)
        if len(chosen)==10:
            return chosen
    raise RuntimeError("Need to check more candidate seeds")


def width_decision():
    out = {}
    for shape in ("square","product","sin_product"):
        rows = []
        for seed in c.DEV:
            root = c.folder(("development",shape,seed,2000)) / "scores"
            values = []
            for name in ("teacher","w20/component_hold_start","w20/component_hold"):
                with np.load(root/(name+".npz")) as d:
                    if int(d["sobol_seed"]) != evaluate.DEV_SEED or len(d["loss"])!=8:
                        raise ValueError("Unmatched development integration")
                    values.append(1.-float(d["loss"].mean())/2.25)
            rows.append(values)
        teacher, initial, final = np.asarray(rows).T
        gaps = [float((teacher-score).mean()) for score in (initial, final)]
        out[shape] = dict(teacher=float(teacher.mean()),start=float(initial.mean()),
                          final=float(final.mean()),teacher_minus_start=gaps[0],
                          teacher_minus_final=gaps[1],trigger=bool(teacher.mean()>=c.DEV_RULE["teacher"]
                          and max(gaps)>c.DEV_RULE["gap"]))
    return dict(expand=any(v["trigger"] for v in out.values()), shapes=out)


def settings():
    structure = prepare.choose()
    trigger = width_decision()
    widths = [20,64] if trigger["expand"] else [20]
    for case in c.cases("development"):
        for width in widths:
            for method in run.methods(case,width):
                root = c.folder(case)/"scores"/f"w{width}"
                for suffix in ("","_start"):
                    path = root/(method+suffix+".npz")
                    if not path.is_file():
                        raise FileNotFoundError(path)
    cfg = network.settings(0,20,"cuda")
    return dict(baseline=c.BASE,sources=sources(),development=c.DEV,seeds=seeds(),
        selection_rule=c.DEV_RULE, structure=structure, width_decision=trigger,widths=widths,
        dgp=dict(shapes=c.design.SHAPES, mixed=c.design.MIXED,n=c.SIZES,p=20, active=10,
                 input="iid U(-2.5,2.5)",signal_variance=2.25,noise="independent N(0,1)",
                 nested="100 train, 25 held-out, then 1900 additional training rows"),
        streams=dict(auxiliary_offsets=c.streams(0),
                data_offsets=[0,10000,20000,30000,40000,710000,720000],fold_offset=3000000,
                fit_offset=100020, jitter_offset=199193, train_offset=300000,
                diagnostic_offset=400000,order="100037+seed+100003*(1..6)+code(U,V,tau)",
                overlap="pair within seed, skip consecutive seeds because code(V)=code(U)+1"),
        teacher=dict(estimator=estimate.vem.SETTINGS, folds=5, path=estimate.PATH,
                     candidates=estimate.CANDIDATES,tol=estimate.TOL,
                     rule="fold-local pooled MSE, prefer lower degree, cold before expanded D6"),
        model=cfg["model"],train=cfg["train"],optimizer=cfg["optimizer"],prior=cfg["prior"],
        transfer=dict(**c.PARAMS, grouping="all nonzero support-by-degree mean components",
                target="raw-scale losses, shared per-draw second moments, one output variance",
                validation="mean component SSE and summed SSE at fitted locations over hidden draws",
                readout="unpenalized intercept last, sum position heads, add teacher intercept once",
                fallback="constant: new branches and old mean use plain, old guided uses unguided CP",
                release="free channels only 1:100, layers 2+3 through 200, all at 201",
                cp="only old_cp: auxiliary lambda 1 to 20, 0 by 40, natural by 120"),
        methods={str(w):run.methods(("formal",),w) for w in widths},
        contrasts=tables.CONTRASTS,width_effects="plain, component_hold and paired difference 64 minus 20",
        bootstrap=dict(seed=c.BOOT,n=tables.REPEATS,unit="data seed, first average within seed",
                       fields=tables.DIFFERENCES,interval="paired mean percentile 95%"),
        evaluation=dict(primary="step 1000 population mean R2, denominator 2.25",
                      sobol=[evaluate.DEV_SEED,evaluate.FORMAL_SEED],groups=8,points=16384,
                      projection="all degree <= 6; main and true pairs <= 10; cross-scramble products",
                      diagnostic=[0,100,200,1000],near_constant_test_sd=CONSTANT_SD,
                      selection="posterior probability > .5"))


@lru_cache(None)
def verify():
    saved = json.loads(LOCK.read_text(encoding="utf8"))
    if saved["sources"]!=sources() or saved["seeds"]!=seeds():
        raise RuntimeError("Protocol sources or streams have changed")
    return saved


def freeze():
    if not LOCK.exists():
        if (c.DATA/"formal").exists():
            raise RuntimeError("Formal inputs already exist")
        plan = settings()
        with LOCK.open("x",encoding="utf8",newline="\n") as f:
            json.dump(plan,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
            f.write("\n")
    print("Protocol SHA-256",key(verify()),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    if p.parse_args().freeze:
        freeze()
    else:
        print("Protocol SHA-256",key(verify()))
