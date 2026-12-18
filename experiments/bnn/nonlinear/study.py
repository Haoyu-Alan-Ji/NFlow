"""Stage plans and immutable row-level experiment caches."""
import hashlib
import json
import time
import traceback
from dataclasses import asdict
from itertools import product
from pathlib import Path

import torch
import numpy as np

from ..fit import ROOT, config, fingerprint, key, software
from ..run import DATA, read, save
from ..homogeneous import run as old
from . import engine, shapes

BASE = DATA/"nonlinear"
RESULT = ROOT/"results/bnn/nonlinear"
FIG = ROOT/"figures/bnn/nonlinear"
FIVE = tuple(range(561,566))
THREE = FIVE[:3]
PAIR = ("sine","product_sine")
FOCUS = (*PAIR,"half_turn")
BASELINE = "base"
STANDARD = {"base": {}}
# version the protocol separately from reporting code
REVISION = 1


def archive(name,seed,mode="normal"):
    directory = old.BASE/name/str(seed)
    leaf = "*/fit.npz" if mode=="normal" else "*/"+mode+"/fit.npz"
    paths = list(directory.glob(leaf))
    if len(paths)!=1:
        raise ValueError(f"Need one completed {name}, {seed}, {mode}, found {paths}")
    return paths[0]


def cached(name,seed,method):
    return BASE/name/str(seed)/method/"fit.npz"


def original(name,seed,method):
    return seed in FIVE and name in shapes.CURVE and method in ("base","all_on","true_only")


def load(name,seed,method,skip=("draws","logq","grad","history")):
    if original(name,seed,method):
        mode = "normal" if method=="base" else method
        row = read(archive(name,seed,mode),skip)
        row.update(engine.measure.projections(shapes.generate(seed,name),row["pred_full"]))
        return row
    row=read(cached(name,seed,method),skip)
    # The first width sensitivity used the historical 20-wide reporting
    # constants in ht.structure. All hidden multipliers were exactly one.
    if method=="fixed_wide":
        widths=json.loads(row["config"])["layout"]["widths"][1:-1]
        row["diag_active"][:,1:]=widths
        if "history" in row:
            row["history"][:,4:6]=widths
    return row


def methods():
    from .plans import arms
    return {**STANDARD,**arms()}


def schedule(stage):
    if stage=="A":
        return list(product(shapes.ADDED,FIVE,("base",)))
    from .plans import jobs
    return jobs(stage)


def settings(name,seed,arm,env):
    cfg = config(seed,1.,env,env["device"]=="cuda")
    del cfg["t"],cfg["primary"]
    cfg["dgp"].update(shapes.spec(name))
    base = cfg["fit_seed"]
    start = base + arm.get("restart",0)*200003
    cfg.update(protocol=REVISION,arm=arm,fit_seed=start,jitter_seed=start+99173,
               mc_seed=base+arm.get("stream",0)*17389,diagnostic_seed=base+900001,
               elbo_seed=base+1610001,elbo_draws=512,diagnostic_draws=500,
               history_columns=old.HISTORY,grad_columns=["norm_unclipped","slab_clipped",
                   "structure_clipped","loc_step"],timing="Wall s incl init, diagnostic draws, checkpoint, selection",
               layer_columns=["pre_mean","pre_sd","post_sd","zero_or_saturated","all_zero_or_saturated"])
    cfg["train"]["epochs"]=arm.get("epochs",2000)
    if arm.get("layout") or arm.get("width"):
        from Python.bnn.thresholds import layout_for
        w=arm.get("width",20)
        cfg["layout"]=asdict(layout_for(arm.get("layout","base"),(200,w,w,1),seed=arm.get("shuffle",49731)))
    if arm.get("a"):
        cfg["prior"]=f"Beta({arm['a']},{arm.get('b',1.)}) input closure, hidden uniform"
    if arm.get("order"):
        cfg["model"]["flow_seed"] += arm["order"]
    if arm.get("clip"):
        cfg["train"]["grad_clip"] = arm["clip"]
    return cfg


def provenance(env,arm):
    src = dict(env["source_sha256"])
    sources = ["engine","measure","shapes","study"]
    if arm.get("block"):
        sources.append("starts")
    if arm.get("perturb"):
        sources.append("perturb")
    if arm.get("activation"):
        sources.append("activation")
    paths = [Path(__file__).with_name(s+".py") for s in sources]
    paths += [ROOT/"experiments/bnn/homogeneous"/(s+".py") for s in ("design","training")]
    if arm.get("layout") or arm.get("a") or arm.get("width"):
        paths.append(ROOT/"Python/bnn/thresholds.py")
    for p in paths:
        src[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(env,source_sha256=src)


def equivalent(cfg,existing):
    # Compare numerical code and options. Changes in the orchestration modules
    # that affect existing arms require bumping REVISION. Keep their loaded
    # hashes as provenance even as subsequent arms are added.
    def identity(d):
        runtime=d["runtime"]
        fields=("torch","device","hardware","numpy","dtype","deterministic","tf32","threads")
        core={k:v for k,v in runtime["source_sha256"].items()
              if k not in ("experiments/bnn/nonlinear/engine.py",
                           "experiments/bnn/nonlinear/measure.py",
                           "experiments/bnn/nonlinear/study.py")}
        return key(dict(d,runtime={k:runtime[k] for k in fields},core=core))
    return identity(cfg)==identity(existing)


def validate_pair(cfg,data,fit):
    name,seed = data["name"],cfg["seed"]
    if seed not in FIVE:
        if cfg["arm"]:
            ref = load(name,seed,"base")
        else:
            return
    else:
        ref = old.previous(seed)[0]
    fields = ["design_hash"]
    arm = cfg["arm"]
    if "restore_columns" in data:
        # In the position check only the raw network input order changes.
        digest=fingerprint(data["X"][:,data["restore_columns"]],data["noise"],
                           data["train_idx"],data["test_idx"])
        if digest!=ref["design_hash"]:
            raise ValueError("Column permutation changes data")
        fields.remove("design_hash")
    if not arm.get("layout") and not arm.get("width"):
        if not arm.get("order"):
            fields.append("order_hash")
        if not any(arm.get(k) for k in ("block","perturb","restart","order")):
            fields.append("init_hash")
        if not arm.get("stream") and not arm.get("epochs"):
            fields.extend(["rng_hash","end_rng_hash"])
    old.verify(fit,{k:ref[k] for k in fields})


def inputs(name,seed,arm):
    data=shapes.generate(seed,name)
    if arm.get("permutation"):
        order=np.random.default_rng(arm["permutation"]).permutation(data["X"].shape[1])
        data["X"]=np.ascontiguousarray(data["X"][:,order])
        data.update(column_order=order,restore_columns=np.argsort(order))
    return data


def one(job,cfg):
    name,seed,method=job
    out = cached(*job).parent
    data=inputs(name,seed,cfg["arm"])
    out.mkdir(exist_ok=True,parents=True)
    if (out/"epoch300.pt").exists():
        stored = json.loads(read(out/"state.npz")["config"])
        if not equivalent(cfg,stored):
            raise RuntimeError(f"Incompatible prior configuration at {out}")
        cfg=stored
    meta=dict(name=name,seed=seed,method=method,config=json.dumps(cfg,sort_keys=True),started=time.time())
    save(out/"state.npz",status="running",**meta)
    try:
        replay=None
        if method=="replay":
            previous=archive(name,seed)
            replay=previous.with_name("epoch300.pt"),json.loads(read(previous)["config"])
        fit=engine.run_fit(cfg,data,out,replay=replay)
        validate_pair(cfg,data,fit)
        if method=="replay":
            ref=read(previous)
            for k in ("pred_train","pred_full","history","pip"):
                np.testing.assert_array_equal(ref[k],fit[k])
        save(out/"fit.npz",**meta,**fit,status="ok",finished=time.time())
        save(out/"state.npz",**meta,status="ok")
        return fit
    except Exception:
        err=dict(**meta,status="failed",error=traceback.format_exc())
        save(out/"state.npz",**err)
        save(out/f"failure_{int(meta['started'])}.npz",**err)
        raise


def run(stage,device,check=False,limit=None):
    torch.use_deterministic_algorithms(True)
    env=software(device)
    plan=schedule(stage)
    assert len(set(plan))==len(plan)
    options=STANDARD if stage=="A" else methods()
    pending=[]
    for name,seed,method in plan:
        if original(name,seed,method):
            load(name,seed,method)
            continue
        arm=options[method]
        cfg=settings(name,seed,arm,provenance(env,arm))
        path=cached(name,seed,method)
        if path.exists():
            with np.load(path) as prev:
                if not equivalent(cfg,json.loads(prev["config"].item())):
                    raise ValueError(f"Configuration mismatch at {path}")
            continue
        pending.append(((name,seed,method),cfg))
    print(f"{stage} planned {len(plan)}, reused {len(plan)-len(pending)}, pending {len(pending)}",flush=True)
    if check:
        return
    start=time.perf_counter()
    for i,(job,cfg) in enumerate(pending[:limit],1):
        r=one(job,cfg)
        elapsed=time.perf_counter()-start
        print(f"{stage} {i}/{len(pending)} {job} R2={r['test_r2']:.4f} selected={r.get('n_selected','fixed')} "
              f"seconds={r['seconds']:.1f} ETA={(len(pending)-i)*elapsed/i/60:.1f}min",flush=True)
