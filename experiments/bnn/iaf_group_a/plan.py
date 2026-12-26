"""Freeze the 55 paired fits once, using the prior experiment's verified source and streams."""
import csv
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from ..msi_bnn import common as c

RUN = "iaf_a_20261224_7bc6ed9_a"
PREVIOUS = "finetune_20261222_79dd0ab_a"
ANCHOR = "MLP20x20_MADE64_G40000_W225_lr0.0003"
SEED = 842206
MODULE = "experiments.bnn.iaf_group_a"
HERE = Path(__file__).resolve().parents[3]
WORK = HERE.parents[4] if HERE.name=="source" and HERE.parent.name==RUN else HERE
ROOT = WORK/"data/bnn/iaf_group_a"/RUN
OUT = WORK/"results/bnn/iaf_group_a"/RUN
PAST = WORK/"data/bnn/finetune/returns"/PREVIOUS/"compact"
PRIOR = ("Python/bnn/__init__.py", "Python/bnn/flow.py", "Python/bnn/model.py",
         "Python/bnn/metrics.py", "Python/bnn/train.py", "experiments/bnn/design.py",
         "experiments/bnn/fit.py", "experiments/bnn/msi_bnn/__init__.py",
         "experiments/bnn/msi_bnn/common.py","experiments/bnn/msi_bnn/engine.py",
         "experiments/bnn/msi_bnn/conditioners.py","experiments/bnn/msi_bnn/evaluation.py",
         "experiments/bnn/finetune/__init__.py", "experiments/bnn/finetune/engine.py",
         "experiments/bnn/finetune/metrics.py", "experiments/bnn/finetune/bundle.py",
         "experiments/bnn/finetune/selection.py")


def sources():
    files = list(PRIOR)
    for path in ("experiments","experiments/bnn","Python","test","test/bnn"):
        if (WORK/path/"__init__.py").is_file():
            files.append(path+"/__init__.py")
    for pat in ("experiments/bnn/iaf_group_a/*.py","experiments/bnn/iaf_group_a/*.cmd",
                "test/bnn/test_iaf_group_a*.py"):
        files.extend(p.relative_to(WORK).as_posix() for p in WORK.glob(pat))
    return {name:c.sha(WORK/name) for name in sorted(files)}


def previous():
    v=c.read(PAST/"source.json")
    if any(c.sha(WORK/name)!=v["sources"][name] for name in PRIOR):
        raise ValueError("Previous anchor dependencies differ from the returned snapshot")
    with (WORK/"results/bnn/finetune/runs.csv").open(encoding="utf8") as f:
        old=list(csv.DictReader(f))
    if any(int(x["seed"])==SEED for x in old):
        raise ValueError("Seed already used")
    anchor=[r for r in old if r["method"]==ANCHOR]
    ok=[r for r in anchor if r["success"]=="True"]
    best=[max((x for x in ok if int(x["seed"])==s),key=lambda r:float(r["q_a"]))
          for s in range(842201,842206)]
    if (len(anchor),len(ok))!=(20,19) or abs(sum(float(r["r2"]) for r in best)/5-.7314275494854624)>1e-12:
        raise ValueError("Historical selection mismatch")
    return dict(run_id=PREVIOUS,revision=v["revision"],anchor=ANCHOR,
                mask="original conditioners.degrees(boundary), layer-specific block sizes",
                validation="original evaluation.inputs, seed + 90000000, first 1000 raw rows",
                previous_best4=sum(float(r["r2"]) for r in best)/5, previous_success=len(ok))


def freeze_source():
    if HERE!=WORK or (ROOT/"manifest.json").exists():
        raise ValueError("Use an unfrozen checkout for preflight")
    ROOT.mkdir(parents=True,exist_ok=True)
    source=ROOT/"source"
    def git(*args):
        return subprocess.check_output(["git",*args], cwd=WORK, text=True, encoding="utf8").strip()
    hashes=sources()
    meta=dict(run_id=RUN,created=c.now(),branch=git("branch","--show-current"),head=git("rev-parse","HEAD"),
              changes=git("status","--short","--untracked-files=all"),sources=hashes,
              revision=c.ident(hashes),previous=previous())
    for name,digest in hashes.items():
        target=source/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists() or c.sha(target)!=digest:
            shutil.copyfile(WORK/name,target)
    c.write(ROOT/"source.json",meta)
    verify_source()
    return meta


def verify_source():
    meta=c.read(ROOT/"source.json")
    if (meta["run_id"]!=RUN or meta["revision"]!=c.ident(meta["sources"])
            or any(c.sha(ROOT/"source"/name)!=digest for name,digest in meta["sources"].items())):
        raise ValueError("Frozen run source changed")
    return meta


def units():
    from ..finetune.bundle import design
    past=design()["units"]
    if len(past)!=20 or SEED in {u["seed"] for u in past}:
        raise ValueError("Expected 20 previous paired units")
    for rep in range(1,6):
        i=len(past)+rep-1
        yield dict(seed=SEED, a_seed=SEED+90000000, rep=rep, dgp="sine",
                   init_seed=18000000+i, flow_seed=28000000+i, mc_seed=38000000+4096*i,
                   final_seed=48000000+i)


def tasks(cfgs,identity):
    rows=[]
    if list(cfgs)!=[f"{i:02d}" for i in range(1,12)]:
        raise ValueError("Expected 11 ordered configurations")
    for u in units():
        for cfg in cfgs.values():
            rows.append(dict(key=c.ident([identity,cfg,u])[:24],cfg=cfg,unit=u))
    if len({r["key"] for r in rows})!=55:
        raise ValueError("Non-unique fit identity")
    return rows


def device():
    import torch, numpy as np
    from ..msi_bnn.engine import configure_cuda
    configure_cuda()
    free,total=torch.cuda.mem_get_info()
    return dict(executable=sys.executable,python=platform.python_version(),torch=torch.__version__,
                torch_path=torch.__file__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
                total_bytes=total,free_bytes=free,disk_free_bytes=shutil.disk_usage(ROOT).free,
                driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version",
                        "--format=csv,noheader"],text=True).strip(),
                numpy=np.__version__,tf32=[torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32],
                deterministic=torch.are_deterministic_algorithms_enabled())


def freeze_run():
    import numpy as np
    from ..msi_bnn import evaluation
    from ..fit import fingerprint
    from . import flow,analysis
    meta=verify_source()
    passed=c.read(ROOT/"accepted.json")
    if not passed["ok"] or passed["revision"]!=meta["revision"]:
        raise ValueError("Numerical checks missing for this revision")
    path=ROOT/"dataset.npz"
    if not path.exists():
        raw=evaluation.inputs(next(units()))
        evaluation.save(path,**{k:raw[k] for k in ("x","y","ax","ay","bx","bf","train_idx","test_idx")})
    with np.load(path,allow_pickle=False) as a:
        if (a["x"].shape!=(4000,200) or a["ax"].shape!=a["bx"].shape or a["bx"].shape!=(1000,200)
                or not np.array_equal(np.sort(np.r_[a["train_idx"],a["test_idx"]]),np.arange(5000))):
            raise ValueError("Unexpected split")
        fp={k:fingerprint(a[k]) for k in a.files}
        fp["split"]=fingerprint(a["train_idx"],a["test_idx"])
    fixed=dict(mlp=[20,20],inputs=200,outputs=1,hidden="relu",slab="identity",sigma2=1,
               gate="smooth_step",delta=2.25,scale_clip=3,mlp_groups="outgoing",thresholds=2,
               made=[64,64],jitter=.05,init_sd=.5,slab_sd_ratio=.1,slab_bias_sd=.02,
               noise="full-batch",mc=256,draws=500,steps=2000,warmup=225,kl=1,
               lr=.0003,betas=[.9,.999],eps=1e-8,weight_decay=0,global_grad_clip=40000,
               dtype="float32",prior="independent standard normals U,V,tau",cuda_graphs=False,
               lambda_init=0,likelihood="Gaussian",validation_sd_min=.0001,criterion="max Q_A then min rep")
    base=dict(run_id=RUN,source=meta["revision"],head=meta["head"],dataset=c.sha(path),fingerprints=fp,
              fixed=fixed,contrast_order=analysis.CONTRASTS,seed=SEED,validation_seed=SEED+90000000,
              acceptance=c.sha(ROOT/"accepted.json"))
    rows=tasks(flow.CONFIGS,c.ident(base))
    doc=dict(**base,tasks=rows)
    c.write(ROOT/"manifest.json",doc,immutable=True)
    c.write(ROOT/"frozen.json",dict(sha256=c.sha(ROOT/"manifest.json")),immutable=True)
    print("Frozen",len(rows),"paired fits",base["dataset"],meta["revision"])
    return doc


def checked_manifest():
    meta=verify_source()
    manifest=c.read(ROOT/"manifest.json")
    if (manifest["run_id"]!=RUN or manifest["source"]!=meta["revision"]
        or c.read(ROOT/"frozen.json")["sha256"]!=c.sha(ROOT/"manifest.json")
        or manifest["acceptance"]!=c.sha(ROOT/"accepted.json")
        or manifest["dataset"]!=c.sha(ROOT/"dataset.npz")
        or len(manifest["tasks"])!=55 or len({t["key"] for t in manifest["tasks"]})!=55):
        raise ValueError("Frozen manifest or input mismatch")
    return manifest
