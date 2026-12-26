"""Production Slurm entry points. A completed but unsuccessful model has a valid immutable result."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import traceback
from contextlib import contextmanager

import numpy as np

from . import selection
from .common import STAGES, SIZES, STEPS, ident, now, read, sha, write


@contextmanager
def lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield


def snapshot(root):
    version=read(root/"source.json")
    if sha(root/"protocol.json")!=version["protocol_sha256"] or ident(version["sources"])!=version["revision"]:
        raise ValueError("Protocol or revision has changed")
    for p,h in version["sources"].items():
        if sha(root/"src"/p)!=h:
            raise ValueError("Source drift: "+p)
    limits=read(root/"resources.json")
    if limits.get("activation_sha256") and limits["activation_sha256"] != sha(root/"activate.sh"):
        raise ValueError("Activation changed since the hardware pilot")
    if limits["revision"]!=version["revision"]:
        raise ValueError("Unmatched resource plan")
    return version


def decisions(root, stage):
    # Neither confirmation cohort ever feeds selection or the other cohort.
    count=STAGES.index(stage) if stage in STAGES else 4
    return {s: read(root/"verified"/(s+".json"))["decision"] for s in STAGES[:min(count,4)]}


def plan(root, stage):
    spec=read(root/"protocol.json")["design"]
    version=read(root/"source.json")
    identity=dict(revision=version["revision"],protocol=version["protocol_sha256"],
                  environment=sha(root/"activate.sh"),resources=sha(root/"resources.json"))
    cohort=stage if stage in selection.EVALUATION else "dev"
    tasks=[]
    for name,cfg in selection.configs(stage,decisions(root,stage)).items():
        for u in spec["units"][cohort]:
            key=ident(dict(cfg=cfg,unit=u,**identity))[:24]
            tasks.append(dict(method=name,cfg=cfg,unit=u,key=key))
    if len(tasks)!=SIZES[stage]:
        raise ValueError("Wrong stage capacity")
    return dict(stage=stage,tasks=tasks,**identity)


def manifest(root,stage,create=False):
    path=root/"manifests"/(stage+".json")
    expected=plan(root,stage)
    if create:
        write(path,expected,True)
    if read(path)!=expected:
        raise RuntimeError("Inconsistent manifest for "+stage)
    return expected["tasks"]


def unique(tasks):
    distinct={}
    for t in tasks:
        old=distinct.setdefault(t["key"],t)
        if old["cfg"]!=t["cfg"] or old["unit"]!=t["unit"]:
            raise ValueError("Inconsistent key")
    return list(distinct.values())


def prepare(root):
    from . import evaluation
    import torch
    torch.set_num_threads(2)
    snapshot(root)
    spec=read(root/"protocol.json")["design"]
    if spec["rule"]!=selection.RULE or spec["anchor"]!=selection.ANCHOR:
        raise ValueError("Protocol drift")
    catalog={}
    for group in spec["units"].values():
        for u in group:
            if u["rep"]!=1:
                continue
            code=str(u["seed"])
            if code in catalog:
                raise ValueError("Dataset repeated")
            f=root/"datasets"/(code+".npz")
            d=evaluation.inputs(u)
            if not f.exists():
                evaluation.save(f,**d)
            with np.load(f) as z:
                if evaluation.signature(z)!=evaluation.signature(d):
                    raise ValueError("Input mismatch "+code)
            catalog[code]=evaluation.signature(d)
    if len(catalog)!=48:
        raise ValueError("Need 48 independent data sets")
    write(root/"datasets/index.json",catalog,True)
    manifest(root,"s1",True)
    print("Prepared",len(catalog),"data sets, no test scores")


def read_valid(root,t,deep=False):
    folder=root/"fits"/t["key"]
    rec=read(folder/"result.json")
    if (not rec.get("verified") or rec["key"]!=t["key"] or rec["unit"]!=t["unit"] or rec["cfg"]!=t["cfg"]
            or rec["data_hash"]!=read(root/"datasets/index.json")[str(t["unit"]["seed"])]):
        raise ValueError("Invalid result "+t["key"])
    expected=["natural","open"] if t["cfg"]["warmup"]==STEPS else ["natural"]
    if [r["readout"] for r in rec["rows"]]!=expected:
        raise ValueError("Missing readout")
    for name,info in rec["files"].items():
        path=folder/name
        if path.stat().st_size!=info["bytes"] or (deep and sha(path)!=info["sha256"]):
            raise ValueError("Broken archive "+str(path))
    if not rec["divergence"] and not {"trace.npz","predictions.npz","checkpoint.pt"}.issubset(rec["files"]):
        raise ValueError("Missing model archive")
    return rec


def run_one(root,task,stage,index,attempt,chunk):
    from . import evaluation, engine
    import torch
    key,cfg,unit=task["key"],task["cfg"],task["unit"]
    folder=root/"fits"/key
    t0=time.monotonic()
    def report(step):
        if step%50==0 or step in (1,STEPS):
            write(folder/"progress.json",dict(step=step,updated=now(),stage=stage,shard=index,
                  attempt=attempt,elapsed_s=time.monotonic()-t0,job=os.environ.get("SLURM_JOB_ID")))
    with np.load(root/"datasets"/(str(unit["seed"])+".npz")) as stored:
        data=dict(stored)
    digest=evaluation.signature(data)
    if digest!=read(root/"datasets/index.json")[str(unit["seed"])]:
        raise RuntimeError("Dataset hash mismatch")
    report(0)
    divergence=False
    try:
        prefix=root/"prefix" if stage=="s2" or (stage=="s1" and cfg==selection.ANCHOR) else None
        net,xi,stats=engine.train(cfg,unit,data["x"],data["y"],folder,chunk=chunk,
                                  prefix_dir=prefix,progress=report)
        if net.decoder.gate_type!=cfg["gate_type"] or net.decoder.gate_scale!=cfg["gate_scale"]:
            raise ValueError("Decoder mismatch")
        rows=evaluation.evaluate(net,xi,data,folder,full=cfg["warmup"]==STEPS)
    except engine.NumericalFailure as exc:
        if not str(exc):
            raise
        stats=exc.stats.copy()
        divergence=True
        rows=[dict(success=False,reason=f"model_nonfinite_step_{exc.step}: {exc}",nonfinite=True,
                   near_constant=False,readout=mode,r2=None,mse=None,b_error="") for mode in
              (("natural","open") if cfg["warmup"]==STEPS else ("natural",))]
    filenames=["checkpoint.pt","trace.npz","architecture.json","predictions.npz"]
    files={n:dict(sha256=sha(folder/n),bytes=(folder/n).stat().st_size)
           for n in filenames if (folder/n).is_file()}
    metadata=dict(job=os.environ.get("SLURM_JOB_ID"),shard=index,attempt=attempt,
                  device=torch.cuda.get_device_name(),node=socket.gethostname(),
                  device_total_mb=round(torch.cuda.get_device_properties(0).total_memory/2**20),
                  torch_version=str(torch.__version__),cuda_version=torch.version.cuda)
    if not divergence:
        if not {"checkpoint.pt","trace.npz","predictions.npz"}.issubset(files):
            raise IOError("Incomplete terminal archive")
        with np.load(folder/"trace.npz") as tr:
            if len(tr["grad_norm"])!=STEPS or not np.isfinite(tr["grad_norm"]).all():
                raise ValueError("Malformed completed trace")
        with np.load(folder/"predictions.npz") as z:
            if z["pip"].shape!=(240,) or not np.isfinite(z["pip"]).all():
                raise ValueError("Invalid PIPs")
            for row in rows:
                mode=row["readout"]
                assert evaluation.judge(z["a_"+mode],data["ay"],data["y"])["success"]==row["success"]
                assert evaluation.test_b(z["b_"+mode],data["bf"])["r2"]==row["r2"]
    rec=dict(key=key,unit=unit,cfg=cfg,files=files,stats=stats,data_hash=digest,
             rows=rows,verified=True,metadata=metadata,divergence=divergence,finished=now())
    write(folder/"result.json",rec,True)
    read_valid(root,task)
    print(now(),stage,index,key,rows[0]["success"],flush=True)


def worker(root,stage,index,count):
    snapshot(root)
    tasks=unique(manifest(root,stage))
    if not (0<=index<count):
        raise ValueError("Invalid array slot")
    issues=[]
    initialized=False
    options=read(root/"resources.json")
    for t in tasks[index::count]:
        key=t["key"]
        folder=root/"fits"/key
        with lock(folder/".lock"):
            if (folder/"result.json").exists():
                try:
                    read_valid(root,t,deep=True)
                    continue
                except (ValueError,OSError,KeyError) as e:
                    print("Invalid prior result",key,str(e),flush=True)
                    (folder/"result.json").rename(folder/("invalid."+str(time.time_ns())+".json"))
            attempts=list(folder.glob("attempt*.json"))
            n=len(attempts)
            if n>=3:
                issues.append(key)
                continue
            chunk=options["chunk"]
            for issue in (root/"issues"/stage).glob(key+".*.json"):
                err=read(issue)
                if err.get("oom"):
                    chunk=max(1,chunk//2)
            try:
                import torch
                if not initialized:
                    torch.set_num_threads(min(4,int(os.environ.get("SLURM_CPUS_PER_TASK","4"))))
                    initialized=True
                if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
                    raise RuntimeError("Require exactly one allocated CUDA device")
                if options["gpu_model"]!=torch.cuda.get_device_name():
                    raise RuntimeError("GPU mismatch "+torch.cuda.get_device_name())
                write(folder/f"attempt{n}.json",dict(key=key,stage=stage,shard=index,attempt=n,
                      time=now(),chunk=chunk,job=os.environ.get("SLURM_JOB_ID")),True)
                run_one(root,t,stage,index,n,chunk)
            except Exception as exc:
                oom=isinstance(exc,torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
                write(root/"issues"/stage/f"{key}.{n}.json",dict(key=key,stage=stage,shard=index,
                      attempt=n,wave=int(os.environ.get('NFLOW_ATTEMPT',n)),error=repr(exc),oom=oom,chunk=chunk,when=now(),
                      job=os.environ.get("SLURM_JOB_ID"),trace=traceback.format_exc()))
                issues.append(key)
                traceback.print_exc()
                if not torch.cuda.is_available() or "GPU mismatch" in str(exc):
                    raise
            finally:
                if initialized:
                    torch.cuda.empty_cache()
    if issues:
        raise RuntimeError(f"{len(issues)} incomplete items in {stage}/{index}: {issues}")

def rows_for(root,stage,deep=False):
    tasks=manifest(root,stage)
    results={}
    missing={}
    for t in unique(tasks):
        try:
            results[t["key"]]=read_valid(root,t,deep)
        except (ValueError,OSError,KeyError) as e:
            missing[t["key"]]=str(e)
    if missing:
        write(root/"issues"/(stage+".missing.json"),missing)
        raise RuntimeError(f"{stage}: {len(missing)} missing or invalid fits. See issues/{stage}.missing.json")
    rows=[]
    for t in tasks:
        r=results[t["key"]]
        for outcome in r["rows"]:
            rows.append({**r["metadata"],**r["stats"],**t["cfg"],**t["unit"],**outcome,
                         "stage":stage,"method":t["method"],"key":t["key"],"data_hash":r["data_hash"],"divergence":r["divergence"]})
    groups={}
    for r in rows:
        u=(r["seed"],r["rep"])
        pair=groups.setdefault(u,{})
        for k in ("base_hash","order_hash","mc_hash","final_noise_hash","data_hash"):
            if r.get(k) is not None and pair.setdefault(k,r[k])!=r[k]:
                raise ValueError(("Unpaired",stage,k,u))
    if stage=="s2":
        for network in selection.NETWORKS:
            for warm in (200,300):
                for u in groups:
                    pair=[r for r in rows if (r["seed"],r["rep"])==u and r["network"]==network
                          and r["warmup"]==warm and not r["nonfinite"]]
                    for k in ("warm_param_hash","warm_adam_hash","warm_rng_hash"):
                        if len({r[k] for r in pair})>1:
                            raise RuntimeError(f"Adam fork mismatch {network}/{warm}/{u}/{k}")
    return rows


def anchor_cutoff(root,rows):
    pooled=[]
    for r in rows:
        if r["method"]!="anchor" or r["divergence"]:
            continue
        with np.load(root/"fits"/r["key"]/"trace.npz") as z:
            g=z["grad_norm"][300:]
            if g.shape!=(1700,) or not np.isfinite(g).all():
                raise ValueError("Truncated or nonfinite norm series")
            pooled.append(g)
    if not pooled:
        raise ValueError("No complete anchor gradient series, cannot determine G90")
    return float(np.quantile(np.concatenate(pooled),.9,method="linear"))


def seal(root,stage):
    snapshot(root)
    rows=rows_for(root,stage,deep=True)
    previous=decisions(root,stage)
    selection.groups(stage,rows,previous)
    choice={}
    if stage in selection.DEVELOPMENT:
        choice=selection.select(stage,rows,previous)
        if stage=="s1":
            choice["g90"]=anchor_cutoff(root,rows)
    receipt=dict(ok=True,stage=stage,signature=ident(rows),n=len(rows),
                 unique=len({r["key"] for r in rows}),decision=choice)
    write(root/"verified"/(stage+".json"),receipt,True)
    if stage in selection.DEVELOPMENT:
        targets=selection.EVALUATION if stage=="s4" else [STAGES[STAGES.index(stage)+1]]
        for target in targets:
            manifest(root,target,True)
    print(stage,"verified",receipt["n"],"rows",receipt["unique"],"unique fits",flush=True)


def finish(root):
    from . import analysis
    snapshot(root)
    all_rows=[]
    for stage in STAGES:
        receipt=read(root/"verified"/(stage+".json"))
        rows=rows_for(root,stage)
        if not receipt["ok"] or ident(rows)!=receipt["signature"]:
            raise RuntimeError("Stage changed after verification: "+stage)
        all_rows.extend(rows)
    out=root/"compact"
    out.mkdir(exist_ok=True)
    analysis.finish(all_rows,decisions(root,"finish"),out)
    for n in ("protocol.json","source.json","environment.txt","resources.json","jobs.json","activate.sh"):
        shutil.copyfile(root/n,out/n)
    for sub in ("manifests","verified","issues"):
        if (root/sub).is_dir():
            shutil.copytree(root/sub,out/sub,dirs_exist_ok=True)
    keys=sorted({r["key"] for r in all_rows})
    for k in keys:
        src=root/"fits"/k
        dest=out/"fits"/k
        dest.mkdir(parents=True,exist_ok=True)
        for n in ("result.json","predictions.npz","architecture.json","trace.npz"):
            if (src/n).exists():
                shutil.copyfile(src/n,dest/n)
    files={p.relative_to(out).as_posix():sha(p) for p in out.rglob("*") if p.is_file()}
    assert {"report.md","summary.csv","runs.csv","bootstrap.csv","memory.md","paired.png","sparsity.png"}<=set(files)
    tmp=root/"compact.tar.gz.tmp"
    with tarfile.open(tmp,"w:gz",compresslevel=4) as f:
        f.add(out,arcname="compact")
    archive=root/"compact.tar.gz"
    tmp.replace(archive)
    digest=sha(archive)
    write(root/"complete.json",dict(ok=True,sha256=digest,files=files,unique=len(keys),finished=now()))
    print("Verified archives",len(keys),archive,digest)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("action",choices=["prepare","worker","seal","finish"])
    p.add_argument("stage",nargs="?",choices=STAGES)
    p.add_argument("index",nargs="?",type=int)
    p.add_argument("count",nargs="?",type=int)
    a=p.parse_args()
    root=a.root.resolve()
    try:
        if a.action=="prepare":
            prepare(root)
        elif a.action=="worker":
            worker(root,a.stage,a.index,a.count)
        elif a.action=="seal":
            seal(root,a.stage)
        else:
            finish(root)
    except Exception as exc:
        failure=dict(stage=a.stage,action=a.action,time=now(),error=repr(exc),detail=traceback.format_exc())
        if a.action=="finish":
            failure["incomplete"]=[s for s in STAGES if not (root/"verified"/(s+".json")).exists()]
            failure["recovery"]=f'cd "{root}/src" && source ../activate.sh && python -m experiments.bnn.msi_bnn.slurm --root "{root}" recover'
            write(root/"failed.json",failure)
        else:
            write(root/"issues"/f"{a.action}-{a.stage}-{os.environ.get('SLURM_JOB_ID','local')}.json",failure)
        raise


if __name__=="__main__":
    main()
