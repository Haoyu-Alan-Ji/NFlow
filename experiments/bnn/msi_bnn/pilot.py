"""A completely separate short GPU run, including prediction, checks, timing and restart."""
import argparse
from pathlib import Path
import importlib
import json
import os
import platform
import subprocess
import sys
import time

import torch
import numpy as np

from . import engine, evaluation, selection
from .common import now, sha, units, write, read


def pilot(root,chunk=256,steps=12):
    start=time.monotonic()
    root.mkdir(parents=True,exist_ok=True)
    versions={m:getattr(importlib.import_module(m),"__version__","unknown") for m in
              ("torch","numpy","pandas","scipy","sklearn","matplotlib")}
    engine.configure_cuda()
    assert torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.version.cuda
    info=dict(start=now(),job=os.environ.get("SLURM_JOB_ID"),cuda=torch.version.cuda,
              versions=versions,python=sys.executable,python_build=platform.python_version(),
              gpu=torch.cuda.get_device_name(),compute=list(torch.cuda.get_device_capability()),
              visible=os.environ.get("CUDA_VISIBLE_DEVICES"),chunk=chunk,steps=steps,
              total_mb=torch.cuda.get_device_properties(0).total_memory/2**20)
    print(json.dumps(info),flush=True)
    card=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total",
                                  "--format=csv"],text=True)
    info["nvidia_smi"]=card
    print(card)
    p=torch.nn.Parameter(torch.eye(24,device="cuda"))
    opt=torch.optim.Adam([p],lr=.001)
    (p@p.T).square().sum().backward()
    assert torch.isfinite(p.grad).all()
    opt.step()
    assert 0<p[0,0]<1.
    del opt,p
    # Private to pilot. No production A or B is read.
    u=dict(seed=760099,a_seed=90760099,dgp="sine",rep=1,init_seed=6010101,flow_seed=6010102,
           mc_seed=6010110,final_seed=7010110)
    data=evaluation.inputs(u)
    rows=[]
    for k,cfg in [("anchor",selection.ANCHOR),("baseline",selection.ORIGINAL),
                  ("boundary",dict(selection.ANCHOR,network="boundary")),
                  ("multi",dict(selection.ANCHOR,network="multi")),
                  ("nade",dict(selection.ANCHOR,network="nade")),
                  ("reset",dict(selection.ANCHOR,reset=True)),
                  ("open",dict(selection.ANCHOR,mc=32))]:
        cfg=dict(cfg,warmup=steps if k=="open" else 4)
        folder=root/k
        def execute(callback=None):
            return engine.train(cfg,u,data["x"],data["y"],folder,steps=steps,chunk=chunk,
                                prefix_dir=root/"prefix",checkpoint_every=2,progress=callback)
        if k=="multi" and not (folder/"checkpoint.pt").exists():
            class PilotInterrupt(Exception):
                pass
            def break_at(step):
                if step==4:
                    raise PilotInterrupt()
            try:
                execute(break_at)
            except PilotInterrupt:
                pass
        t0=time.monotonic()
        net,xi,s=execute()
        if k=="multi":
            assert s["resumed_step"]>=4
        a=evaluation.evaluate(net,xi,data,folder,k=="open")
        wall=time.monotonic()-t0
        assert len(a)==1+int(k=="open") and all(not x["b_error"] for x in a)
        if k=="reset":
            assert s["prefix_reused"] or s["resumed_step"]==steps
            for attr in ("warm_param_hash","warm_rng_hash","warm_adam_hash"):
                assert rows[0][attr]==s[attr]
        if k in ("anchor","baseline","nade"):
            fresh,draws,reloaded=execute()
            assert reloaded["resumed_step"]==steps and torch.equal(draws,xi)
            assert fresh.decoder.gate_type==cfg["gate_type"] and fresh.decoder.gate_scale==cfg["gate_scale"]
            del fresh,draws
        with np.load(folder/"trace.npz") as z:
            seconds=z["step_s"]
            tail=seconds[5:]
            assert np.isfinite(z["grad_norm"]).all() and np.isfinite(seconds).all()
        row=dict(label=k,wall_s=wall,steady_p90_s=float(np.quantile(tail,.9)),
                 checkpoint_bytes=(folder/"checkpoint.pt").stat().st_size,**s)
        rows.append(row)
        print(k,row["steady_p90_s"],s["peak_gpu_mb"],s["peak_reserved_mb"],wall,flush=True)
        del net,xi
        torch.cuda.empty_cache()
    assert len({r["base_hash"] for r in rows})==1
    for field in ("order_hash","mc_hash","final_noise_hash"):
        assert len({r[field] for r in rows})==1
    info.update(measured=rows,elapsed_s=time.monotonic()-start,finished=now())
    if os.name=="posix":
        import resource
        info["rss_mb"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    fraction=max(max(r["peak_gpu_mb"],r["peak_reserved_mb"]) for r in rows)/info["total_mb"]
    if fraction>.70:
        raise RuntimeError(f"Insufficient memory margin {fraction}")
    info.update(peak_fraction=fraction,ok=True)
    write(root/"pilot.json",info,True)
    print("PILOT OK",root,sha(root/"pilot.json"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--chunk",type=int,default=256)
    pilot(**vars(parser.parse_args()))
