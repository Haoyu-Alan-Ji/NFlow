"""Posterior diagnostics over all eight unthinned, post-warmup hard-DSS chains."""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def traces(path, names, beta, first_control, chains, chunk_size, warmup, setting, seed):
    if beta.size:
        indices = [int(np.argmax(abs(beta))), int(np.flatnonzero(beta == 0)[0])]
        labels = ["Active", "Inactive"]
    else:
        indices, labels = [0, first_control], ["Original", "Negative control"]
    p = len(names)
    iterations = len(chains[0])*chunk_size
    # For large extensions, bound graphics size; raw traces are complete.
    stride = max(1, iterations//50_000)
    fig, axes = plt.subplots(4, len(chains), sharex=True, sharey="row", figsize=(16,7))
    for col, segments in enumerate(chains):
        ys = [[] for _ in range(4)]
        time_axis = []
        for k, raw in enumerate(segments):
            offset = (-k*chunk_size) % stride
            keep = np.arange(offset, chunk_size, stride)
            x = raw[keep]
            w0 = x[:, -1]
            for j, index in enumerate(indices):
                ys[j].append(np.where(x[:,p+index] > w0,x[:,index],0.))
            ys[2].append(w0)
            ys[3].append((x[:,p:2*p] > w0[:,None]).sum(axis=1))
            time_axis.append(k*chunk_size+1+keep)
        for j, values in enumerate(ys):
            ax = axes[j,col]
            ax.axvspan(1,warmup,color="#e0e5e8")
            ax.plot(np.concatenate(time_axis),np.concatenate(values),color="#204f63",lw=.35)
        axes[0,col].set_title(f"Chain {col+1}")
    for ax, label in zip(axes[:,0],[f"{s}\n{names[i]}" for s,i in zip(labels,indices)]
                          + ["Threshold","Model size"]):
        ax.set_ylabel(label)
    fig.suptitle(f"{setting}, seed {seed} · hard-DSS MH · {iterations:,} iterations per chain")
    fig.supxlabel("Iteration")
    fig.tight_layout()
    fig.savefig(path,dpi=140)
    plt.close(fig)
    return [i+1 for i in indices], stride


def coordinates(chains, names, skip, chunk_size):
    p=len(names)
    kept=[segments[skip:] for segments in chains]
    ndraw=len(kept[0])*chunk_size
    # Stream coordinate groups from memory mapped raw files to R posterior.
    def block(cols):
        return np.stack([np.concatenate([part[:,cols] for part in segments]) for segments in kept])
    threshold=block(-1)
    sizes=np.zeros(threshold.shape,dtype=np.int32)
    width=max(1,min(8, 32_000_000//(len(kept)*ndraw*8)))
    for start in range(0,p,width):
        end=min(start+width,p)
        v=block(slice(start,end))
        w=block(slice(start+p,end+p))
        active=w>threshold[:,:,None]
        sizes+=active.sum(axis=2,dtype=np.int32)
        for j in range(end-start):
            for group,draws in [("beta",np.where(active[:,:,j],v[:,:,j],0.)),
                                ("V",v[:,:,j]),("W",w[:,:,j])]:
                yield (group,start+j+1,names[start+j]),draws
    yield ("W0",None,"shared threshold"),threshold
    yield ("model_size",None,"model size"),sizes


def assess(out, proto, data_path, paths, timings, chunk, warmup):
    started=time.perf_counter()
    stamp=datetime.now(timezone.utc).isoformat()
    p=proto["p"]
    steps=chunk*len(paths)
    initial=proto["initial_iterations"]
    nchains=proto["chains"]
    assert warmup % chunk == 0 and steps > warmup
    with np.load(data_path,allow_pickle=False) as data:
        names=data["feature_names"].astype(str).tolist()
        beta_true=data["beta_true"]
        first_control=int(data["noise_start"])
    if len(names)!=p:
        raise ValueError("Feature names do not match latent coordinate dimensions")
    chains=[[np.memmap(folder/f"chain_{c}.bin",dtype="<f8",mode="r",
                        shape=(chunk,2*p+1)) for folder in paths] for c in range(1,nchains+1)]
    root=Path(__file__).resolve().parents[3]
    rdiag=root/"data/ratflow/camera_ready_preflight_seed400/diagnostics/posterior.R"
    tmp=out/"posterior.csv"
    cmd=["Rscript","--vanilla",str(rdiag),str(steps-warmup),str(nchains),str(3*p+2),str(tmp)]
    keys=[]
    with (out/"posterior.log").open("wb") as log, subprocess.Popen(
            cmd,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT) as proc:
        try:
            for key,samples in coordinates(chains,names,warmup//chunk,chunk):
                keys.append(key)
                proc.stdin.write(np.ascontiguousarray(samples,dtype="<f8").tobytes())
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"R posterior diagnostics failed; see {out}/posterior.log")
    metrics=pd.read_csv(tmp)
    if len(metrics)!=len(keys):
        raise RuntimeError("R diagnostics returned the wrong number of coordinates")
    descriptive=pd.DataFrame(keys,columns=["quantity","index_1based","feature"])
    descriptive["index_1based"]=descriptive.index_1based.astype("Int64")
    frame=pd.concat([descriptive,metrics],axis=1)
    parallel=sum(t["parallel_wall_s"] for t in timings)
    # Preserve both parallel elapsed-time and serial-equivalent denominators.
    records=[item for t in timings for item in t["chains"]]
    per_chain=[]
    for c in range(1,nchains+1):
        group=[r for r in records if r["chain"]==c]
        wall=sum(r["wall_s"] for r in group)
        per_chain.append(dict(chain=c,seed=group[0]["seed"],iterations=steps,wall_seconds=wall,
            user_cpu_s=sum(r["cpu_user_s"] for r in group),
            system_cpu_s=sum(r["cpu_system_s"] for r in group),
            kernel_wall_s=sum(r["kernel_wall_s"] for r in group),
            kernel_cpu_s=sum(r["kernel_cpu_s"] for r in group),
            peak_rss_bytes=max(r["peak_rss_bytes"] for r in group),
            accepted=sum(r["accepted"] for r in group),proposals=sum(r["proposals"] for r in group)))
    for c in per_chain:
        c["acceptance"]=c["accepted"]/c["proposals"]
    chain_table=pd.DataFrame(per_chain)
    chain_table.to_csv(out/"chain_times.csv",index=False)
    serial=float(chain_table.wall_seconds.sum())
    for kind in ("bulk","tail"):
        ess=frame[f"{kind}_ess"].where(frame[f"{kind}_ess"]>0)
        frame[f"{kind}_ess_per_second"]=ess/parallel
        frame[f"seconds_per_{kind}_ess"]=parallel/ess
        frame[f"serial_seconds_per_{kind}_ess"]=serial/ess
    frame.to_csv(out/"coordinates.csv",index=False)
    tmp.unlink()
    # A pooled-constant decoded coefficient has no estimable rank statistic.
    # Record it explicitly and check its underlying continuous V and W regardless.
    primary=frame[frame.quantity.isin(["beta","W0","model_size"])]
    exclude=frame.quantity.isin(["beta","model_size"]) & frame.constant_pooled
    eligible=frame.loc[~exclude]
    bad=eligible[(~np.isfinite(eligible.rhat)) | (~np.isfinite(eligible.bulk_ess)) |
                 (~np.isfinite(eligible.tail_ess)) | (eligible.rhat>1.01) |
                 (eligible.bulk_ess<400) | (eligible.tail_ess<400)]
    bad.to_csv(out/"extension_coordinates.csv",index=False)
    def finite_stat(s, fn):
        vals=s[np.isfinite(s)]
        return fn(float(v) for v in vals) if len(vals) else None
    indices, stride=traces(out/"traces.png",names,beta_true,first_control,chains,chunk,warmup,
                           proto["setting"],proto["seed"])
    recent=timings[-initial//chunk:]
    stats=dict(setting=proto["setting"],seed=proto["seed"],started_utc=stamp,
        chains=nchains,initial_iterations=initial,iterations_per_chain=steps,warmup_per_chain=warmup,
        retained_per_chain=steps-warmup,thinning=1,extension_required=steps>initial or not bad.empty,
        converged=bad.empty,extension_sweeps_per_chain=steps-initial,
        extension_reason=None if bad.empty else f"{len(bad)} coordinates missed the thresholds; see extension_coordinates.csv",
        limits=dict(max_rhat=1.01,min_bulk_ess=400,min_tail_ess=400),
        diagnostic_coordinates="V,W,beta shared threshold and model size (pooled-constant decoded quantities flagged)",
        pooled_constant_decoded_count=int(exclude.sum()),undefined_eligible=int(eligible[["rhat","bulk_ess","tail_ess"]].isna().any(axis=1).sum()),
        max_rhat=finite_stat(eligible.rhat,max),min_bulk_ess=finite_stat(eligible.bulk_ess,min),
        min_tail_ess=finite_stat(eligible.tail_ess,min),primary_max_rhat=finite_stat(primary.rhat,max),
        primary_min_bulk_ess=finite_stat(primary.bulk_ess,min),primary_min_tail_ess=finite_stat(primary.tail_ess,min),
        min_bulk_ess_per_second=finite_stat(eligible.bulk_ess_per_second,min),
        min_tail_ess_per_second=finite_stat(eligible.tail_ess_per_second,min),
        max_seconds_per_bulk_ess=finite_stat(eligible.seconds_per_bulk_ess,max),
        max_seconds_per_tail_ess=finite_stat(eligible.seconds_per_tail_ess,max),
        mean_acceptance=float(chain_table.acceptance.mean()),one_chain_wall_mean_s=serial/nchains,
        eight_chain_parallel_wall_s=parallel,serial_equivalent_wall_s=serial,
        chain_cpu_s=float(chain_table.user_cpu_s.sum()+chain_table.system_cpu_s.sum()),
        allocated_chain_core_seconds=parallel*nchains,peak_chain_rss_bytes=int(chain_table.peak_rss_bytes.max()),
        last_round_start_iteration=steps-initial,last_round_end_iteration=steps,
        last_round_eight_chain_parallel_wall_s=sum(t["parallel_wall_s"] for t in recent),
        last_round_serial_equivalent_s=sum(r["wall_s"] for t in recent for r in t["chains"]),
        extension_parallel_wall_s=sum(t["parallel_wall_s"] for t in timings[initial//chunk:]),
        trace_indices_1based=indices,trace_display_stride=stride,diagnostic_wall_s=time.perf_counter()-started,
        scheduler_job=os.environ.get("SLURM_JOB_ID"))
    return stats
