"""Run the complete allocated seed, recording every phase in its own attempt."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import socket
import subprocess
import sys
import time
import traceback

from .plan import save

PKG="test.AAAI.camera_ready_hpc."
def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def phase(name, module, taskfile, output, history, common, **inputs):
    cmd=[sys.executable,"-B","-m",PKG+module,"--task",str(taskfile),"--out",str(output)]
    for key,path in inputs.items():
        cmd.extend(["--"+key,str(path)])
    timing=history/(name+".time")
    data={**common,"phase":name,"command":shlex.join(cmd),"start_utc":utc(),"output":str(output),
          "task_configuration":str(taskfile),"log":str(history/(name+".log"))}
    save(history/(name+".json"),data)
    start=time.monotonic()
    with (history/(name+".log")).open("w") as out:
        process=subprocess.Popen(["/usr/bin/time","-o",str(timing),"-f","%U %S %M",*cmd],
                                 stdout=out,stderr=subprocess.STDOUT)
        data["time_wrapper_pid"]=process.pid
        status=process.wait()
    elapsed=time.monotonic()-start
    data.update(wall_s=elapsed,end_utc=utc(),exit_code=status,allocated_core_seconds=elapsed*common["allocated_cores"])
    stats=timing.read_text().splitlines() if timing.exists() else []
    if stats and len(stats[-1].split())==3:
        user,system,rss=stats[-1].split()
        data.update(user_cpu_s=float(user),system_cpu_s=float(system),peak_rss_kib=int(rss))
    save(history/(name+".json"),data)
    if status!=0:
        error=RuntimeError(f"{name} exit {status}: see {history/(name+'.log')}")
        error.status=status
        raise error

def task_config(row,seed,plan):
    scientific={k:v for k,v in row.items() if not k.endswith("_seed400") and not k.startswith("seed400_") and not k.endswith("_source")}
    fingerprint={"model":scientific,"template_sha256":hashlib.sha256(Path(row["fit_config_source"]).read_bytes()).hexdigest(),
                 "matrix_sha256":plan["matrix_sha256"],"historical_source_revision":plan["snapshot"]["scientific_commit"]}
    return {"setting":row["setting_id"],"method":row["method_id"],"seed":seed,"row":row,"split_seed":12345,
            "configuration_id":hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest(),
            "matrix_sha256":plan["matrix_sha256"],"git_commit":plan["snapshot"]["git_commit"]}

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("kind",choices=["simulation","real","mh"])
    cli.add_argument("setting")
    args=cli.parse_args()
    root=args.root.resolve()
    plan=json.loads((root/"manifests/plan.json").read_text())
    group=next(s for s in plan["settings"] if s["setting"]==args.setting)
    index=int(os.environ["SLURM_ARRAY_TASK_ID"])
    seed=400 if args.kind=="mh" else group["seeds"][index]
    cell=root/"runs"/args.setting/f"seed_{seed}"
    output=root/"mh"/args.setting/f"seed_{seed}" if args.kind=="mh" else cell
    attempt_base=output/"attempts"
    attempt_base.mkdir(exist_ok=True,parents=True)
    job=os.environ["SLURM_JOB_ID"]
    attempt=attempt_base/f"{os.environ['SLURM_ARRAY_JOB_ID']}_{index}_{job}_{time.time_ns()}"
    previous=sorted(attempt_base.iterdir(),key=lambda p:p.stat().st_mtime)
    if (output/("summary.json" if args.kind=="mh" else "accepted.json")).exists():
        raise RuntimeError("An accepted result already exists; refusing to overwrite it")
    reason=os.environ.get("NFLOW_RERUN_REASON","")
    if previous and args.kind!="mh" and not reason:
        raise RuntimeError("A previous attempt exists. Supply NFLOW_RERUN_REASON for a deliberate retry.")
    if previous and args.kind=="mh" and not reason:
        last=previous[-1]/"status.json"
        if not last.is_file() or json.loads(last.read_text()).get("state")!="continuation":
            raise RuntimeError("Unexpected MH retry. Record NFLOW_RERUN_REASON before restarting.")
        reason="Continue the same chains with their saved state and RNG after wall-time rollover"
    history=attempt/"phases"
    history.mkdir(parents=True)
    cpu_model=next((x.partition(':')[2].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),platform.machine())
    env={k:v for k,v in os.environ.items() if k.startswith('SLURM_') and k not in ('SLURM_JOB_JWT','SLURM_JWT')}
    common=dict(setting=args.setting,seed=seed,split_seed=12345,hostname=socket.gethostname(),cpu_model=cpu_model,device="cpu",gpu_memory=None,
                allocated_cores=int(env["SLURM_CPUS_PER_TASK"]),allocated_memory=env.get("SLURM_MEM_PER_NODE",env.get("SLURM_MEM_PER_CPU","")),
                job_id=job,array_job_id=env["SLURM_ARRAY_JOB_ID"],array_index=index,git_commit=plan["snapshot"]["git_commit"],matrix_sha256=plan["matrix_sha256"],
                environment_record=str(root/"manifests/environment.txt"))
    info=dict(**common,start_utc=utc(),retry_reason=reason or None,prior_attempts=[str(p.relative_to(root)) for p in previous],
              submission_command=shlex.join(sys.argv),slurm=env,pid=os.getpid(),state="running")
    save(attempt/"status.json",info)
    method_tasks={}
    for method,row in group["rows"].items():
        spec=task_config(row,seed,plan)
        method_tasks[method]=attempt/(method+".json")
        save(method_tasks[method],spec)
    data=attempt/"data/data.npz"
    try:
        if args.kind=="mh":
            data=json.loads((cell/"data_location.json").read_text())["data"]
            phase("mh","mh",method_tasks["rat"],output,history,common,data=root/data)
        else:
            task=method_tasks["rat"]
            phase("data","data",task,attempt/"data",history,common)
            save(cell/"data_location.json",{"data":str(data.relative_to(root)),"attempt":str(attempt.relative_to(root))})
            ref=attempt/"reference"
            phase("reference","reference",task,ref,history,common,data=data)
            # The destination model uses its own seed's frozen MFVB fit for the two transfer designs.
            for method in ["mfvb",*(m for m in group["rows"] if m!="mfvb")]:
                fit=attempt/"methods"/method/"fit"
                donor={"donor":attempt/"methods/mfvb/fit"} if method=="rat" and args.setting in {"p_gt_n","gse32448"} else {}
                phase("fit_"+method,"vi",method_tasks[method],fit,history,common,data=data,**donor)
                phase("score_"+method,"score",method_tasks[method],fit.parent/"score",history,common,data=data,fit=fit,reference=ref)
            save(cell/"accepted.json",{"attempt":str(attempt.relative_to(root)),"seed":seed,"job_id":job,"accepted_utc":utc(),"methods":list(group["rows"])})
        info.update(state="completed",end_utc=utc())
        save(attempt/"status.json",info)
        return 0
    except Exception as error:
        continuation=args.kind=="mh" and getattr(error,'status',None)==75
        info.update(state="continuation" if continuation else "failed",end_utc=utc(),failure_reason=str(error),traceback=traceback.format_exc())
        save(attempt/"status.json",info)
        print(info["traceback"],file=sys.stderr)
        return 75 if continuation else 1

if __name__=="__main__":
    sys.exit(main())
