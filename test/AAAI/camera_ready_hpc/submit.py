"""Submit and verify exactly the Slurm work described by the frozen manifest."""
import argparse
import csv
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

def call(argv):
    result=subprocess.run(argv,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(f"{shlex.join(argv)}: {result.stderr.strip()} {result.stdout.strip()}")
    return result.stdout.strip()

def submit(root):
    plan=json.loads((root/"manifests/plan.json").read_text())
    jobscript=str(root/"snapshot/test/AAAI/camera_ready_hpc/job.sh")
    registry=root/"manifests/submissions.csv"
    jobs=[]
    nodes=call(["sinfo","-N","--noheader","--format=%P|%m|%l|%a"])
    (root/"manifests/partition_capacity.psv").write_text(nodes+"\n")
    def resources(kind, setting):
        if setting=="p_gt_n":
            mem, hours=256,24
        elif kind=="mh":
            mem,hours=128,48
        elif setting in ("weak_signal","low_snr","logistic_raw_scale"):
            mem,hours=96,48
        else:
            mem,hours=64,36
        eligible=set()
        for line in nodes.splitlines():
            part,capacity,limit,availability=(s.strip() for s in line.split("|"))
            if availability!="up" or not capacity.rstrip("+").isdigit() or int(capacity.rstrip("+"))<mem*1024:
                continue
            if limit!="infinite":
                days,_,clock=limit.rpartition("-")
                fields=[int(n) for n in clock.split(":")]
                seconds=int(days or 0)*86400 + sum(n*60**i for i,n in enumerate(reversed(fields)))
                if seconds < hours*3600:
                    continue
            eligible.add(part.rstrip("*"))
        general=[n for n in ("msismall","amdsmall","agsmall","amd512","msibigmem","amd2tb","ag2tb") if n in eligible]
        if not general:
            raise RuntimeError(f"No general CPU partition offers {mem} GiB and {hours} hours for {kind}/{setting}")
        return ["--cpus-per-task=8",f"--mem={mem}G",f"--time={hours}:00:00","--partition="+",".join(general)]
    def enqueue(kind,setting,n,resources,dependency=None):
        logs=str(root/"logs"/("%x-%j.log" if kind=="final" else "%x-%A_%a.log"))
        name=f"nfcr-{kind}-{setting}"
        cmd=["sbatch","--parsable","--hold","--chdir="+str(root/"snapshot"),"--open-mode=append",
             "--job-name="+name,"--output="+logs,"--error="+logs,"--nodes=1","--ntasks=1",*resources]
        if kind!="final":
            cmd+=["--array=0-"+str(n-1)+("%12" if n>1 else "")]
        if dependency:
            cmd+=["--kill-on-invalid-dep=yes","--dependency=afterany:"+dependency]
        if kind=="mh":
            cmd+=["--requeue"]
        if kind=="final":
            cmd+=["--mail-type=END,FAIL"]
            email=root/"manifests/notify_email.txt"
            if email.exists():
                cmd+=["--mail-user="+email.read_text().strip()]
        cmd += [jobscript,str(root),kind,setting]
        ident=call(cmd).split(';')[0]
        if not ident.isdigit():
            raise RuntimeError(f"Unexpected sbatch response {ident}")
        item=dict(kind=kind,setting=setting,job_id=ident,task_count=n,log_pattern=logs.replace("%x",name),command=shlex.join(cmd))
        jobs.append(item)
        with registry.open("a",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(item))
            if f.tell()==0: writer.writeheader()
            writer.writerow(item)
        print(f"ACCEPTED {kind} {setting} {n} {ident}",flush=True)
        return ident

    if registry.exists():
        raise FileExistsError(f"Refusing duplicate submission: {registry}")
    try:
        for g in plan["settings"]:
            s=g["setting"]
            n=len(g["seeds"])
            kind="real" if n==1 else "simulation"
            ident=enqueue(kind,s,n,resources(kind,s))
            # The seed-400 array element produces the data used by the eight MH chains.
            enqueue("mh",s,1,resources("mh",s),ident+"_0")
        ids=[x["job_id"] for x in jobs]
        enqueue("final","summary",1,["--cpus-per-task=1","--mem=16G","--time=12:00:00"],":".join(ids))
    except Exception:
        # Only this submission's never-released batch is cancelled on partial submission.
        if jobs: subprocess.run(["scancel",*[x["job_id"] for x in jobs]])
        raise
    for j in jobs:
        call(["scontrol","release",j["job_id"]])
    ids=",".join(j["job_id"] for j in jobs)
    expected={ (j["job_id"],str(i)) for j in jobs if j["kind"]!="final" for i in range(j["task_count"]) }
    for _ in range(20):
        queue=call(["squeue","--array","--noheader","--jobs="+ids,"--format=%F|%K|%T|%R"])
        (root/"monitoring/initial_queue.psv").write_text(queue+"\n")
        states={(p[0],p[1]):p[2] for line in queue.splitlines() if len(p:=line.strip().split("|"))==4}
        if expected.issubset(states) and all(states[k] in {"PENDING","RUNNING","CONFIGURING","COMPLETING"} for k in expected):
            break
        time.sleep(2)
    else:
        # Jobs may have finished before the queue query; keep IDs and start monitoring either way.
        print(f"INITIAL_QUEUE_INCOMPLETE {len(expected.intersection(states))}/{len(expected)}",flush=True)
        return
    from collections import Counter
    print("QUEUE_CONFIRMED",len(expected),dict(Counter(states[k] for k in expected)),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    submit(p.parse_args().root.resolve())
