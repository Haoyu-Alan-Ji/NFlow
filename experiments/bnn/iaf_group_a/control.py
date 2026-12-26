"""Local Windows launcher, resumable single-GPU worker and read-only status."""
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

import psutil

from ..msi_bnn import common as c
from . import plan
from .plan import RUN, ROOT, OUT, WORK, MODULE

LOG = ROOT/"train.log"


def read(path):
    try:
        obj=c.read(path)
        return obj if isinstance(obj,dict) else {}
    except (ValueError,OSError):
        return {}


@contextmanager
def exclusive(path):
    """Crash-released file lock, independent of the lifetime of any terminal."""
    with path.open("a+b") as f:
        if not path.stat().st_size:
            f.write(b"1")
            f.flush()
        f.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another worker or launcher already holds "+str(path)) from exc
        yield


def env():
    return dict(os.environ, PYTHONPATH=str(Path(os.environ["TEMP"])/"nflow-cu121-hidden"),
                PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                MKL_THREADING_LAYER="SEQUENTIAL", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                OPENBLAS_NUM_THREADS="4", PYTHONIOENCODING="utf-8")


def preflight():
    """Validate a self-contained snapshot before drawing the one formal data set."""
    if (ROOT/"manifest.json").exists():
        raise RuntimeError("This batch is frozen. Use resume.")
    meta=plan.freeze_source()
    command=[sys.executable,"-B","-X","utf8","-u","-m",MODULE+".control","accept"]
    c.write(ROOT/"preflight.json",dict(command=command,cwd=str(ROOT/"source"),revision=meta["revision"]))
    path=ROOT/"acceptance.log"
    with path.open("w",encoding="utf-8") as fp:
        proc=subprocess.run(command,cwd=ROOT/"source",env=env(),stdout=fp,stderr=subprocess.STDOUT)
    print(path.read_text(encoding="utf8")[-2800:])
    proc.check_returncode()


def accept():
    import unittest
    from . import engine
    if plan.HERE!=ROOT/"source" or (ROOT/"manifest.json").exists():
        raise RuntimeError("Run preflight from the checkout")
    version=plan.verify_source()
    hw=plan.device()
    print("Device",hw,flush=True)
    print("Snapshot",version["revision"],"verified prior",version["previous"],flush=True)
    suites=unittest.defaultTestLoader.discover("test/bnn",pattern="test_iaf_group_a*.py",top_level_dir=".")
    result=unittest.TextTestRunner(verbosity=2).run(suites)
    if not result.testsRun or result.skipped or not result.wasSuccessful():
        raise RuntimeError("Required acceptance tests failed or skipped")
    pilot=engine.pilot()
    if (not pilot["ok"] or len(pilot["small"])!=11 or len(pilot["full"])<3
            or any(hw["tf32"]) or not hw["deterministic"]):
        raise RuntimeError("Invalid pilot or arithmetic settings")
    c.write(ROOT/"pilot.json",pilot)
    c.write(ROOT/"accepted.json",dict(ok=True,tests=result.testsRun,device=hw,
              revision=version["revision"],finished=c.now(),pilot_sha256=c.sha(ROOT/"pilot.json")))
    plan.freeze_run()


def alive(stamp):
    try:
        p=psutil.Process(int(stamp["pid"]))
        return abs(p.create_time()-stamp["created"])<.05 and p.is_running() and p.status()!=psutil.STATUS_ZOMBIE
    except (psutil.Error,KeyError,TypeError,ValueError):
        return False


def terminal(task,deep=False):
    path=ROOT/"fits"/task["key"]
    r=read(path/"result.json")
    if not r or any(r.get(k)!=v for k,v in task.items()):
        return None
    try:
        if (r["digest"]!=c.ident({k:v for k,v in r.items() if k!="digest"})
                or r["steps"]!=r["adam_steps"] or not 0<=r["steps"]<=2000 or r["mc"]!=256):
            return None
        if r["nonfinite"] is True:
            return r if r["reason"] and r["draws"]==0 and r["failure_step"] else None
        final=path/"final.npz"
        if (r["nonfinite"] is not False or r["steps"]!=2000 or r["draws"]!=500
                or final.stat().st_size!=r["bytes"] or (deep and c.sha(final)!=r["sha256"])):
            return None
        if [q["layer"] for q in r["diagnostics"] if q["step"]==2000]!=task["cfg"]["structured"]:
            return None
        return r
    except (TypeError,KeyError,OSError,ValueError):
        return None


def cleanup(folder):
    for name in ("checkpoint.pt","checkpoint.pt.tmp"):
        (folder/name).unlink(missing_ok=True)


def finish_task(task,result):
    import numpy as np
    folder=ROOT/"fits"/task["key"]
    row=dict(result,**task,finished=c.now())
    if not row["nonfinite"]:
        path=folder/"final.npz"
        with np.load(path,allow_pickle=False) as f:
            for k,shape in dict(xi=(500,4703),logq=(500,),pred_a=(1000,),active=(500,240)).items():
                a=f[k]
                if a.shape!=shape or not np.isfinite(a).all():
                    raise ValueError("Invalid array: "+k)
            xi,active=f["xi"],f["active"]
            expected=xi[:,4461:4701]>np.repeat(xi[:,4701:],(200,40),axis=1)
            if active.dtype!=bool or not np.array_equal(active,expected):
                raise ValueError("Structural event mismatch")
        row.update(sha256=c.sha(path),bytes=path.stat().st_size)
    row["digest"]=c.ident(row)
    c.write(folder/"result.json",row)
    if not terminal(task,deep=True):
        raise ValueError("Unverified fit "+task["key"])
    cleanup(folder)


def completion(manifest,records):
    receipt=read(ROOT/"complete.json")
    if not receipt or len(records)!=55 or not all(records):
        return False
    try:
        check=c.read(ROOT/"recomputed.json")
        chosen=c.read(ROOT/"selection.json")["choices"]
        return (receipt["ok"] is True and check["ok"] is True
            and check["runs"]==55 and check["selections"]==len(chosen)==11 and check["contrasts"]==16
            and len({t["key"] for t in manifest["tasks"]})==55
            and {r["id"] for r in chosen}=={t["cfg"]["id"] for t in manifest["tasks"]}
            and receipt["records"]==c.ident([r["digest"] for r in records])
            and receipt["selection"]==c.sha(ROOT/"selection.json")
            and receipt["recomputed"]==c.sha(ROOT/"recomputed.json")
            and receipt["manifest"]==c.sha(ROOT/"manifest.json")
            and {"report.md","contrasts.csv","runs.csv","best_of_5.csv"}<=check["files"].keys()
            and all(c.sha(OUT/n)==h for n,h in check["files"].items()))
    except (KeyError,ValueError,OSError,TypeError):
        return False


def pulse(phase,**fields):
    c.write(ROOT/"progress.json",dict(phase=phase,updated=c.now(),pid=os.getpid(),**fields))


def incident(task=None):
    path=ROOT/"issues"/f"{time.time_ns()}.json"
    c.write(path,dict(when=c.now(),key=task and task["key"],error=traceback.format_exc()[-2800:]))
    traceback.print_exc()


def train(manifest):
    import numpy as np
    import torch
    from . import engine,analysis,notes
    with np.load(ROOT/"dataset.npz",allow_pickle=False) as f:
        features={k:f[k] for k in ("x","y","ax")}
    tasks=manifest["tasks"]
    for i,t in enumerate(tasks):
        folder=ROOT/"fits"/t["key"]
        if terminal(t,deep=True):
            cleanup(folder)
            continue
        if (ROOT/"selection.json").exists():
            raise RuntimeError("Result changed after selection. Keep the locked choices and inspect "+t["key"])
        cfg,rep=t["cfg"],t["unit"]["rep"]
        def beat(step):
            pulse("training",key=t["key"],id=cfg["id"],rep=rep,name=cfg["name"],step=step,
                  elapsed_s=time.monotonic()-start,number=i+1)
        for trial in range(2):
            start=time.monotonic()
            beat(0)
            print(c.now(),i+1,t["key"],cfg["id"],cfg["name"],rep,"attempt",trial+1,flush=True)
            try:
                stats=engine.fit(cfg,t["unit"],features,folder,progress=beat)
                finish_task(t,stats)
                print(c.now(),"verified",t["key"],stats["steps"],stats["reason"],flush=True)
                break
            except Exception:
                if trial:
                    raise
                incident(t)
                if terminal(t,deep=True):
                    cleanup(folder)
                    break
                gc.collect()
                torch.cuda.empty_cache()
                time.sleep(3)
    pulse("selection")
    records=[terminal(t,deep=True) for t in tasks]
    if not all(records):
        raise RuntimeError("Some fits failed integrity checks")
    OUT.mkdir(parents=True,exist_ok=True)
    def predict(xi,bx):
        if not (ROOT/"selection.json").is_file():
            raise RuntimeError("A choices must be locked first")
        pulse("scoring")
        return engine.predict(xi,bx)
    analysis.finish(ROOT,OUT,predict)
    pulse("recompute")
    analysis.recompute(ROOT,OUT)
    receipt=dict(ok=True,finished=c.now(),records=c.ident([r["digest"] for r in records]),
                 selection=c.sha(ROOT/"selection.json"),recomputed=c.sha(ROOT/"recomputed.json"),
                 manifest=c.sha(ROOT/"manifest.json"))
    c.write(ROOT/"complete.json",receipt)
    if not completion(manifest,records):
        raise RuntimeError("Report verification failed")
    notes.update(done=True)
    pulse("completed")
    print(c.now(),"Verified 55 fits and 11 A selections.",OUT/"report.md",flush=True)


def worker():
    if plan.HERE!=ROOT/"source":
        raise RuntimeError("Use resume to run the frozen source")
    with exclusive(ROOT/"worker.lock"):
        stamp=dict(pid=os.getpid(),created=psutil.Process().create_time(),started=c.now())
        c.write(ROOT/"process.json",stamp)
        pulse("starting")
        try:
            m=plan.checked_manifest()
            hardware=plan.device()
            print(c.now(),"worker",stamp,hardware,flush=True)
            reference=c.read(ROOT/"accepted.json")["device"]
            for key in ("executable","python","torch","cuda","numpy","tf32","deterministic","device"):
                if hardware[key]!=reference[key]:
                    raise RuntimeError("Environment changed since preflight: "+key)
            from . import notes
            notes.update(done=False)
            train(m)
        except BaseException:
            incident()
            pulse("interrupted")
            raise


def resume():
    if plan.HERE!=WORK or os.name!="nt":
        raise RuntimeError("Use the Windows checkout to launch")
    with exclusive(ROOT/"launch.lock"):
        manifest=plan.checked_manifest()
        stamp=read(ROOT/"process.json")
        if alive(stamp):
            print("Already running",stamp["pid"])
            return
        records=[terminal(t,deep=True) for t in manifest["tasks"]]
        if completion(manifest,records):
            print("Complete",OUT/"report.md")
            return
        cmd=[sys.executable,"-B","-X","utf8","-u","-m",MODULE+".control","worker"]
        procenv=env()
        with LOG.open("ab",buffering=0) as stream:
            child=subprocess.Popen(cmd,cwd=ROOT/"source",env=procenv,stdin=subprocess.DEVNULL,
                    stdout=stream,stderr=subprocess.STDOUT,close_fds=True,
                    creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP)
        c.write(ROOT/"launch.json",dict(pid=child.pid,created=c.now(),cwd=str(ROOT/"source"),
                command=cmd,overlay=procenv["PYTHONPATH"],log=str(LOG)))
        for i in range(150):
            stamp=read(ROOT/"process.json")
            if stamp.get("pid")==child.pid and alive(stamp):
                print("Local worker",stamp["pid"],"started",stamp["started"],LOG)
                return
            if child.poll() is not None:
                raise RuntimeError("Worker exited during launch. Check "+str(LOG))
            time.sleep(.1)
        raise RuntimeError("Worker has not acknowledged launch. Check status before resuming.")


def remaining(records,progress):
    seconds=[r["wall_s"] for r in records if r and not r["nonfinite"]]
    left=len(records)-sum(bool(r) for r in records)
    if not left:
        return "待汇总复算"
    if seconds:
        est=statistics.mean(seconds)
    elif progress.get("step",0)>=50:
        est=2000*progress["elapsed_s"]/progress["step"]
    else:
        return "步数不足，暂不估计"
    used=progress.get("step",0)/2000 if progress.get("phase")=="training" else 0.
    return f"约 {max(0.,left-used)*est/60:.1f} 分钟，按当前速度外推，不含中断和汇总"


def status():
    m=read(ROOT/"manifest.json")
    if not m:
        print(RUN,"尚未冻结，请检查验收记录",ROOT/"acceptance.log")
        return
    stamp=read(ROOT/"process.json")
    p=read(ROOT/"progress.json")
    records=[terminal(t) for t in m["tasks"]]
    # At completion verify all saved draw files in addition to the tables.
    if records and all(records):
        records=[terminal(t,deep=True) for t in m["tasks"]]
    valid=[r for r in records if r]
    issues=sorted((ROOT/"issues").glob("*.json"))
    active=alive(stamp)
    heartbeat=datetime.fromisoformat(p["updated"]) if p.get("updated") else None
    gap=(datetime.now(timezone.utc)-heartbeat).total_seconds() if heartbeat else None
    complete=completion(m,records)
    if complete:
        phase="已完成，55 个终态、11 个选择和复算报告均已核对"
    elif not active:
        phase="进程已退出，尚未完成" if stamp else "等待启动"
    elif gap is not None and gap>240:
        phase="心跳停滞，请检查日志"
    else:
        phase={"starting":"正在加载","training":"训练进行中","selection":"正在锁定 A 选择",
               "scoring":"正在评价 B","recompute":"正在复算","interrupted":"已中断"}.get(p.get("phase"),"交接中")
    running=int(active and p.get("phase")=="training" and p.get("key") not in {r["key"] for r in valid})
    failures=Counter(r["reason"] for r in valid if r["nonfinite"])
    print(RUN," | ",phase," | PID",stamp.get("pid","—"))
    print(f"正式训练  {len(valid)}/55 已完成，运行 {running}，待运行 {55-len(valid)-running}，"
          f"数值失败 {sum(failures.values())}，基础设施或程序异常记录 {len(issues)}")
    if failures:
        print("数值失败原因",dict(failures))
    if p.get("id"):
        print(f"当前记录  {p['number']}/55 · {p['id']} {p['name']} · 第 {p['rep']} 次启动 · {p['step']}/2000 步")
    if heartbeat:
        print("最近心跳",heartbeat.astimezone().isoformat(timespec="seconds"),f"（{gap:.0f} 秒前）")
    if active and not complete:
        print("预计剩余",remaining(records,p))
    try:
        smi=subprocess.check_output(["nvidia-smi","--query-gpu=name,utilization.gpu,memory.used,memory.total",
                                     "--format=csv,noheader"],text=True,timeout=8).strip()
        print("GPU、利用率、已用与总显存 ",smi)
    except (OSError,subprocess.SubprocessError):
        print("暂时无法读取 GPU 状态")
    if issues:
        print("最近异常",issues[-1],str(read(issues[-1]).get("error"))[-245:])
    note=read(ROOT/"notes.json")
    if note.get("pending"):
        print("科研记忆待合并",note["pending"],ROOT/"pending.md")
    elif complete:
        print("科研记忆", "已合并" if note.get("done") else "请核对本批摘要",ROOT/"summary.md")
    print("日志",LOG)
    print("报告" if complete else "预计输出",OUT/"report.md")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("preflight","accept","resume","status","worker","recompute"))
    action=parser.parse_args().action
    if action=="recompute":
        from . import analysis
        m=plan.checked_manifest()
        result=analysis.recompute(ROOT,OUT)
        if not completion(m,[terminal(t,deep=True) for t in m["tasks"]]):
            raise RuntimeError("Invalid completion receipt")
        print(result)
    else:
        dict(preflight=preflight,accept=accept,resume=resume,status=status,worker=worker)[action]()


if __name__=="__main__":
    main()
