"""Slurm entry points. Static array slots consume stage manifests frozen by CPU jobs."""
import argparse
import gc
import hashlib
import math
import os
from pathlib import Path
import shutil
import socket
import tarfile
import time
import traceback

from ..msi_bnn import common as c
from . import bundle, selection as sel, status


def verify_source(root):
    version = c.read(root/"source.json")
    rc = c.read(root/"resources.json")
    if (root.name != version["run"] or version["revision"] != c.ident(version["sources"])
            or rc["revision"] != version["revision"]
            or c.sha(root/"protocol.json") != version["protocol_sha256"]
            or c.read(root/"protocol.json") != bundle.design()
            or rc["activation_sha256"] != c.sha(root/"activate.sh")):
        raise ValueError("Changed run, code revision, activation or frozen design")
    for name, digest in version["sources"].items():
        if c.sha(root/"src"/name) != digest:
            raise ValueError("Source changed: "+name)
    return rc


def data_path(root, seed):
    return root/"datasets"/f"{seed}.npz"


def prepare(root):
    from ..msi_bnn import evaluation
    protocol = bundle.design()
    index = {}
    for unit in protocol["units"][::4]:
        path = data_path(root, unit["seed"])
        data = evaluation.inputs(unit)
        index[str(unit["seed"])] = evaluation.signature(data)
        evaluation.save(path, **data)
    c.write(root/"datasets/index.json", index, immutable=True)
    (root/"fits").mkdir(exist_ok=True)
    manifest(root, "s1", {}, create=True)


def get_data(root, unit):
    import numpy as np
    from ..msi_bnn import evaluation
    path = data_path(root, unit["seed"])
    expected = c.read(root/"datasets/index.json")[str(unit["seed"])]
    try:
        with np.load(path, allow_pickle=False) as arrays:
            data = dict(arrays)
        if evaluation.signature(data) == expected:
            return data
    except Exception as err:
        print("Rebuilding damaged or missing data", path, err, flush=True)
    data = evaluation.inputs(unit)
    if evaluation.signature(data) != expected:
        raise ValueError("Data mismatch after regeneration")
    evaluation.save(path, **data)
    return data


def manifest(root, stage, decisions, create=False):
    units = bundle.design()["units"]
    base = c.ident([c.sha(root/p) for p in ("source.json","protocol.json","resources.json",
                                           "datasets/index.json","activate.sh")])
    seen = set()
    for prev in sel.STAGES[:sel.STAGES.index(stage)]:
        earlier = c.read(root/"manifests"/(prev+".json"))
        seen.update(earlier["new_keys"])
    tasks, fresh = [], []
    for method, cfg in sel.configs(stage, decisions).items():
        for unit in units:
            key = c.ident([base, cfg, unit])[:24]
            tasks.append(dict(key=key, method=method, cfg=cfg, unit=unit))
            if key not in seen:
                fresh.append(key)
    if len(tasks) != len({t["key"] for t in tasks}) or len(fresh) > status.CAPACITY[stage]:
        raise ValueError("Unexpected stage size or duplicate fit")
    doc = dict(stage=stage, tasks=tasks, new_keys=fresh, signature=base)
    path = root/"manifests"/(stage+".json")
    if create:
        c.write(path, doc, immutable=True)
        print(stage, len(fresh), "new,", len(tasks)-len(fresh), "reused")
    elif c.read(path) != doc:
        raise ValueError(f"Changed manifest for {stage}")
    return doc


def outcome(root, task):
    item = status.read(root/"fits"/task["key"]/"result.json")
    return checked(item, task)


def checked(item, task):
    if not status.valid_result(item, task) or item.get("method") != task["method"]:
        return None
    try:
        n = item["steps"]
        if not (item["adam_steps"] == n and 0 <= n <= 2000 and item["mc"] == 256):
            return None
        expected = sorted(i for i in {200, 500, 1000, 1500, 1750, 2000, task["cfg"]["warmup"]} if i<=n)
        if [p["step"] for p in item["trajectory"]] != expected:
            return None
        if item["nonfinite"]:
            return item if item["reason"] and not item["success"] else None
        if (n != 2000 or item["draws"] != 500 or item["a_baseline"] <= 0
              or not math.isclose(item["q_a"],1-item["a_sse"]/item["a_baseline"],abs_tol=1e-13)
              or item["success"] != (item["a_sd"] >= 1e-4 and item["a_sse"] < item["a_baseline"])
              or bool(item["reason"]) == item["success"]):
            return None
        required = "a_mean fp fn hidden_open path_density no_path grad_norm_q95 elbo".split()
        required.extend("h"+str(i+1) for i in range(len(task["cfg"]["mlp"])))
        if not item["b_error"]:
            required += ["r2","mse"]
        if not all(math.isfinite(item[name]) for name in required):
            return None
        return item
    except (KeyError, TypeError, ValueError):
        return None


def cleanup(folder):
    for name in ("checkpoint.pt", "checkpoint.pt.tmp", "progress.json"):
        (folder/name).unlink(missing_ok=True)


def previous(root, stage):
    return {s:c.read(root/"verified"/(s+".json"))["decision"]
            for s in sel.STAGES[:sel.STAGES.index(stage)]}


def run_one(root, stage, task, shard, wave, rc):
    import fcntl
    key = task["key"]
    folder = root/"fits"/key
    folder.mkdir(exist_ok=True)
    with (folder/"fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if outcome(root, task):
            cleanup(folder)
            return True
        attempt = len(list(folder.glob("attempt*.json")))
        if attempt >= 3:
            print("Attempts exhausted", key)
            return False
        issues = root/"issues"/stage
        def report(i, info):
            c.write(issues/f"{key}.{i}.json", info)
        if attempt and not (issues/f"{key}.{attempt-1}.json").exists():
            last = status.read(folder/f"attempt{attempt-1}.json")
            report(attempt-1, dict(last, error="unverified result" if (folder/"result.json").exists()
                                  else "previous slot ended without result"))
        chunk = max(1,rc["chunk"]//(2**attempt))
        started = time.monotonic()
        meta = dict(key=key, stage=stage, shard=shard, wave=wave, attempt=attempt,
                    started=c.now(), job=os.getenv("SLURM_JOB_ID"), host=socket.gethostname(), chunk=chunk)
        def progress(step):
            c.write(folder/"progress.json",dict(meta, step=step, updated=c.now(),
                                                elapsed_s=time.monotonic()-started))
        c.write(folder/f"attempt{attempt}.json",meta,immutable=True)
        progress(0)
        category = "dataset"
        try:
            from . import engine
            import torch
            data = get_data(root,task["unit"])
            category = "compute"
            result = engine.fit(task["cfg"],task["unit"],data,folder,chunk,progress=progress)
            category = "result"
            item = {**task, **meta, **result, "finished":c.now(), "verified":True,
                    "device":torch.cuda.get_device_name(0)}
            item["digest"] = c.ident(item)
            if checked(item,task) is None:
                raise ValueError("Incomplete terminal statistics")
            c.write(folder/"result.json",item)
            if outcome(root,task) is None:
                raise ValueError("Result failed validation")
            cleanup(folder)
            print("Complete",key,item["success"],item["reason"],item["wall_s"])
            return True
        except Exception as err:
            traceback.print_exc()
            if "out of memory" in str(err).lower():
                category = "oom"
            report(attempt,dict(meta,category=category,error=str(err)[:800],when=c.now()))
            (folder/"checkpoint.pt.tmp").unlink(missing_ok=True)
            return False


def worker(root, stage, shard, count, rc):
    wave = int(os.environ["NFLOW_ATTEMPT"])
    if not (0 <= shard < count and 0 <= wave <= 2
            and count == rc["retry_shards" if wave else "shards"][stage]):
        raise ValueError("Wrong array parameters")
    doc = manifest(root,stage,previous(root,stage))
    fresh = set(doc["new_keys"])
    todo = [t for t in doc["tasks"] if t["key"] in fresh]
    failed = []
    for task in todo[shard::count]:
        if not run_one(root,stage,task,shard,wave,rc):
            failed.append(task["key"])
            gc.collect()
            import torch
            torch.cuda.empty_cache()
    if failed:
        raise RuntimeError("Calculation failures in shard: "+str(failed))


def validate(root, stage, decisions):
    doc = manifest(root,stage,decisions)
    rows,missing = [],[]
    for t in doc["tasks"]:
        item = outcome(root,t)
        if item is None:
            missing.append(t["key"])
            continue
        cleanup(root/"fits"/t["key"])
        rows.append({**item, **t["cfg"], **t["unit"], "stage":stage})
    if missing:
        c.write(root/"issues"/(stage+".missing.json"),dict(error="invalid or missing results",keys=missing))
        raise RuntimeError(f"{stage}: {len(missing)} incomplete results, examples {missing[:5]}")
    decision = sel.select(stage, rows, decisions)
    receipt = dict(ok=True, stage=stage, new=len(doc["new_keys"]), logical=len(rows),
                   decision=decision, signature=c.ident(rows))
    return rows, receipt


def seal(root, stage):
    decisions = previous(root,stage)
    rows, receipt = validate(root,stage,decisions)
    c.write(root/"verified"/(stage+".json"),receipt,immutable=True)
    decisions[stage] = receipt["decision"]
    print("Verified", stage, len(rows), decisions[stage]["selected"], decisions[stage]["blocked"])
    i = sel.STAGES.index(stage)
    if i+1 < len(sel.STAGES):
        manifest(root,sel.STAGES[i+1],decisions,create=True)


def archive(root, out, unique):
    files = {p.relative_to(out).as_posix():c.sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    required = {"report.md","summary.csv","runs.csv","memory.md","merge.md","selection_record.json"}
    if not required <= files.keys():
        raise ValueError("Incomplete report")
    target = root/"compact.tar.gz"
    tmp = root/"compact.tmp"
    with tarfile.open(tmp,"w:gz") as tar:
        for name in files:
            tar.add(out/name,"compact/"+name,recursive=False)
    with tarfile.open(tmp,"r:gz") as tar:
        if tar.getnames() != ["compact/"+name for name in files]:
            raise ValueError("Archive membership changed")
        for name, digest in files.items():
            with tar.extractfile("compact/"+name) as fp:
                if hashlib.sha256(fp.read()).hexdigest() != digest:
                    raise ValueError("Archive member changed: "+name)
    tmp.replace(target)
    return dict(ok=True,unique=unique,files=files,sha256=c.sha(target),finished=c.now())


def finish(root):
    from . import analysis
    decisions, logical = {}, []
    for stage in sel.STAGES:
        rows, receipt = validate(root,stage,decisions)
        if receipt != c.read(root/"verified"/(stage+".json")):
            raise ValueError("Changed results after selection in "+stage)
        logical.extend(rows)
        decisions[stage] = receipt["decision"]
    unique = len({r["key"] for r in logical})
    out = root/"compact"
    analysis.finish(logical, decisions, out)
    for name in ("source.json","protocol.json","resources.json","budget.json","environment.txt",
                 "jobs.json","datasets/index.json","site.json"):
        (out/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/name,out/name)
    for name in ("verified","manifests","issues"):
        if (root/name).exists():
            shutil.copytree(root/name,out/name,dirs_exist_ok=True)
    pilot = Path((root/"pilot/current").read_text().strip())
    shutil.copyfile(pilot/"pilot.json",out/"pilot.json")
    def used(path):
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    data = [data_path(root,s) for s in bundle.design()["seeds"]]
    storage = dict(fit_bytes=used((root/"fits").resolve()), summary_bytes=used(out),
                   log_bytes=used(root/"logs"), dataset_bytes=sum(p.stat().st_size for p in data if p.is_file()),
                   largest_checkpoint_bytes=max(r["checkpoint_bytes"] for r in logical))
    c.write(out/"storage.json", storage)
    with (out/"report.md").open("a", encoding="utf8") as f:
        f.write("\n\n## 存储与回传\n\n"
                f"核验后单次拟合目录共 {storage['fit_bytes']/1e6:.2f} MB，"
                f"汇总文件约 {storage['summary_bytes']/1e6:.2f} MB，"
                f"调度日志约 {storage['log_bytes']/1e6:.2f} MB。"
                f"最大单份临时断点 {storage['largest_checkpoint_bytes']/1e6:.2f} MB，逐次确认后清除。"
                f"结果压缩包通过逐文件校验后清理 {storage['dataset_bytes']/1e6:.2f} MB 共享数据。"
                "以上按文件内容计，未计文件系统分配开销。\n")
    receipt = archive(root,out,unique)
    for p in data:
        p.unlink(missing_ok=True)
    (root/"failed.json").unlink(missing_ok=True)
    c.write(root/"complete.json",receipt)
    print("Verified", unique, "independent fits", len(logical), "logical rows", out/"report.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("action",choices=["prepare","worker","seal","finish"])
    parser.add_argument("stage",nargs="?",choices=sel.STAGES)
    parser.add_argument("shard",nargs="?",type=int)
    parser.add_argument("count",nargs="?",type=int)
    a=parser.parse_args()
    root=a.root.resolve()
    try:
        rc=verify_source(root)
        if a.action=="worker":
            worker(root,a.stage,a.shard,a.count,rc)
        elif a.action=="prepare":
            prepare(root)
        elif a.action=="seal":
            seal(root,a.stage)
        else:
            finish(root)
    except Exception as err:
        if a.action!="worker":
            c.write(root/"failed.json",dict(stage=a.stage,action=a.action,when=c.now(),error=str(err)))
        raise


if __name__=="__main__":
    main()
