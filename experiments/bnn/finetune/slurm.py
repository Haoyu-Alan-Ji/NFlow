"""Submit one complete DAG on the login node; no node-side sbatch or polling service."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from . import status


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def save(path, obj):
    tmp = path.with_name(path.name + ".new")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def positive(value):
    if type(value) is not int or value < 1:
        raise ValueError("Expected a positive integer resource, got " + str(value))
    return value


def plan(rc):
    """Worker IDs index a fixed shard count. Recompute the modulo assignment on each retry."""
    for name in ("gpu_partition", "gpu_type", "cpu_partition", "revision"):
        if not rc.get(name):
            raise ValueError("Missing " + name)
    budget = positive(rc["concurrency"])
    max_array = positive(rc["max_array"])
    records = []

    def add(key, kind, parents, stage="-", attempt=0, count=1, cap=1):
        gpu = kind == "worker"
        role = "gpu" if gpu else "cpu"
        minutes = positive(rc.get("cpu_minutes", 45))
        if gpu:
            minutes = positive(rc["minutes"][stage])
            if attempt:
                minutes = positive(rc.get("retry_minutes", {}).get(stage, minutes))
            if count > max_array:
                raise ValueError("Array too large at " + key)
        if minutes > rc.get(role + "_max_minutes", 1440 if gpu else 5760):
            raise ValueError("Walltime exceeds the partition limit at " + key)
        cpus = rc.get(role + "_cpus", 4 if gpu else 2)
        memory = rc.get(role + "_mem_gb", 48 if gpu else 12)
        if gpu:
            cpus = rc.get("gpu_cpus_by_stage", {}).get(stage, cpus)
            memory = rc.get("gpu_mem_gb_by_stage", {}).get(stage, memory)
        job = dict(key=key, kind=kind, stage=stage, attempt=attempt, parents=parents,
                   count=count, array="0-{}%{}".format(count - 1, min(cap, count)) if gpu else "",
                   partition=rc[role + "_partition"], account=rc.get("account", ""),
                   qos=rc.get(role + "_qos", rc.get("qos", "")), minutes=minutes,
                   cpus=positive(cpus),
                   mem_gb=positive(memory),
                   gres="gpu:{}:1".format(rc["gpu_type"]) if gpu else "")
        records.append(job)

    add("prepare", "prepare", [])
    gate = "prepare"
    for stage in status.STAGES:
        cap = budget
        if stage in rc.get("caps", {}):
            cap = min(cap, positive(rc["caps"][stage]))
        count = positive(rc["shards"][stage])
        parents = [("afterok", gate)]
        for attempt in range(3):
            key = "{}.a{}".format(stage, attempt)
            n = positive(rc.get("retry_shards", {}).get(stage, count)) if attempt else count
            add(key, "worker", parents, stage, attempt, n, cap)
            # The prior CPU gate also prevents any invalid descendants being dispatched.
            parents = [("afterok", gate), ("afterany", key)]
        add(stage + ".seal", "seal", parents, stage)
        gate = stage + ".seal"
    # An invalid upstream dependency is cancelled by Slurm. Report any unfilled stages.
    add("finish", "finish", [("afterany", gate)])
    slots = sum(r["count"] for r in records)
    if slots > positive(rc["max_submitted"]):
        raise ValueError("Plan requests {} slots, available {}".format(slots, rc["max_submitted"]))
    return records


def describe(specs):
    return dict(jobs=len(specs), submitted_slots=sum(s["count"] for s in specs),
                gpu_slots=sum(s["count"] for s in specs if s["kind"] == "worker"),
                main_gpu_walltime_ceiling_hours=round(sum(s["count"] * s["minutes"] / 60
                   for s in specs if s["kind"] == "worker" and not s["attempt"]), 2),
                including_retries_gpu_walltime_ceiling_hours=round(sum(s["count"] * s["minutes"] / 60
                   for s in specs if s["kind"] == "worker"), 2))


def make_job(root, rc, registry, spec):
    job = dict(spec)
    kinds = {}
    for condition, key in job.pop("parents"):
        kinds.setdefault(condition, []).append(registry["jobs"][key]["id"])
    dependency = ",".join(typ + ":" + ":".join(ids) for typ, ids in kinds.items())
    name = "nft" + registry["prefix"] + "-" + job["key"].replace(".", "-")
    pattern = "-%A_%a.log" if job["array"] else "-%j.log"
    log = str(root / "logs" / (job["key"] + pattern))
    worker = job["kind"] == "worker"
    args = ["sbatch", "--parsable", "--job-name=" + name, "--nodes=1", "--ntasks=1",
            "--cpus-per-task=" + str(job["cpus"]), "--mem={}G".format(job["mem_gb"]),
            "--time=" + str(job["minutes"]), "--partition=" + job["partition"],
            "--chdir=" + str(root / "src"), "--output=" + log, "--error=" + log, "--no-requeue"]
    for opt in ("account", "qos", "array", "gres"):
        if job[opt]:
            args.append("--" + opt + "=" + job[opt])
    if dependency:
        args.extend(["--dependency=" + dependency, "--kill-on-invalid-dep=yes"])
    else:
        # Nothing can use the GPU before all downstream job IDs and dependencies are checked.
        args.append("--hold")
    args.extend(rc.get("gpu_extra" if worker else "cpu_extra", []))
    args.extend([str(root / "src/experiments/bnn/finetune/job.sh"), str(root), job["kind"],
                 job["stage"], str(job["attempt"]), str(job["count"])])
    return dict(job, name=name, dependency=dependency, log=log, command=args, revision=rc["revision"])


def sbatch(args):
    # Suppress inherited client flags from an unrelated job script.
    env = {k: v for k, v in os.environ.items() if not k.startswith("SBATCH_")}
    value = subprocess.check_output(args, text=True, timeout=90, env=env).strip()
    ident = value.split(";", 1)[0]
    if not ident.isdigit():
        raise RuntimeError("Unexpected sbatch reply " + value)
    return ident


def accept(root, registry, job):
    """Close the crash window between sbatch and fsync by reconciling the held job by name."""
    path = root / "jobs.json"
    orphan = registry.get("pending")
    if orphan and orphan != job["name"]:
        raise RuntimeError("Cannot reconcile changed job name")
    ident = None
    if orphan:
        q, a, errors = status.query([], name=orphan)
        ids = {r["id"] for r in q + a}
        if len(ids) > 1 or errors:
            raise RuntimeError("Ambiguous accounting for {} {} {}".format(orphan, ids, errors))
        if not ids:
            raise RuntimeError("No scheduler receipt yet for " + orphan +
                               ". Check squeue and sacct before reconciling a lost reply.")
        if ids:
            ident = ids.pop()
            if not q:
                raise RuntimeError("Interrupted job vanished while its prerequisite was held: " + ident)
    else:
        registry["pending"] = job["name"]
        save(path, registry)
    if not ident:
        try:
            ident = sbatch(job["command"])
        except subprocess.CalledProcessError:
            # An explicit rejection may be retried. Timeout or malformed output is ambiguous.
            registry["pending"] = None
            save(path, registry)
            raise
    job.update(id=ident, recorded=now())
    registry["jobs"][job["key"]] = job
    registry["pending"] = None
    save(path, registry)
    print(job["key"], ident, job["array"] or "single", job["dependency"] or "HELD", flush=True)


def deps(text):
    pairs = set()
    for item in text.split(","):
        kind, _, values = item.partition(":")
        pairs.update((kind, number) for number in re.findall(r"(?:^|:)(\d+)", values))
    return pairs


def inspect(job, controller):
    """Check live controller metadata while all dependencies are still unsatisfied."""
    if not re.search(r"\bJobName=" + re.escape(job["name"]) + r"(?:\s|$)", controller):
        raise RuntimeError("Unrecognized controller job " + job["id"])
    for label, name in (("Partition", "partition"), ("Account", "account")):
        actual = re.search(r"\b" + label + r"=(\S+)", controller)
        if actual and job.get(name) and actual.group(1) != job[name]:
            raise RuntimeError("Unexpected {} for {}".format(label, job["id"]))
    field = re.search(r"\bDependency=(\S+)", controller)
    actual = deps(field.group(1)) if field else set()
    expected = deps(job["dependency"])
    if expected != actual:
        raise RuntimeError("Dependency mismatch {} expected {} saw {}".format(job["id"], expected, actual))
    if job["array"]:
        array = re.search(r"\bArrayJobId=(\d+)", controller)
        if not array or array.group(1) != job["id"]:
            raise RuntimeError("Missing array ID for " + job["id"])
        # ArrayTaskId may be expanded into one JobId per index by the controller.
        spans = re.findall(r"\bArrayTaskId=([\d,\-]+)", controller)
        slots = set()
        for span in spans:
            for part in span.split(","):
                a, _, b = part.partition("-")
                slots.update(range(int(a), int(b or a) + 1))
        if slots != set(range(job["count"])):
            raise RuntimeError("Array range mismatch {} {}".format(job["id"], spans))


def verify(root, registry, held=False):
    jobs = registry["jobs"]
    if len(jobs) != registry["job_count"]:
        raise RuntimeError("Incomplete submission; run submit to reconcile the pending entry")
    ids = [j["id"] for j in jobs.values()]
    if len(set(ids)) != len(ids):
        raise RuntimeError("A job ID appears twice")
    q, a, errors = status.query(ids)
    if errors:
        raise RuntimeError(str(errors))
    controllers = {}
    states = {}
    for key, job in jobs.items():
        ident = job["id"]
        rows = [r for r in q if r["id"] == ident]
        account = [r for r in a if r["id"] == ident]
        if any(r["name"] != job["name"] for r in rows + account):
            raise RuntimeError("Job name mismatch in queue or accounting " + ident)
        if held or not (rows or account):
            controller = status.call(["scontrol", "-o", "show", "job", ident])
            controllers[key] = controller
            if held:
                inspect(job, controller)
            elif "JobName=" + job["name"] not in controller:
                raise RuntimeError("Unrecognized ID " + ident)
        if held and job["array"] and len({r["task"] for r in status.normalized(rows, jobs) if r["task"]}) != job["count"]:
            raise RuntimeError("Incomplete live array " + ident)
        if held and not rows:
            raise RuntimeError("Job not in the live queue before release " + ident)
        states[key] = dict(id=ident, queue=sorted({r["state"] for r in rows}),
                           reasons=sorted({r["reason"] for r in rows if r["state"] == "PENDING"}),
                           accounting=sorted({r["state"] for r in account}),
                           dependency=job["dependency"], array=job["array"])
        if not held and ("JobHeldUser" in states[key]["reasons"] or
                         "DependencyNeverSatisfied" in states[key]["reasons"]):
            raise RuntimeError("Blocked dependency or hold " + str(states[key]))
        print(key, json.dumps(states[key], sort_keys=True), flush=True)
    receipt = dict(verified_at=now(), jobs=states, scontrol=controllers)
    save(root / ("dependencies.json" if held else "verification.json"), receipt)
    return states


def launch(root, registry, specs, rc):
    """Register every job before releasing the prepare job, including every recovery wave."""
    path = root / "jobs.json"
    for spec in specs:
        job = make_job(root, rc, registry, spec)
        known = registry["jobs"].get(job["key"])
        if known:
            if known["command"] != job["command"]:
                raise RuntimeError("Resource or command changed after submission")
            continue
        accept(root, registry, job)
    if not registry.get("checked"):
        verify(root, registry, held=True)
        registry["checked"] = now()
        save(path, registry)
    if not registry.get("released"):
        root_id = registry["jobs"]["prepare"]["id"]
        if registry.get("releasing"):
            queue, accounting, errors = status.query([root_id])
            if errors or not (queue or accounting):
                raise RuntimeError("Release status unknown " + str(errors))
            must_release = any(r["reason"] == "JobHeldUser" for r in queue)
        else:
            must_release = True
            registry["releasing"] = now()
            save(path, registry)
        if must_release:
            status.call(["scontrol", "release", root_id])
        registry["released"] = now()
        save(path, registry)
    verify(root, registry)


def run(root, action):
    rc = status.read(root / "resources.json")
    specs = plan(rc)
    print(json.dumps(describe(specs)), flush=True)
    if action == "plan":
        for spec in specs:
            print(json.dumps(spec))
        return
    import fcntl
    path = root / "jobs.json"
    with (root / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        registry = status.read(path)
        signature = digest(dict(resources=rc, specs=specs, activate=status.sha(root / "activate.sh"),
                                script=status.sha(root / "src/experiments/bnn/finetune/job.sh")))
        if path.exists() and registry.get("digest") != signature:
            raise RuntimeError("Submission registry is corrupt or execution inputs changed")
        if action == "verify":
            if not registry:
                raise RuntimeError("Missing job registry")
            return verify(root, registry, held=not bool(registry.get("released")))
        generation = 0
        if action == "recover" and registry.get("released"):
            # The worker owns the per-fit attempt ledger and never retries scientific failures.
            ids = [j["id"] for j in registry["jobs"].values()]
            q, a, errors = status.query(ids)
            if q or errors or {r["id"] for r in a} != set(ids) or any(
                    status.kind(row) not in ("完成", "异常") for row in a):
                raise RuntimeError("Existing jobs still active or accounting incomplete")
            if status.artifacts(root) and status.collect(root)["intact"]:
                raise RuntimeError("Valid result package already exists")
            generation = registry["generation"] + 1
            save(root / ("jobs.previous.{}.json".format(generation)), registry)
            registry = {}
        if not registry:
            prefix = digest([str(root), generation, signature])[:12]
            registry = dict(run_id=root.name, generation=generation, created=now(), digest=signature,
                            revision=rc["revision"], job_count=len(specs), jobs={}, prefix=prefix)
            (root / "logs").mkdir(exist_ok=True)
            save(path, registry)
        if action == "submit" and registry.get("released") and status.artifacts(root):
            print("Completed archive exists; no jobs submitted")
            return
        launch(root, registry, specs, rc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("action", choices=("plan", "submit", "verify", "recover"))
    args = parser.parse_args()
    run(args.root.resolve(), args.action)
