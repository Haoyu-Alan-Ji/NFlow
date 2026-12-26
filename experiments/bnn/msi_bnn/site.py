"""Single MSI pilot and a quota-checked, measured resource plan. No training on login nodes."""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

from . import common, slurm, status

MIB, GIB = 2**20, 2**30
LABELS = ("anchor", "baseline", "boundary", "multi", "nade", "reset", "open")
MODULE = "experiments.bnn.msi_bnn"


def stamp(root):
    src = common.read(root / "source.json")
    if common.ident(src["sources"]) != src["revision"] or common.sha(root / "protocol.json") != src["protocol_sha256"]:
        raise ValueError("Invalid source or design manifest")
    for name, digest in src["sources"].items():
        if common.sha(root / "src" / name) != digest:
            raise ValueError("Source drift: " + name)
    return dict(revision=src["revision"], protocol=src["protocol_sha256"],
                activation=common.sha(root / "activate.sh"), python=sys.executable,
                build=platform.python_version(), site=common.sha(root / "site.json"),
                packages={k: importlib.metadata.version(k) for k in
                          ("torch", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib")})


def emit(path, text):
    tmp = path.with_name(path.name + ".new")
    tmp.write_bytes((text + "\n").encode("utf8"))
    tmp.replace(path)


def current(base):
    folder = Path((base / "current").read_text(encoding="utf8").strip()).resolve()
    if folder.parent != base:
        raise ValueError("Invalid pilot path")
    return folder


def register(base, folder, job):
    if not job.isdigit():
        raise ValueError("Invalid pilot ID")
    common.write(folder / "accepted.json", {"id": job}, True)
    ids = base / "jobs.txt"
    if not ids.exists() or job not in ids.read_text().splitlines():
        with ids.open("a", encoding="ascii") as stream:
            stream.write(job + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    print("PILOT JOB", job, folder, flush=True)


def previous(base, identity):
    """Recover a lost reply by unique job name. Missing scheduler history is not a failed job."""
    if not (base / "current").exists():
        return False
    folder = current(base)
    req = common.read(folder / "request.json")
    job = status.read(folder / "accepted.json").get("id")
    if not job:
        q, a, errors = status.query([], name=req["name"])
        ids = {r["id"] for r in q + a}
        if errors or len(ids) > 1:
            raise RuntimeError("Unresolved pilot submission: " + str((ids, errors)))
        if not ids:
            if (folder / "rejected.json").exists():
                return False
            raise RuntimeError("No receipt or accounting entry; check this pilot name first: " + req["name"])
        job = ids.pop()
    register(base, folder, job)
    if (folder / "pilot.json").exists() and req["identity"] == identity:
        print("Pilot already passed, run budget")
        return True
    q, a, errors = status.query([job])
    if errors:
        raise RuntimeError(str(errors))
    if q:
        print("Existing pilot still active", job, q[0]["state"])
        return True
    if not a or any(r["state"] not in status.FAILED | {"COMPLETED"} for r in a):
        raise RuntimeError("Pilot accounting not final: " + job)
    if a[0]["state"] == "COMPLETED" and req["identity"] == identity:
        raise RuntimeError("Missing pilot receipt despite completed allocation: " + job)
    return False


PILOT_SH = """#!/bin/bash -l
set -eo pipefail
root=$1
folder=$2
nvidia-smi
source "$root/activate.sh"
cd "$root/src"
export PYTHONPATH="$root/src:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/nf-bnn-$SLURM_JOB_ID"
exec python -B -u -m experiments.bnn.msi_bnn.site --root "$root" validate --folder "$folder"
"""


def submit_pilot(root, site):
    if (root / "jobs.json").exists():
        raise RuntimeError("Production already registered")
    for k in ("gpu_type", "gpu_partition", "account"):
        if not site.get(k):
            raise ValueError("Missing verified MSI " + k)
    for k in ("concurrency", "max_submitted", "max_array", "chunk", "gpu_cpus", "gpu_mem_gb"):
        slurm.positive(site[k])
    if site["chunk"] > 256:
        raise ValueError("Chunk exceeds the 256-draw budget")
    identity = stamp(root)
    base = root / "pilot"
    if previous(base, identity):
        return
    folder = Path(tempfile.mkdtemp(prefix="test-", dir=base))
    name = "nfp" + common.ident(str(folder))[:14]
    script = folder / "pilot.sh"
    script.write_bytes(PILOT_SH.encode("utf8"))
    wall = min(site.get("pilot_minutes", 45), site.get("gpu_max_minutes", 1440))
    args = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", "--no-requeue",
            "--job-name=" + name, "--chdir=" + str(root / "src"), "--account=" + site["account"],
            "--partition=" + site["gpu_partition"], "--gres=gpu:{}:1".format(site["gpu_type"]),
            "--cpus-per-task={}".format(site["gpu_cpus"]), "--mem={}G".format(site["gpu_mem_gb"]),
            "--time={}".format(slurm.positive(wall)), "--output=" + str(base / (name + "-%j.log"))]
    qos = site.get("gpu_qos", site.get("qos"))
    if qos:
        args.append("--qos=" + qos)
    args += site.get("gpu_extra", []) + [str(script), str(root), str(folder)]
    common.write(folder / "request.json", dict(identity=identity, name=name, command=args, created=common.now()), True)
    emit(base / "current", str(folder))
    try:
        job = slurm.sbatch(args)
    except subprocess.CalledProcessError as exc:
        common.write(folder / "rejected.json", dict(code=exc.returncode))
        raise
    register(base, folder, job)


def validate(root, folder, site):
    import resource
    job = os.environ["SLURM_JOB_ID"]
    if folder.resolve() != current(root / "pilot"):
        raise RuntimeError("Wrong pilot directory")
    request = common.read(folder / "request.json")
    if request["identity"] != stamp(root) or request["name"] != os.environ["SLURM_JOB_NAME"]:
        raise RuntimeError("Pilot environment, code or scheduler identity changed")
    work = folder / "measurements"
    peak_tmp = 0
    commands = [[sys.executable, "-B", "-u", "-m", MODULE + ".pilot", str(work),
                 "--chunk", str(site["chunk"])],
                [sys.executable, "-B", "-u", "-m", "unittest", "-v", "test.bnn.test_msi_engine"]]
    with tempfile.TemporaryDirectory(prefix="nf-pilot-") as tmp:
        for cmd in commands:
            with subprocess.Popen(cmd, env=dict(os.environ, TMPDIR=tmp)) as child:
                while child.poll() is None:
                    try:
                        peak_tmp = max(peak_tmp, sum(p.stat().st_size for p in Path(tmp).rglob("*") if p.is_file()))
                    except FileNotFoundError:
                        pass  # A short-lived test file was already closed and removed.
                    time.sleep(.25)
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode, cmd)
    info = common.read(work / "pilot.json")
    if not info.get("ok") or info["job"] != job or info["python"] != sys.executable:
        raise RuntimeError("Unexpected short-run results")
    info.update(identity=request["identity"], tests_passed=True, tmp_peak_bytes=peak_tmp,
                host_peak_mb=max(info["rss_mb"], resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024))
    common.write(folder / "pilot.json", info, True)
    print("PILOT AND ENGINE TESTS PASSED", job, common.sha(folder / "pilot.json"), flush=True)


def resources(site, info):
    if not (info.get("ok") and info.get("tests_passed") and info.get("cuda") and info.get("gpu")
            and info["chunk"] == site["chunk"] and info["steps"] >= 12):
        raise ValueError("Missing successful GPU and numerical preflight")
    samples = {r["label"]: r for r in info["measured"]}
    if set(samples) != set(LABELS):
        raise ValueError("Incomplete GPU measurements")
    rows = list(samples.values())
    for row in rows:
        if (row["draws"] != common.DRAWS or row["steps"] != info["steps"]
                or not all(math.isfinite(row[k]) and row[k] > 0 for k in
                           ("peak_gpu_mb", "peak_reserved_mb", "checkpoint_bytes", "steady_p90_s", "wall_s"))):
            raise ValueError("Invalid short-run measurement " + row["label"])
    peak = max(max(r["peak_gpu_mb"], r["peak_reserved_mb"]) for r in rows)
    if not 0 < peak <= .70 * info["total_mb"]:
        raise ValueError("Reduce chunk and rerun the pilot for 30% free GPU memory")
    if not 0 < info["host_peak_mb"] * 1.5 <= site["gpu_mem_gb"] * 1024:
        raise ValueError("Insufficient measured host RAM headroom; increase GPU worker memory and rerun pilot")

    sizes = common.SIZES
    rc = dict(site, gpu_model=info["gpu"], revision=info["identity"]["revision"], pilot_id=info["job"])
    # All warmup variants and branches are contiguous in the frozen manifests. A stride-k
    # assignment gives at most ceil(length / k) NADE tasks, even in the last worker.
    slow = dict(s1=0, s2=96, s3=144, s4=192, confirm=80, transfer=80)
    p90 = {k: samples[k]["steady_p90_s"] for k in LABELS}
    regular = max(p90[k] for k in LABELS if k != "nade")
    heavy = max(p90["nade"], regular)
    # Pilot includes writes every two steps. Account separately for activation, checkpoint
    # reloads, eight production writes plus a warmup checkpoint and final evaluation.
    overhead = max(10., 2 * max(r["wall_s"] for r in rows))
    per_fast = common.STEPS * regular + overhead
    per_slow = common.STEPS * heavy + overhead
    limit = slurm.positive(site.get("gpu_max_minutes", 1440))
    array_limit = slurm.positive(site["max_array"])
    cap = slurm.positive(site["concurrency"])
    slots = slurm.positive(site["max_submitted"])

    def minutes(stage, n):
        k = math.ceil(sizes[stage] / n)
        m = math.ceil(slow[stage] / n)
        return math.ceil(2 * (60 + k * per_fast + m * (per_slow - per_fast)) / 60)

    minimum = {}
    desired = {}
    for stage, size in sizes.items():
        upper = min(size, array_limit)
        n = next((x for x in range(1, upper + 1) if minutes(stage, x) <= limit), None)
        if n is None:
            raise ValueError("Cannot fit {} within array and walltime limits".format(stage))
        minimum[stage] = n
        parallel = math.ceil(cap / 2) if stage in ("confirm", "transfer") else cap
        desired[stage] = min(upper, max(parallel, math.ceil(size / 4), n))
    required = 8 + 3 * sum(minimum.values())
    if required > slots:
        raise ValueError("Need at least {} submission slots at measured speed, have {}".format(required, slots))
    # Use the available jobs first for the primary arrays and only then for additional
    # recovery parallelism. The retry walltime still covers all fits if a whole wave fails.
    counts = minimum.copy()
    remaining = slots - required
    while remaining and counts != desired:
        stage = max((s for s in sizes if counts[s] < desired[s]), key=lambda s: desired[s]/counts[s])
        counts[stage] += 1
        remaining -= 1
    retries = minimum.copy()
    target = {s: max(minimum[s], math.ceil(counts[s] / 4)) for s in sizes}
    while remaining >= 2 and retries != target:
        stage = max((s for s in sizes if retries[s] < target[s]), key=lambda s: target[s]/retries[s])
        retries[stage] += 1
        remaining -= 2
    rc.update(shards=counts, retry_shards=retries,
              minutes={s: minutes(s, n) for s, n in counts.items()},
              retry_minutes={s: minutes(s, n) for s, n in retries.items()})
    tmp_gb = max(1, math.ceil(2 * info["tmp_peak_bytes"] / GIB))
    if not any(arg.startswith("--tmp") for arg in rc.get("gpu_extra", [])):
        rc["gpu_extra"] = [*rc.get("gpu_extra", []), "--tmp={}G".format(tmp_gb)]
    plan = slurm.plan(rc)
    totals = slurm.describe(plan)
    n = sum(sizes.values())
    # Full terminal checkpoints (model + Adam), shared exact warmup pairs, prediction/PIP
    # archives and compact copies. A killed slot can leave one incomplete atomic file.
    checkpoint = max(r["checkpoint_bytes"] for r in rows) + MIB
    prefixes = 4 * 2 * 16
    scratch = (totals["gpu_slots"] + cap) * checkpoint
    artifacts = (n + prefixes) * checkpoint + (n * 3 + totals["submitted_slots"]) * MIB + 4 * GIB
    storage = math.ceil(max(2 * artifacts, artifacts + scratch) / GIB)
    files = 2 * (n * 21 + 2 * totals["submitted_slots"] + prefixes + 1100)
    # The fastest reference below deliberately counts only guaranteed distinct logical
    # fits in s1, s2 and the two locked cohorts; it is not a statistical confidence bound.
    min_distinct = 64 + (384 - 16) + 2 * 80
    low = min_distinct * min(p90.values()) * common.STEPS / 3600
    high = (n * per_fast + sum(slow.values()) * (per_slow - per_fast) + 60 * sum(counts.values())) / 3600
    summary = dict(peak_mb=peak, total_mb=info["total_mb"], headroom=1 - peak / info["total_mb"],
                   host_peak_mb=info["host_peak_mb"], tmp_peak_bytes=info["tmp_peak_bytes"],
                   tmp_gb=tmp_gb, step_p90_s=p90, max_logical_fits=n, concurrency=cap,
                   min_distinct_reference=min_distinct, optimistic_compute_gpu_hours=round(low, 2),
                   conservative_full_gpu_hours=round(high, 2), max_nade_fits_by_stage=slow,
                   checkpoint_ceiling_bytes=checkpoint, reserve_gib=storage, reserve_files=files,
                   main_shards=counts, minutes=rc["minutes"], retry_shards=retries,
                   retry_minutes=rc["retry_minutes"], submission_limit=slots, **totals)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    if not (site["available_gb"] >= storage and site["available_files"] >= files):
        raise ValueError("Insufficient shared storage or inodes for reserved outputs")
    return rc, summary


def budget(root, site):
    folder = current(root / "pilot")
    info = common.read(folder / "pilot.json")
    if info["identity"] != stamp(root) or info["job"] != common.read(folder / "accepted.json")["id"]:
        raise ValueError("Pilot identity or activation mismatch")
    queue, account, errors = status.query([info["job"]])
    if (queue or errors or not account
            or any(r["state"] != "COMPLETED" or r["reason"] != "0:0" for r in account)):
        raise RuntimeError("Pilot termination not confirmed; inspect peek before retrying budget")
    rc, summary = resources(site, info)
    rc["pilot_sha256"] = common.sha(folder / "pilot.json")
    rc["activation_sha256"] = info["identity"]["activation"]
    common.write(root / "budget.json", summary, True)
    common.write(root / "resources.json", rc, True)
    print("BUDGET VERIFIED", rc["gpu_model"], "MC chunk", rc["chunk"], common.sha(root / "resources.json"))


def main():
    import fcntl
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("action", choices=["pilot", "budget", "validate"])
    p.add_argument("--folder", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    base = root / "pilot"
    base.mkdir(exist_ok=True)
    if args.action == "validate":
        return validate(root, args.folder, common.read(root / "site.json"))
    with (base / "submit.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        site = common.read(root / "site.json")
        if args.action == "pilot":
            submit_pilot(root, site)
        else:
            budget(root, site)


if __name__ == "__main__":
    main()
