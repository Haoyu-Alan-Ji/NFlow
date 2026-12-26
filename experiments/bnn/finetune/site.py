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

from ..msi_bnn import common
from . import slurm, status

MIB, GIB = 2**20, 2**30
PILOTS = (((20, 20), 128), ((48, 48), 256), ((40, 40, 40), 256))
MODULE = "experiments.bnn.finetune"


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
umask 077
root=$1
folder=$2
nvidia-smi
source "$root/activate.sh"
cd "$root/src"
export PYTHONPATH="$root/src:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/nf-tune-$SLURM_JOB_ID"
exec python -B -u -m experiments.bnn.finetune.site --root "$root" validate --folder "$folder"
"""


def gpu_extra(site):
    extra = list(site.get("gpu_extra", []))
    if not any(arg.startswith("--tmp=") for arg in extra):
        extra.append("--tmp=4G")
    return extra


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
    name = "nftp" + common.ident(str(folder))[:14]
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
    args += gpu_extra(site) + [str(script), str(root), str(folder)]
    common.write(folder / "request.json", dict(identity=identity, name=name, command=args, created=common.now()), True)
    emit(base / "current", str(folder))
    try:
        job = slurm.sbatch(args)
    except subprocess.CalledProcessError as exc:
        common.write(folder / "rejected.json", dict(code=exc.returncode))
        raise
    register(base, folder, job)


def validate(root, folder, site):
    """Only called on the allocated GPU. Keep test scratch local and time real shared I/O."""
    import resource
    job = os.environ["SLURM_JOB_ID"]
    if folder.resolve() != current(root / "pilot"):
        raise RuntimeError("Wrong pilot directory")
    request = common.read(folder / "request.json")
    if request["identity"] != stamp(root) or request["name"] != os.environ["SLURM_JOB_NAME"]:
        raise RuntimeError("Pilot environment, code or scheduler identity changed")
    start = time.monotonic()
    card = status.call(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])
    print(card, flush=True)
    # Check CUDA in the test process too; skipped numerical or restart tests are not a pass.
    tests = ("import unittest, sys, torch\n"
             "if not torch.cuda.is_available(): raise RuntimeError('GPU not allocated')\n"
             "suite=unittest.defaultTestLoader.loadTestsFromName('test.bnn.test_finetune_engine')\n"
             "r=unittest.TextTestRunner(verbosity=2).run(suite)\n"
             "sys.exit(0 if r.testsRun and r.wasSuccessful() and not r.skipped else 1)")
    peak_tmp = 0
    with tempfile.TemporaryDirectory(prefix="nf-tune-") as tmp:
        cmd = [sys.executable, "-B", "-u", "-c", tests]
        with subprocess.Popen(cmd, env=dict(os.environ, TMPDIR=tmp)) as child:
            while child.poll() is None:
                try:
                    peak_tmp = max(peak_tmp, sum(p.stat().st_size for p in Path(tmp).rglob("*") if p.is_file()))
                except FileNotFoundError:
                    pass  # Files in a closed TemporaryDirectory are already gone.
                time.sleep(.25)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, cmd)
    import torch
    from . import engine
    if not (torch.cuda.is_available() and torch.version.cuda and torch.cuda.device_count() == 1):
        raise RuntimeError("Expected one visible CUDA device")
    rows = engine.pilot(folder, chunk=site["chunk"], steps=12)
    # The pilot's temporaries are gone. Only scalar diagnostics go into the receipt.
    for row in rows:
        row.pop("trajectory", None)
    host_peak = max(resource.getrusage(s).ru_maxrss for s in
                    (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)) / 1024
    info = dict(job=job, identity=request["identity"], host=platform.node(), python=sys.executable,
                torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                nvidia_smi=card, compute=list(torch.cuda.get_device_capability()),
                total_mb=torch.cuda.get_device_properties(0).total_memory/MIB, host_peak_mb=host_peak,
                tmp_peak_bytes=peak_tmp, steps=12, chunk=rows[0]["chunk"], measured=rows,
                ok=True, tests_passed=True, elapsed_s=time.monotonic()-start, finished=common.now())
    common.write(folder / "pilot.json", info, True)
    print("PILOT AND ENGINE TESTS PASSED", job, common.sha(folder / "pilot.json"), flush=True)


def resources(site, info):
    if not (info.get("ok") and info.get("tests_passed") and info.get("cuda") and info.get("gpu")
            and 0 < info["chunk"] <= site["chunk"] <= 256 and info["steps"] == 12):
        raise ValueError("Missing successful GPU and numerical preflight")
    rows = info["measured"]
    sizes = [(tuple(r["cfg"]["mlp"]), r["cfg"]["made"]) for r in rows]
    if tuple(sizes) != PILOTS:
        raise ValueError("Incomplete GPU measurements")
    for row in rows:
        if (row["draws"] != 500 or row["mc"] != 256 or row["steps"] != info["steps"]
                or row["chunk"] != info["chunk"] or row["nonfinite"] or row["b_error"]
                or not all(math.isfinite(row[k]) and row[k] > 0 for k in
                           ("peak_gpu_mb", "peak_reserved_mb", "checkpoint_bytes", "steady_p90_s", "wall_s"))):
            raise ValueError("Invalid short-run measurement " + str(row["cfg"]))
    peak = max(max(r["peak_gpu_mb"], r["peak_reserved_mb"]) for r in rows)
    if not 0 < peak <= .70 * info["total_mb"]:
        raise ValueError("GPU headroom below 30 percent")
    if not 0 < info["host_peak_mb"] * 1.5 <= site["gpu_mem_gb"] * 1024:
        raise ValueError("Insufficient host RAM headroom")
    if info["tmp_peak_bytes"] * 2 > 4 * GIB:
        raise ValueError("Pilot exceeds half the node-local 4 GiB scratch reservation")
    rc = dict(site, gpu_model=info["gpu"], revision=info["identity"]["revision"], pilot_id=info["job"],
              activation_sha256=info["identity"]["activation"], chunk=info["chunk"], gpu_extra=gpu_extra(site))
    cap = slurm.positive(site["concurrency"])
    n = sum(status.CAPACITY.values())
    p90 = {"-".join(map(str, mlp))+"/"+str(made): r["steady_p90_s"]
           for (mlp, made), r in zip(sizes, rows)}
    # Selection has not happened yet. Give every slot the slowest representative rate,
    # two pilot wall times for diagnostics and checkpoint I/O, and a further 2x margin.
    overhead = max(30., 2 * max(r["wall_s"] for r in rows))
    slow = 2000 * max(p90.values()) + overhead
    limit = slurm.positive(site["gpu_max_minutes"])
    def allocation(k):
        minutes, shards = {}, {}
        for stage, count in status.CAPACITY.items():
            width = min(k, int((limit * 30 - 60) / slow))
            if width < 1:
                raise ValueError("One fit would exceed the Slurm walltime limit")
            shards[stage] = math.ceil(count / width)
            minutes[stage] = math.ceil(2 * (60 + width * slow) / 60)
        return minutes, shards

    rc["minutes"], rc["shards"] = allocation(4)
    rc["retry_minutes"], rc["retry_shards"] = allocation(12)
    totals = slurm.describe(slurm.plan(rc))
    low = n * 2000 * min(p90.values()) / 3600
    high = (n * slow + 60 * sum(rc["shards"].values())) / 3600
    # Only an unfinished fit keeps its checkpoint. Prior stages finish before a new
    # one starts. A killed worker may leave one additional incomplete atomic write.
    checkpoint = max(r["checkpoint_bytes"] for r in rows) + MIB
    inflight = 2 * cap * checkpoint
    worst_slots = max(count + rc["shards"][stage] + 2*rc["retry_shards"][stage]
                      for stage, count in status.CAPACITY.items())
    # Budget 1 MiB per scalar record + trace and 1 MiB per job log, with extra
    # space for the tables, plots, metadata and a second copy in the compact archive.
    permanent = 2 * ((n + totals["submitted_slots"]) * MIB + GIB)
    reserve = checkpoint * worst_slots + permanent + 8 * GIB
    files = 2 * (n * 16 + totals["submitted_slots"] * 3 + 1500)
    if site["available_gb"] * 10**9 < reserve or site["available_files"] < files:
        raise ValueError("Insufficient shared space or inodes for %.2f GB, %d files" % (reserve/1e9, files))
    summary = dict(gpu=info["gpu"], torch=info["torch"], cuda=info["cuda"], python=info["python"],
                   driver=info["nvidia_smi"], chunk=info["chunk"], peak_mb=peak, total_mb=info["total_mb"],
                   headroom=1-peak/info["total_mb"], host_peak_mb=info["host_peak_mb"],
                   tmp_peak_bytes=info["tmp_peak_bytes"], tmp_gb=4, step_p90_s=p90, concurrency=cap,
                   max_logical_fits=n, optimistic_compute_gpu_hours=round(low, 2),
                   conservative_full_gpu_hours=round(high, 2), checkpoint_ceiling_bytes=checkpoint,
                   normal_inflight_gb=round(inflight/1e9, 2), worst_temporary_gb=round(checkpoint*worst_slots/1e9, 2),
                   permanent_reserve_gb=round(permanent/1e9, 2), reserve_gb=math.ceil(reserve/1e9),
                   reserve_gib=math.ceil(reserve/GIB), reserve_files=files, main_shards=rc["shards"],
                   minutes=rc["minutes"], retry_shards=rc["retry_shards"], retry_minutes=rc["retry_minutes"],
                   **totals)
    return rc, summary


def budget(root, site):
    if (root / "jobs.json").exists():
        raise RuntimeError("Production already registered")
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
    summary["sacct"] = account
    common.write(root / "budget.json", summary, True)
    common.write(root / "resources.json", rc, True)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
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
