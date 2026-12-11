"""Eight parallel hard-DSS MH chains, continued from exact R RNG checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np

from .mh_diagnostics import assess

HERE = Path(__file__).resolve().parent
CHAINS = 8
CHUNK = 5_000
ROUND = 50_000
WARMUP = 10_000
REQUEUE = 75
stop_at_boundary = False


def stop_requested(signum, frame):
    global stop_at_boundary
    stop_at_boundary = True


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


def prepare_kernel(out):
    build = out / "kernel" / socket.gethostname()
    build.mkdir(parents=True, exist_ok=True)
    driver = HERE / "mh_kernel.cpp"
    tag = hashlib.sha256(driver.read_bytes()).hexdigest()[:16]
    library = build / ("mh_kernel_" + tag + ".so")
    if not library.exists():
        # R CMD SHLIB creates the object beside its source. Build a private copy.
        scratch = Path(tempfile.mkdtemp(dir=build, prefix="build-"))
        shutil.copy2(driver, scratch / driver.name)
        env = dict(os.environ, PKG_CXXFLAGS="-ffp-contract=off")
        with (scratch / "compiler.log").open("wb") as log:
            subprocess.run(["R", "CMD", "SHLIB", "-o", library.name, driver.name],
                           cwd=scratch, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        (scratch / library.name).replace(library)
    return library


def work_identity(task, path, out):
    with np.load(path, allow_pickle=False) as data:
        train = data["train"]
        X = np.asarray(data["X"][train], dtype="<f8", order="F")
        y = np.asarray(data["y"][train], dtype="<f8")
        family = str(data["family"].item())
        if X.shape[0] != len(y) or not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Nonfinite MH training data or incompatible row counts")
        sigma2 = float(data["sigma2"].item()) if family == "gaussian" else 1.0
    data_bytes = X.tobytes(order="F") + y.tobytes()
    sig = dict(setting=task["setting"], seed=int(task["seed"]), n_train=X.shape[0], p=X.shape[1],
               family=family, sigma2=sigma2, split_seed=12345, chains=CHAINS,
               data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               train_sha256=hashlib.sha256(data_bytes).hexdigest(),
               kernel_sha256=hashlib.sha256((HERE / "mh_kernel.cpp").read_bytes()).hexdigest(),
               driver_sha256=hashlib.sha256((HERE / "mh_chain.R").read_bytes()).hexdigest(),
               target="iid N(0,1) V,W,W0; beta = V * (W > W0); training-set likelihood",
               layout="little-endian float64; one full ordered (V[1:p], W[1:p], W0) per row, including warmup",
               init="independent N(0,1), R seeds = data seed + 100000 * chain (1..8)",
               proposal_initial_sd=0.10, warmup=WARMUP, adapt_every=100, target_accept=0.44,
               thinning=1, initial_iterations=ROUND, extension_step=ROUND, checkpoint_sweeps=CHUNK,
               diagnostics="postwarmup pooled across eight chains; Rhat <= 1.01, bulk/tail ESS >= 400")
    identity = out / "protocol.json"
    dataset = out / "train.bin"
    if identity.exists():
        if load(identity) != sig or hashlib.sha256(dataset.read_bytes()).hexdigest() != sig["train_sha256"]:
            raise ValueError("MH resume would mix incompatible data or chain protocols")
    else:
        dataset.write_bytes(data_bytes)
        save(identity, sig)
    return sig, dataset


def run_chunk(out, protocol, dataset, kernel, start):
    chunks = out / "chunks"
    chunks.mkdir(exist_ok=True)
    end = start + CHUNK
    target = chunks / f"{end:010d}"
    scratch = Path(tempfile.mkdtemp(prefix=f"attempt-{end:010d}-", dir=chunks))
    family_code = {"gaussian": 0, "logistic": 1, "poisson": 2}[protocol["family"]]
    p = protocol["p"]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1")

    def one(chain):
        prefix = f"chain_{chain}"
        old = chunks / f"{start:010d}" / (prefix + ".rds")
        raw = scratch / (prefix + ".bin")
        state = scratch / (prefix + ".rds")
        detail = scratch / (prefix + ".csv")
        seed = protocol["seed"] + 100_000 * chain
        cmd = ["Rscript", "--vanilla", str(HERE / "mh_chain.R"), str(kernel), str(dataset),
               str(protocol["n_train"]), str(p), str(family_code), str(protocol["sigma2"]),
               str(seed), str(start), str(CHUNK), str(old), str(raw), str(state), str(detail)]
        started_utc = utc()
        before = time.perf_counter()
        with (scratch / (prefix + ".log")).open("wb") as log:
            worker = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            _, status, usage = os.wait4(worker.pid, 0)
            worker.returncode = os.waitstatus_to_exitcode(status)
        after = time.perf_counter()
        if worker.returncode != 0:
            raise RuntimeError(f"MH chain {chain} exited {worker.returncode}: {scratch}/{prefix}.log")
        if raw.stat().st_size != CHUNK*(2*p+1)*8 or not state.is_file():
            raise ValueError(f"Missing latent draws or checkpoint: {scratch}/{prefix}")
        with detail.open() as infile:
            timings = next(csv.DictReader(infile))
        return dict(chain=chain, seed=seed, start_iteration=start, end_iteration=end,
                    start_utc=started_utc, end_utc=utc(), wall_s=after-before,
                    cpu_user_s=usage.ru_utime, cpu_system_s=usage.ru_stime,
                    peak_rss_bytes=int(usage.ru_maxrss)*1024,
                    kernel_wall_s=float(timings["kernel_wall_s"]), kernel_cpu_s=float(timings["kernel_cpu_s"]),
                    accepted=int(timings["accepted"]), proposals=int(timings["proposals"]),
                    start_monotonic=before, end_monotonic=after, command=cmd)

    with ThreadPoolExecutor(max_workers=CHAINS) as pool:
        records = list(pool.map(one, range(1, CHAINS+1)))
    parallel = max(r["end_monotonic"] for r in records) - min(r["start_monotonic"] for r in records)
    metadata = dict(start_iteration=start, end_iteration=end, parallel_wall_s=parallel,
                    hostname=socket.gethostname(), job_id=os.environ.get("SLURM_JOB_ID"),
                    array_task=os.environ.get("SLURM_ARRAY_TASK_ID"), cpu_count=CHAINS,
                    parallel_wall_scope="first R process launch to last R process exit",
                    directory_during_execution=scratch.name, chains=records)
    save(scratch / "timing.json", metadata)
    scratch.rename(target)  # commit all eight raw outputs and RNG states together
    return metadata


def completed_chunks(out):
    chunks = out / "chunks"
    paths = sorted(path for path in chunks.glob("[0-9]*") if path.name.isdecimal())
    if [int(path.name) for path in paths] != list(range(CHUNK, CHUNK*(len(paths)+1), CHUNK)):
        raise ValueError("Nonconsecutive complete MH chunks")
    return paths


def remaining_seconds():
    if stop_at_boundary:
        return 0.
    end = os.environ.get("SLURM_JOB_END_TIME")
    return max(0., int(end)-time.time()) if end and end.isdigit() and int(end)>0 else float("inf")


def run(task, path, out):
    import fcntl
    out.mkdir(parents=True, exist_ok=True)
    with (out / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, dataset = work_identity(task, path, out)
        if (out / "summary.json").is_file():
            return 0
        if int(os.environ.get("SLURM_CPUS_PER_TASK", CHAINS)) < CHAINS:
            raise RuntimeError("The simultaneous eight-chain job requires at least eight allocated CPUs")
        kernel = prepare_kernel(out)
        paths = completed_chunks(out)
        timings = [load(p / "timing.json") for p in paths]
        while True:
            steps = len(paths)*CHUNK
            if steps and steps % ROUND == 0:
                rounds = out / "rounds"
                rounds.mkdir(exist_ok=True)
                round_dir = rounds / f"{steps:010d}"
                if not round_dir.exists():
                    last = rounds / f"{steps-ROUND:010d}" / "summary.json"
                    forecast = (load(last)["diagnostic_wall_s"] * steps/(steps-ROUND)
                                if last.exists() else 120.)
                    if remaining_seconds() < 120+1.4*forecast:
                        return REQUEUE
                    tmp = Path(tempfile.mkdtemp(prefix=f"attempt-{steps:010d}-", dir=rounds))
                    result = assess(tmp, protocol, path, paths, timings, CHUNK, WARMUP)
                    save(tmp / "summary.json", result)
                    tmp.rename(round_dir)
                result = load(round_dir / "summary.json")
                if result["converged"]:
                    save(out / "summary.json", result)
                    return 0
                save(out / "extension.json", dict(from_iteration=steps, target_iteration=steps+ROUND,
                     previous_diagnostics=str(round_dir.relative_to(out) / "summary.json"),
                     reason=result["extension_reason"], recorded_utc=utc()))
            forecast = max((t["parallel_wall_s"] for t in timings[-3:]), default=60.)
            if remaining_seconds() < 120 + 1.5*forecast:
                return REQUEUE
            timing = run_chunk(out, protocol, dataset, kernel, steps)
            timings.append(timing)
            paths.append(out / "chunks" / f"{steps+CHUNK:010d}")


def main():
    if sys.byteorder != "little":
        raise RuntimeError("The archived chain storage format requires a little-endian machine")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGUSR1, stop_requested)
    return run(load(args.task), args.data.resolve(), args.out.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
