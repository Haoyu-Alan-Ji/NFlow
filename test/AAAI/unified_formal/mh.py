"""Execute the fixed-length manuscript MH timer on one matched formal case."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import time

import numpy as np
import pandas as pd

from Python.ratflow.r_bridge import r_executable, r_permutation


ROOT = Path(__file__).resolve().parents[3]
LEGACY = ROOT / "test/AAAI/historical_mh/run_mh_hard_dss.R"
TARGETS = ROOT / "R/mh_time_projection.R"
LEGACY_LF = "3b4040c18d9a9d12be0f72438530640e266496f002e4fa4579e57288af5388dc"
TARGETS_LF = "3a0c90b7353f7da1af5dc162db937722358ee66b61ce24d0ef959e90069d4388"
FAMILIES = dict(rho025="gaussian", rho050="gaussian", rho075="gaussian",
                poisson="poisson", logistic_raw_scale="logistic")
# A total around 100 seconds was characteristic of the modern kernel (~127 s
# summed). First-chain timing is used only to detect a gross implementation error.
FAST_SUM_S = 200.
PROTOCOL = dict(chains=8, iterations=50000, warmup=10000, proposal_scale=.10,
                split_seed=12345, print_every=5000, threads=1, thinning=1,
                execution="sequential_chains", target="hard DSS: beta=V*I(W>W0)",
                adaptation="every 100 warmup sweeps; target .44; original R rule",
                timing="sum of eight run_chain timers and original eight-chain total")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def effective_source(family):
    """Leave the recovered Gaussian driver intact. Substitute only the GLM likelihood."""
    original = LEGACY.read_text(encoding="utf-8")
    targets = TARGETS.read_text(encoding="utf-8")
    if sha(original.encode()) != LEGACY_LF or sha(targets.encode()) != TARGETS_LF:
        raise ValueError("The manuscript kernel or archived family formulas changed")
    if family == "gaussian":
        return original
    if family not in ("logistic", "poisson"):
        raise ValueError(family)
    line, = (s.strip() for s in targets.splitlines() if s.startswith("      " + family + " = "))
    likelihood = line.split(" = ", 1)[1].rstrip(",")
    start = original.index("  log_post <- function(b) {")
    finish = original.index("  chains <- vector(", start)
    # The non-Gaussian likelihoods come verbatim from the archived pure-R timer.
    # run_chain/new_chain and the complete eight-chain loop remain the original.
    const = "  poisson_constant <- sum(lgamma(y + 1))\n" if family == "poisson" else ""
    replacement = (
        "  y <- dat$y\n" + const + "  log_post <- function(b) {\n"
        "    V <- b[seq_len(p)]\n    W <- b[p + seq_len(p)]\n    W0 <- b[2L * p + 1L]\n"
        "    beta <- V * as.numeric(W > W0)\n    eta <- as.numeric(dat$X %*% beta)\n"
        f"    ll <- {likelihood}\n    ll - 0.5 * (sum(b^2) + d * log(2 * pi))\n  }}\n\n"
    )
    return original[:start] + replacement + original[finish:]


def prepare_input(case, folder, rscript):
    setting, seed = case["setting"], case["seed"]
    path = ROOT / case["data"]
    if sha(path.read_bytes()) != case["data_sha256"]:
        raise ValueError("Formal data checksum differs")
    with np.load(path, allow_pickle=False) as z:
        X, y, truth = z["X"], z["y"], z["beta_true"]
        tr, val, te = (z[k] for k in ("train", "val", "test"))
        family, sigma2 = str(z["family"].item()), float(z["sigma2"])
    n, p = X.shape
    if (n, p) != (160, 100) or family != FAMILIES[setting]:
        raise ValueError(f"Unexpected formal input {setting} {n}x{p} {family}")
    order = np.concatenate([tr, val, te])
    np.testing.assert_array_equal(order, np.random.default_rng(PROTOCOL["split_seed"]).permutation(n))
    if (len(tr), len(val), len(te)) != (96, 32, 32):
        raise ValueError("Unexpected split")
    r_order = r_permutation(n, PROTOCOL["split_seed"], rscript)
    arrange = np.empty(n, dtype=int)
    arrange[r_order] = order
    xy = np.column_stack((y, X))
    ref_csv = (ROOT / case["reference"]).with_name("r_input.csv") if case.get("reference") else None
    xy_file = folder / "r_input.csv"
    if ref_csv and ref_csv.is_file():
        xy_file.write_bytes(ref_csv.read_bytes())
    else:
        # Same row alignment and CSV serialization used by r_bridge.reference.
        pd.DataFrame(xy[arrange], columns=["y"]+[f"x{j+1}" for j in range(p)]).to_csv(xy_file, index=False)
    raw = pd.read_csv(xy_file)
    if raw.columns.tolist() != ["y"]+[f"x{j+1}" for j in range(p)]:
        raise ValueError("Unexpected R design columns")
    np.testing.assert_array_equal(raw.to_numpy(dtype=xy.dtype)[r_order], xy[order])
    beta_file = folder / "r_beta.csv"
    pd.DataFrame({"beta_true":truth}).to_csv(beta_file, index=False)
    manifest = folder / "manifest.csv"
    pd.DataFrame([dict(setting=setting, seed=seed, data_path=xy_file.as_posix(),
                       beta_path=beta_file.as_posix(), sigma2=sigma2 if family=="gaussian" else 1.)]
                 ).to_csv(manifest, index=False)
    train = np.asarray(raw.to_numpy()[r_order[:len(tr)]], dtype="<f8", order="C")
    return manifest, dict(family=family, n_train=len(tr), p=p, data_sha256=case["data_sha256"],
                          r_input_sha256=sha(xy_file.read_bytes()), train_sha256=sha(train.tobytes()))


def run(case, out):
    start = time.perf_counter()
    setting, seed = case["setting"], case["seed"]
    if setting not in FAMILIES or seed not in range(400, 410):
        raise ValueError("Case outside formal MH matrix")
    if int(os.environ.get("SLURM_CPUS_PER_TASK", "1")) != 1:
        raise ValueError("Legacy sequential MH requires one CPU")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pause = out.parent / "FAST_MH_STOP"
    if pause.exists():
        raise RuntimeError(f"MH branch paused: {pause}")
    if (out / "mh_metadata.json").exists():
        raise FileExistsError(f"Completed MH output: {out}")
    import tempfile
    work = Path(tempfile.mkdtemp(prefix="attempt-", dir=out))
    rscript = r_executable(os.environ.get("RSCRIPT", "Rscript"))
    manifest, info = prepare_input(case, work, rscript)
    text = effective_source(info["family"])
    if any(s in text for s in ("dyn.load(", ".Call(", "Rcpp")):
        raise ValueError("Unexpected native MH kernel")
    source = work / "run_mh.R"
    source.write_bytes(text.encode())
    config = dict(**PROTOCOL, setting=setting, seed=seed, family=info["family"],
                  effective_source_sha256=sha(source.read_bytes()), data_sha256=case["data_sha256"],
                  train_sha256=info["train_sha256"])
    config_file = work / "config.json"
    config_file.write_text(json.dumps(config, sort_keys=True, indent=2)+"\n", encoding="utf-8")
    timer = work / "external_time.csv"
    cmd = ["/usr/bin/time", "-f", "%e,%M,%U,%S", "-o", str(timer), rscript,
           str(source), str(manifest), "1", str(work), "8", "50000", "10000", "0.10", "12345", "5000"]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", LC_ALL="C")
    with (work / "R_session.txt").open("w") as log:
        subprocess.run([rscript, "--vanilla", "-e", "sessionInfo()"], stdout=log,
                       stderr=subprocess.STDOUT, env=env, check=True)
    with (work / "R.log").open("w") as log:
        process_start = time.monotonic()
        child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                 text=True, bufsize=1, start_new_session=True)
        try:
            for line in child.stdout:
                log.write(line)
                log.flush()
                if "[mh] chain 1 iteration 50000 " in line:
                    # Use launch time: buffered R output can delay both log lines.
                    first = time.monotonic() - process_start
                    if first * 8 <= FAST_SUM_S:
                        pause.write_text(f"{setting} {seed}: chain 1 completed in {first:.3f} seconds\n")
                if pause.exists():
                    raise RuntimeError(f"Paused {setting} for fast-kernel diagnosis: {pause}")
            if child.wait() != 0:
                raise RuntimeError(f"R failed; see {work/'R.log'}")
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait()
    produced = work / setting / f"seed_{seed}"
    chains_file = produced / "mh_chain_summary.csv"
    summ_file = produced / "mh_runtime_summary.csv"
    chains = pd.read_csv(chains_file)
    rec, = pd.read_csv(summ_file).to_dict("records")
    np.testing.assert_array_equal(chains.chain, np.arange(1,9))
    np.testing.assert_array_equal(chains.chain_seed, seed+100000*np.arange(1,9))
    if (not (chains.n_iter==50000).all() or not (chains.warmup==10000).all()
            or not (chains.postwarmup==40000).all() or not (chains.runtime_s>0).all()
            or not np.isfinite(chains.to_numpy()).all()
            or rec["full_log_posterior_evaluations"] != 8*(1+50000*(2*info["p"]+1))):
        raise ValueError(f"Incomplete fixed-length MH: {work}")
    np.testing.assert_allclose(chains.runtime_s.sum(), rec["mh_runtime_s"], atol=.005)
    if rec["mh_runtime_s"] <= FAST_SUM_S:
        pause.write_text(f"{setting} {seed}: chain sum = {rec['mh_runtime_s']} seconds\n")
        raise RuntimeError(f"MH branch paused for diagnosis: {pause}")
    with timer.open() as f:
        (wall, rss_kib, user_cpu, sys_cpu), = csv.reader(f)
    model = next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                 if s.startswith("model name"))
    meta = dict(**info, setting=setting, seed=seed, config_sha256=sha(config_file.read_bytes()),
                effective_source_sha256=config["effective_source_sha256"], legacy_source_sha256_lf=LEGACY_LF,
                family_formula_source_sha256_lf=TARGETS_LF, runner_sha256=sha(Path(__file__).read_bytes()),
                host=platform.node(), cpu_model=model, slurm_job=os.environ.get("SLURM_JOB_ID"),
                r_process_wall_s=float(wall), peak_RSS_MiB=float(rss_kib)/1024, user_cpu_s=float(user_cpu),
                system_cpu_s=float(sys_cpu), attempt=work.name, job_wall_s=time.perf_counter()-start)
    if not (meta["peak_RSS_MiB"]>0 and meta["r_process_wall_s"]+.05>=rec["total_runtime_s"]):
        raise ValueError("Invalid external timing")
    for path in (chains_file,summ_file):
        (out / path.name).write_bytes(path.read_bytes())
    final = out / "mh_metadata.json"
    temp = final.with_suffix(".tmp")
    temp.write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(final)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(json.loads(args.case.read_text(encoding="utf-8-sig")), args.out)
