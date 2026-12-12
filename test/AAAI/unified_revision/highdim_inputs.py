"""Prepare and verify same-seed Gaussian data, MFVB donor and aligned R ReLU ESS."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pandas as pd

from test.AAAI.unified_camera_ready.score import split_permutation


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "data/ratflow/unified_revision/inputs/p_gt_n"
SNAP = ROOT / "data/ratflow/camera_ready_hpc_deploy/20261209_seed400_frozen/snapshot"
ORIGINAL = ROOT / "data/ratflow/unified_camera_ready/inputs/p_gt_n/case.json"
MFVB_SLOTS = threading.Semaphore(1)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rel(path):
    return path.resolve().relative_to(ROOT).as_posix()


def save(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Previous case information differs at {path}")
        return
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def phase(module, task, folder, data=None):
    folder.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8", RSCRIPT=os.environ.get("RSCRIPT", "C:/Program Files/R/R-4.5.1/bin/Rscript.exe"))
    cmd = [sys.executable, "-B", "-m", f"test.AAAI.camera_ready_hpc.{module}", "--task", str(task), "--out", str(folder)]
    if data is not None:
        cmd.extend(["--data", str(data)])
    with (folder / "run.log").open("a", encoding="utf-8") as log:
        subprocess.run(cmd, cwd=SNAP, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def verify(case):
    data, ref, par, fit = (ROOT / case[k] for k in ("data", "reference", "donor_parameters", "donor_fit"))
    for key, path in [("data", data), ("reference", ref), ("donor_parameters", par)]:
        if sha(path) != case[key + "_sha256"]:
            raise ValueError(f"Wrong {key} checksum at {path}")
    f = read(fit)
    if (f["setting"], int(f["seed"]), f["method"], f["split_seed"]) != ("p_gt_n", case["seed"], "mfvb", 12345):
        raise ValueError(f"Unmatched native MFVB at {fit}")
    if f.get("data_sha256") and f["data_sha256"] != case["data_sha256"]:
        raise ValueError("MFVB input differs from requested case")
    with np.load(data) as z, np.load(par) as donor:
        tr, va, te = z["train"], z["val"], z["test"]
        order = np.concatenate([tr, va, te])
        np.testing.assert_array_equal(order, np.random.default_rng(12345).permutation(100))
        assert [len(tr), len(va), len(te)] == [60,20,20] and z["X"].shape == (100,500)
        assert (z["beta_true"] != 0).sum() == 10 and float(z["sigma2"]) == 1
        if not all(donor[k].shape == (500,) and np.isfinite(donor[k]).all() for k in ("pip","mean_active","sd_active")):
            raise ValueError("Invalid donor")
        old_sim = ROOT / "data/n100p500/n100p500_input/simple"
        xy = pd.read_csv(old_sim / f"dataframe/seed_{case['seed']}.csv")
        beta = pd.read_csv(old_sim / f"beta_true/seed_{case['seed']}_beta_true.csv")
        np.testing.assert_array_equal(z["X"], xy.drop(columns="y").to_numpy(np.float32))
        np.testing.assert_array_equal(z["y"], xy.y.to_numpy(np.float32))
        np.testing.assert_array_equal(z["beta_true"], beta.beta_true.to_numpy(np.float32))
        posterior = fit.with_name("mfvb_5000.npz" if case["seed"] == 400 else "posterior.npz")
        with np.load(posterior) as saved:
            rng = np.random.default_rng(f["posterior_seed"])
            a = rng.random((5000,500)) < donor["pip"]
            b = (a*rng.normal(donor["mean_active"],donor["sd_active"],size=a.shape)).astype(np.float32)
            for key, expected in (("A",a),("B",b),("pip",donor["pip"])):
                np.testing.assert_array_equal(saved[key], expected)
        np.testing.assert_array_equal(pd.read_csv(ref.with_name("r_beta.csv")).beta_true.to_numpy(np.float32), z["beta_true"])
        r_input = pd.read_csv(ref.with_name("r_input.csv")).to_numpy(np.float32)
        np.testing.assert_array_equal(r_input[split_permutation(100)], np.column_stack([z["y"], z["X"]])[order])
    protocol = read(ref.with_name("reference_protocol.json"))
    keys = ("sampler","family","n_iter","burn","thin","beta_eps","split_seed","smax")
    if tuple(protocol[k] for k in keys) != ("original run(1).R ESS.Gibbs","gaussian",6000,1000,1,.05,12345,100):
        raise ValueError("Unmatched R ESS protocol")
    source = ROOT / "test/AAAI/run.R" if case["seed"] == 400 else ref.parents[3] / "timed_reference.R"
    fingerprint = hashlib.sha256(ref.with_name("r_input.csv").read_bytes() + ref.with_name("r_beta.csv").read_bytes() + source.read_bytes()).hexdigest()
    if fingerprint != protocol["fingerprint"]:
        raise ValueError(f"Original chain data or R code fingerprint mismatch for {ref}")
    summary = pd.read_csv(ref.with_name("mcmc_summary.csv")).iloc[0]
    assert (int(summary.seed), int(summary.n_train), int(summary.n_kept)) == (case["seed"],60,5000)
    draws = pd.read_csv(ref)
    np.testing.assert_array_equal(draws.draw_id, np.arange(5000))
    b = draws[[f"b{j}" for j in range(500)]].to_numpy()
    if not np.isfinite(b).all():
        raise ValueError("Nonfinite R coefficient draws")
    np.testing.assert_allclose((np.abs(b)>.05).mean(axis=0), pd.read_csv(ref.with_name("mcmc_pip.csv")).sort_values("j0").pip)


def process(seed, row, refs):
    folder = WORK / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "case.json").exists():
        verify(read(folder / "case.json"))
        return
    if seed == 400:
        case = read(ORIGINAL)
        verify(case)
        save(folder / "case.json", case)
        print(f"Available seed {seed}: verified accepted case", flush=True)
        return
    task = folder / "task.json"
    save(task, dict(setting="p_gt_n", seed=seed, method="mfvb", row=row, split_seed=12345))
    data = folder / "data/data.npz"
    if not data.with_name("data.json").is_file():
        phase("data", task, data.parent)
    design = read(data.with_name("data.json"))
    if (design["seed"], design["split_seed"], design["data_sha256"]) != (seed, 12345, sha(data)):
        raise ValueError(f"Wrong generated data for {seed}")
    # Start each local chain while the finite set of CPU-heavy MFVB fits is serialized.
    reference = folder / "reference"
    if not (reference / "reference.json").exists() and (reference / "_mcmc_original_R").exists():
        attempts = sorted(folder.glob("reference_retry_*"))
        complete = next((d for d in attempts if (d / "reference.json").is_file()), None)
        reference = complete or folder / f"reference_retry_{len(attempts)+1}"
    ref_job = None
    if not (reference / "reference.json").exists():
        ref_job = refs.submit(phase, "reference", task, reference, data)
    ref = reference / f"_mcmc_original_R/p_gt_n/seed_{seed}/mcmc_beta_draws.csv.gz"
    donor_folder = folder / "mfvb"
    with MFVB_SLOTS:
        if not (donor_folder / "fit.json").exists():
            phase("vi", task, donor_folder, data)
    par = donor_folder / "mfvb.parameters.npz"
    fit = donor_folder / "fit.json"
    if read(fit)["data_sha256"] != sha(data):
        raise ValueError(f"Donor fingerprint failed for seed {seed}")
    case = dict(setting="p_gt_n", seed=seed, data=rel(data), reference=rel(ref), donor_parameters=rel(par),
                donor_fit=rel(fit), data_sha256=sha(data), donor_parameters_sha256=sha(par),
                n=100,p=500,family="gaussian",n_train=60,n_val=20,n_test=20)
    save(folder / "fit_inputs.json", case)
    print(f"Fit inputs ready for seed {seed}", flush=True)
    if ref_job is not None:
        ref_job.result()
    r = read(reference / "reference.json")
    if (r["seed"], r["R_seed"], r["data_sha256"], r["R_source_sha256"]) != (seed, seed, sha(data), sha(SNAP / "test/AAAI/run.R")):
        raise ValueError(f"Wrong R ESS inputs for {seed}")
    case["reference_sha256"] = r["draw_sha256"]
    verify(case)
    save(folder / "case.json", case)
    print(f"Available seed {seed}: verified donor, aligned ESS and 5,000 draws", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(400,410), default=list(range(400,410)))
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seed")
    with (SNAP / "results/ratflow/camera_ready_100C/experiment_matrix.csv").open(encoding="utf-8-sig", newline="") as stream:
        row, = [r for r in csv.DictReader(stream) if (r["setting_id"], r["method_id"]) == ("p_gt_n", "mfvb")]
    with ThreadPoolExecutor(max_workers=args.workers) as refs, ThreadPoolExecutor(max_workers=args.workers+1) as cases:
        jobs = [cases.submit(process, seed, row, refs) for seed in args.seeds]
        for job in as_completed(jobs):
            job.result()
    if set(args.seeds) == set(range(400,410)):
        records = []
        for seed in sorted(args.seeds):
            case = read(WORK / f"seed_{seed}/case.json")
            family_source = (ROOT if seed == 400 else SNAP) / "Python/ratflow/data.py"
            original_r = (ROOT if seed == 400 else SNAP) / "test/AAAI/run.R"
            effective_r = original_r if seed == 400 else (ROOT / case["reference"]).parents[3] / "timed_reference.R"
            case.update(provenance="matched seed-400 preflight" if seed == 400 else "local frozen Gaussian DGP, native MFVB and aligned R ReLU ESS",
                        retained_ESS_draws=5000, ESS_burn=1000, ESS_thin=1, split_seed=12345,
                        data_source_sha256=sha(family_source), R_source_sha256=sha(original_r),
                        R_executed_sha256=sha(effective_r), donor_fit_sha256=sha(ROOT / case["donor_fit"]),
                        source_revision=read(ROOT / case["donor_fit"])["source_revision"],
                        reference_fingerprint=read((ROOT / case["reference"]).with_name("reference_protocol.json"))["fingerprint"])
            records.append(case)
        pd.DataFrame(records).to_csv(WORK / "case_index.csv", index=False)


if __name__ == "__main__":
    main()
