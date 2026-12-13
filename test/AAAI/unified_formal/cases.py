"""Link each formal cell to the accepted 100C design, MFVB donor and R ReLU ESS chain."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from Python.ratflow.r_bridge import r_executable, r_permutation


HERE = Path(__file__).resolve().parent
SETTINGS = ("baseline", "rho025", "rho050", "rho075", "poisson", "logistic_raw_scale",
            "weak_signal", "low_snr", "p_gt_n")
SEEDS = range(400, 410)
R_TIMED = {
    "gaussian": "db6fa0d6675c1161b4150a5f5ba7918726afd4c6199c65d7f402d5cf2f5e6837",
    "poisson": "2892d1b3d8b0863c7eeb90fdbce0217a685d99dbdba33fb332993fcfff321352",
    "logistic": "08a685b452c189f032c2046c9db0d6493989cc3865347f25b5a179aea37647fc",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(record, **expected):
    for k, value in expected.items():
        if record.get(k) != value:
            raise ValueError(f"{k}: expected {value!r}, found {record.get(k)!r}")


@lru_cache(maxsize=2)
def permutation(n):
    return r_permutation(n, 12345, r_executable(os.environ.get("RSCRIPT", "Rscript")))


def snapshot(archive):
    root = archive / "snapshot"
    frozen = read(HERE.parent / "final_10seed/source_hashes.json")
    for name in ("test/AAAI/run.R", "Python/ratflow/r_bridge.py", "test/AAAI/camera_ready_hpc/data.py",
                 "test/AAAI/camera_ready_hpc/reference.py", "test/AAAI/camera_ready_hpc/vi.py",
                 "AAAI27_rebuttal_verified/rebuttal27/mfvb.py", "results/ratflow/camera_ready_100C/experiment_matrix.csv"):
        if digest(root / name) != frozen[name]:
            raise ValueError(f"Changed 100C source: {name}")
    with (root / "results/ratflow/camera_ready_100C/experiment_matrix.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {r["setting_id"]: r for r in csv.DictReader(f) if r["method_id"]=="mfvb"}
    return frozen, rows


def case_for(archive, setting, seed, frozen, row):
    cell = archive / "runs" / setting / f"seed_{seed}"
    accepted = read(cell / "accepted.json")
    require(accepted, seed=seed)
    attempt = (archive / accepted["attempt"]).resolve()
    if attempt.parent != cell / "attempts" or "mfvb" not in accepted["methods"]:
        raise ValueError(f"Wrong accepted attempt: {attempt}")
    inputs, ref, fit = attempt / "data", attempt / "reference", attempt / "methods/mfvb/fit"
    data_path, par_path, fit_path = inputs / "data.npz", fit / "mfvb.parameters.npz", fit / "fit.json"
    data, ref_info, donor = read(inputs/"data.json"), read(ref/"reference.json"), read(fit_path)
    fam = {"poisson":"poisson","logistic_raw_scale":"logistic"}.get(setting,"gaussian")
    n, p = (100,500) if setting=="p_gt_n" else (160,100)
    sizes = {"train":int(.60*n), "val":int(.20*n), "test":int(.20*n)}
    dsha = digest(data_path)
    identity = dict(setting=setting, seed=seed, split_seed=12345, data_sha256=dsha)
    matrix_hash = frozen["results/ratflow/camera_ready_100C/experiment_matrix.csv"]
    require(data, **identity, n=n, p=p, family=fam, split_counts=sizes, matrix_sha256=matrix_hash)
    common = dict(n_iter=6000, burn=1000, smax=100, thin=1, beta_eps=.05)
    require(ref_info, **identity, **common, R_seed=seed, retained_draws=5000, matrix_sha256=matrix_hash,
            coefficient_mapping="V * pmax(W - W0, 0)", R_source_sha256=frozen["test/AAAI/run.R"],
            R_timed_source_sha256=R_TIMED[fam])
    require(donor, **identity, method="mfvb", draws=5000, family=fam, training_seed=seed, posterior_seed=seed+130000,
            source_revision="31fb5f3056c439b3b3e1e2246636fb0bb4fa69d0", frozen_matrix_row=row,
            em_iterations=30 if fam=="gaussian" else 0, training_epochs=710 if fam=="gaussian" else 700)
    rd = (ref / ref_info["reference_dir"]).resolve()
    if not rd.is_relative_to(ref) or rd.name != f"seed_{seed}":
        raise ValueError(f"Unexpected R reference directory {rd}")
    reference_path = rd / "mcmc_beta_draws.csv.gz"
    protocol = read(rd / "reference_protocol.json")
    require(protocol, **common, split_seed=12345, sampler="original run(1).R ESS.Gibbs", family=fam)
    timed = ref / "timed_reference.R"
    actual = timed if fam=="gaussian" else rd / f"run_original_ESS_{fam}_likelihood_extension.R"
    fingerprint = hashlib.sha256((rd/"r_input.csv").read_bytes()+(rd/"r_beta.csv").read_bytes()+timed.read_bytes()).hexdigest()
    if (fingerprint!=protocol["fingerprint"] or digest(timed)!=R_TIMED["gaussian"]
            or digest(actual)!=R_TIMED[fam] or digest(reference_path)!=ref_info["draw_sha256"]):
        raise ValueError(f"Archived R chain inputs or source differ: {rd}")
    with np.load(data_path, allow_pickle=False) as z:
        X, y, truth = z["X"], z["y"], z["beta_true"]
        order = np.concatenate([z[name] for name in sizes])
        np.testing.assert_array_equal(order, np.random.default_rng(12345).permutation(n))
        if (X.shape!=(n,p) or y.shape!=(n,) or truth.shape!=(p,) or np.count_nonzero(truth)!=10
                or any(len(z[k])!=v for k,v in sizes.items()) or str(z["family"].item())!=fam):
            raise ValueError(f"Wrong frozen design: {data_path}")
        raw = pd.read_csv(rd / "r_input.csv")
        if raw.columns.tolist() != ["y"] + [f"x{j+1}" for j in range(p)]:
            raise ValueError(f"Wrong R columns: {rd}")
        np.testing.assert_array_equal(raw.to_numpy(dtype=X.dtype)[permutation(n)], np.column_stack([y,X])[order])
        np.testing.assert_array_equal(pd.read_csv(rd/"r_beta.csv").beta_true.to_numpy(dtype=truth.dtype), truth)
    with np.load(par_path, allow_pickle=False) as par, np.load(fit/"posterior.npz", allow_pickle=False) as post:
        q,m,s = [par[k] for k in ("pip","mean_active","sd_active")]
        if any(a.shape!=(p,) for a in (q,m,s)) or not np.isfinite([q,m,s]).all() or np.any(s<=0) or np.any((q<0)|(q>1)):
            raise ValueError(f"Invalid conditional MFVB parameters: {par_path}")
        rng = np.random.default_rng(donor["posterior_seed"])
        a = rng.random((5000,p))<q
        b = (a*rng.normal(m,s,size=a.shape)).astype(np.float32)
        np.testing.assert_array_equal(post["A"],a)
        np.testing.assert_array_equal(post["B"],b)
        np.testing.assert_array_equal(post["pip"], a.mean(0) if setting=="logistic_raw_scale" else q)
    score = read(fit.parent/"score/score.json")
    require(score, setting=setting, seed=seed, method="mfvb", data_sha256=dsha,
            reference_sha256=ref_info["draw_sha256"], posterior_sha256=digest(fit/"posterior.npz"))
    draws = pd.read_csv(reference_path)
    if draws.columns.tolist() != ["draw_id"]+[f"b{j}" for j in range(p)]:
        raise ValueError(f"Unexpected R draw columns: {rd}")
    np.testing.assert_array_equal(draws.draw_id, np.arange(5000))
    beta = draws.iloc[:,1:].to_numpy()
    if not np.isfinite(beta).all():
        raise ValueError(f"Nonfinite R draws: {rd}")
    np.testing.assert_allclose((np.abs(beta)>.05).mean(0), pd.read_csv(rd/"mcmc_pip.csv").sort_values("j0").pip)
    return dict(**identity, data=str(data_path), reference=str(reference_path), reference_sha256=ref_info["draw_sha256"],
                donor_parameters=str(par_path), donor_parameters_sha256=digest(par_path), donor_fit=str(fit_path),
                donor_fit_sha256=digest(fit_path), n=n, p=p, family=fam, n_train=sizes["train"], n_val=sizes["val"],
                n_test=sizes["test"], reference_fingerprint=fingerprint, R_source_sha256=ref_info["R_source_sha256"],
                R_executed_sha256=ref_info["R_timed_source_sha256"], accepted_attempt=accepted["attempt"])


def run(archive, work):
    archive = archive.resolve()
    frozen, rows = snapshot(archive)
    for setting in SETTINGS:
        directory = work / "cases" / setting
        directory.mkdir(parents=True, exist_ok=True)
        for seed in SEEDS:
            case = case_for(archive, setting, seed, frozen, rows[setting])
            dst = directory / f"seed_{seed}.json"
            if dst.exists():
                if read(dst)!=case:
                    raise ValueError(f"Existing formal case differs: {dst}")
            else:
                with NamedTemporaryFile(mode="w", dir=directory, encoding="utf-8", delete=False) as tmp:
                    json.dump(case, tmp, indent=2, allow_nan=False)
                    tmp.write("\n")
                Path(tmp.name).replace(dst)
        print(f"Verified {setting} seeds 400-409", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--work", required=True, type=Path)
    args = cli.parse_args()
    run(args.archive,args.work)
