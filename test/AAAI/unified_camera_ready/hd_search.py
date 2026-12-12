"""Seed-400 p>n search. Run as a module with prepare, fit, score, or summarize."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from .freeze import method_rows


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "data/ratflow/unified_camera_ready"
SEARCH = WORK / "p_gt_n_search"
CASE = WORK / "inputs/p_gt_n/case.json"
OUT = ROOT / "results/ratflow/unified_camera_ready"
# The adjacent contrasts change calibration, depth and temperature in order.
CANDIDATES = {
    "a_k4_direct": (4, .075, False),
    "b_k4_calibrated": (4, .075, True),
    "c_k8_calibrated": (8, .075, True),
    "d_k8_lower_tau": (8, .05, True),
}


def config(name):
    depth, temperature, calibrated = CANDIDATES[name]
    cfg = dict(K=depth, temperature=temperature, learning_rate=5e-6, lr_stage_decay=.9,
               lr_floor_fraction=.5, elbo_samples=64, checkpoint_statistic="checkpoint_score",
               checkpoint_min_epoch=25, checkpoint_spacing=25,
               gate_logit_slope=1.15 if calibrated else 1., gate_logit_offset=.75 if calibrated else 0.,
               slab_mean_factor=1., slab_sd_factor=1.18 if calibrated else 1.)
    return dict(method_rows("p_gt_n", cfg, [100, 10])["rat"], seed=400)


def verify_case():
    from Python.ratflow.runner import canonical_splits
    from test.AAAI.camera_ready_hpc.data import generate
    from .score import split_permutation

    c = json.loads(CASE.read_text(encoding="utf-8"))
    for key in ("data", "reference", "donor_parameters"):
        if hashlib.sha256((ROOT / c[key]).read_bytes()).hexdigest() != c[key + "_sha256"]:
            raise ValueError(f"File hash differs for {key}")
    with np.load(ROOT / c["data"]) as z:
        dataset = generate("p_gt_n", 400, 100, 500)
        splits, _, _ = canonical_splits(dataset, 12345)
        for key in ("X", "y", "beta_true"):
            np.testing.assert_array_equal(z[key], getattr(dataset, key))
        order = np.concatenate([z[key] for key in ("train", "val", "test")])
        for key in splits:
            np.testing.assert_array_equal(z[key], splits[key])
        refdir = (ROOT / c["reference"]).parent
        raw = refdir / "r_input.csv"
        raw_beta = refdir / "r_beta.csv"
        ordered = pd.read_csv(raw).to_numpy(dtype=np.float32)[split_permutation(100)]
        np.testing.assert_array_equal(ordered, np.column_stack([z["y"], z["X"]])[order])
        np.testing.assert_array_equal(pd.read_csv(raw_beta).beta_true.to_numpy(dtype=np.float32), z["beta_true"])
        protocol = json.loads((refdir / "reference_protocol.json").read_text(encoding="utf-8"))
        fingerprint = hashlib.sha256(raw.read_bytes() + raw_beta.read_bytes() + (ROOT / "test/AAAI/run.R").read_bytes()).hexdigest()
        if fingerprint != protocol["fingerprint"]:
            raise ValueError("R data and ReLU ESS source differ from saved reference")
    fit = json.loads((ROOT / c["donor_fit"]).read_text(encoding="utf-8"))
    if (fit["method"], fit["setting"], fit["seed"], fit["split_seed"]) != ("mfvb", "p_gt_n", 400, 12345):
        raise ValueError("Incorrect MFVB donor")
    with np.load(ROOT / c["donor_parameters"]) as par, np.load((ROOT / c["donor_fit"]).with_name("mfvb_5000.npz")) as original:
        rng = np.random.default_rng(fit["posterior_seed"])
        active = rng.random((5000, 500)) < par["pip"]
        beta = (active * rng.normal(par["mean_active"], par["sd_active"], size=active.shape)).astype(np.float32)
        for k, arr in [("A", active), ("B", beta), ("pip", par["pip"])]:
            np.testing.assert_array_equal(original[k], arr)


def prepare():
    verify_case()
    for name in CANDIDATES:
        folder = SEARCH / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "cell.json"
        cfg = config(name)
        if path.exists():
            if cfg != json.loads(path.read_text(encoding="utf-8")):
                raise ValueError(f"Candidate already frozen with different values at {path}")
        else:
            path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def run_one(name, step):
    folder = SEARCH / name
    run_dir = folder / "rat"
    if step == "fit":
        if (run_dir / "fit.json").exists():
            return
        command = ["--config", folder / "cell.json", "--case", CASE, "--out", run_dir]
    else:
        if (run_dir / "score.csv").exists():
            return
        command = ["--setting", "p_gt_n", "--method", "rat", "--run", run_dir]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (folder / f"{step}.log").open("a", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-u", "-m", f"test.AAAI.unified_camera_ready.{step}", *command],
                       cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def summarize():
    rows = []
    for name in CANDIDATES:
        run_dir = SEARCH / name / "rat"
        cfg = config(name)
        row = pd.read_csv(run_dir / "score.csv").iloc[0].to_dict()
        keys = ["K", "temperature", "learning_rate", "elbo_samples", "gate_logit_slope",
                "gate_logit_offset", "slab_mean_factor", "slab_sd_factor", "full_budget"]
        rows.append(dict(row, candidate=name, **{k: cfg[k] for k in keys if k not in row},
                         config_path=(SEARCH / name / "cell.json").relative_to(ROOT).as_posix()))
    matrix = pd.DataFrame(rows)
    # Joint, then marginal recovery on all ten planned pairs/coordinates.
    eligible = matrix.loc[(matrix.valid_pairs == 10) & (matrix.valid_marginals == 10) &
                          np.isfinite(matrix.pairwise_SKL) & np.isfinite(matrix.marginal_SKL)]
    if eligible.empty:
        raise RuntimeError("All p>n candidates have missing posterior distances. Inspect per-pair coverage.")
    best = eligible.sort_values(["pairwise_SKL", "marginal_SKL", "fit_seconds", "candidate"]).index[0]
    matrix["selected"] = matrix.index == best
    matrix["candidate_selection_rule"] = ("Among fits with 10/10 valid pairs and marginals, rank by lowest "
                                          "pairwise SKL, then marginal SKL, then fit time")
    OUT.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(OUT / "p_gt_n_seed400_candidates.csv", index=False)
    print(matrix[["candidate", "pairwise_SKL", "marginal_SKL", "TPR", "FPR", "support_size",
                  "fit_seconds", "peak_RSS_MiB", "selected"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "fit", "score", "summarize"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.step == "prepare":
        prepare()
    elif args.step == "summarize":
        summarize()
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_one, CANDIDATES, [args.step] * len(CANDIDATES)))
