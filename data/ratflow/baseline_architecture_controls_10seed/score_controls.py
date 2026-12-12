"""Score the two Gaussian controls on the ten accepted local camera-ready cases."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import wasserstein_distance
from threadpoolctl import threadpool_limits

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[2]
DATA = ROOT / "data/ratflow"
OUT = ROOT / "results/ratflow" / WORK.name
SNAP = DATA / "camera_ready_hpc_deploy/20261209_seed400_frozen/snapshot"
sys.path.insert(0, str(SNAP))
sys.path.insert(1, str(DATA / "camera_ready_hpc_tables"))
from Python.ratflow.r_bridge import r_executable, r_permutation
from test.AAAI.camera_ready_hpc.score import evaluate
from test.AAAI.camera_ready_hpc.summarize import main_summary
from test.AAAI.camera_ready_hpc.vi import guarded_function
from build_tables import paired_stat

SEEDS = tuple(range(400, 410))
METHODS = ("affine", "semantic_affine_control")
PERFORMANCE = ["pairwise_SKL", "marginal_SKL", "marginal_W1", "PIP_RMSE",
               "Brier", "TPR", "FPR", "AUROC", "AUPRC", "support_size", "test_MSE",
               "Wasserstein_SW2"]
COST = ["fit_seconds", "generation_seconds", "total_seconds", "peak_RSS_MiB"]
DECODER = "continuous_sigmoid"

# An inclusion event is available for PIP selection, while a continuous
# coefficient can be nonzero on either side of the inclusion threshold.
# Preserve the frozen grids, pair ordering, selection and prediction formulas.
evaluate_continuous = guarded_function(evaluate, [
    (" or np.any(beta[~active] != 0)", ""),
    ("Coefficient draws must be finite, with zero decoded inactive coefficients",
     "Coefficient draws and matched reference draws must be finite"),
], {})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def r_split_order():
    rscript = os.environ.get("RSCRIPT") or shutil.which("Rscript") or r_executable("C:/Program Files/R/R-4.5.1/bin/Rscript.exe")
    return r_permutation(160, 12345, rscript)


def load_case(seed, archived):
    case = json.loads((DATA / f"local_tuning_10seed/fixed/baseline/seed_{seed}/case.json").read_text())
    data_path, ref_path = Path(case["data"]), Path(case["reference"])
    for key, path in [("data_sha256", data_path), ("reference_sha256", ref_path)]:
        if digest(path) != case[key] or set(archived[key]) != {case[key]}:
            raise ValueError(f"Files differ from frozen local seed {seed}: {path}")
    with np.load(data_path, allow_pickle=False) as bundle:
        data = dict(bundle)
    beta = data["beta_true"]
    if data["X"].shape != (160, 100) or np.count_nonzero(beta) != 10:
        raise ValueError(f"Unexpected Gaussian baseline design for seed {seed}")
    protocol = json.loads(ref_path.with_name("reference_protocol.json").read_text())
    if [protocol[k] for k in ("sampler", "family", "n_iter", "burn", "thin", "split_seed")] != [
            "original run(1).R ESS.Gibbs", "gaussian", 6000, 1000, 1, 12345]:
        raise ValueError(f"Incorrect R ESS protocol for seed {seed}")
    order = np.concatenate([data[k] for k in ("train", "val", "test")])
    np.testing.assert_array_equal(np.sort(order), np.arange(160))
    ref_input = pd.read_csv(ref_path.with_name("r_input.csv")).to_numpy(dtype=data["X"].dtype)
    np.testing.assert_array_equal(ref_input[r_split_order()], np.column_stack([data["y"], data["X"]])[order])
    np.testing.assert_array_equal(np.ravel(pd.read_csv(ref_path.with_name("r_beta.csv"))).astype(beta.dtype), beta)
    table = pd.read_csv(ref_path)
    np.testing.assert_array_equal(table.draw_id, np.arange(5000))
    reference = table[[f"b{j}" for j in range(100)]].to_numpy(dtype=np.float64)
    ref_pip = pd.read_csv(ref_path.with_name("mcmc_pip.csv")).sort_values("j0")
    np.testing.assert_allclose(ref_pip.pip, (np.abs(reference) > .05).mean(axis=0))
    return data, reference, case


def score_fit(seed, method, data, reference, case):
    run = WORK / method / f"seed_{seed}"
    fit_path = run / "fit.json"
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    if fit.get("posterior_schema") != "continuous_gate_v1":
        raise ValueError(f"Continuous posterior archive required: {fit_path}")
    if (fit["seed"], fit["method"], fit["data_sha256"], fit["reference_sha256"]) != (
            seed, method, case["data_sha256"], case["reference_sha256"]):
        raise ValueError(f"Fit used a different case: {run}")
    archive = run / "posterior.npz"
    posterior_hash = digest(archive)
    if posterior_hash != fit["posterior_sha256"]:
        raise ValueError(f"Posterior archive changed: {archive}")
    with np.load(archive, allow_pickle=False) as post:
        beta, events, pip = post["B"], post["A"], post["PIP"]
    if not np.isin(events, (0, 1)).all():
        raise ValueError(f"Invalid inclusion events: {archive}")
    included = events.astype(bool)
    if not np.any(beta[~included] != 0):
        raise ValueError(f"Expected continuous coefficients below the inclusion threshold: {archive}")
    task = {"seed": seed, "setting": "baseline", "method": method}
    stats, features, pairs, predictions, definitions = evaluate_continuous(
        task, data, beta, included, pip, reference)
    stats["coefficient_decoder"] = DECODER
    active = np.flatnonzero(data["beta_true"])
    order = sorted(active, key=lambda j: -abs(data["beta_true"][j]))
    desired = [(order[i]+1, k+1) for i in range(len(order)) for k in order[i+1:]][:10]
    if list(pairs[["j", "k"]].itertuples(index=False, name=None)) != desired:
        raise ValueError(f"Unexpected predefined pairs: {run}")
    # Equal draw counts give the empirical 1-Wasserstein distance directly.
    w1 = np.abs(np.sort(beta[:, active].astype(float), axis=0) -
                np.sort(reference[:, active], axis=0)).mean(axis=0)
    np.testing.assert_allclose(w1, [wasserstein_distance(beta[:, j], reference[:, j]) for j in active])
    features["marginal_W1"] = np.nan
    features.loc[active, "marginal_W1"] = w1
    stats["marginal_W1"] = float(np.median(w1))
    np.testing.assert_allclose(stats["PIP_RMSE"] ** 2, stats["Brier"])
    np.testing.assert_allclose(stats["test_MSE"], predictions.loss.mean())
    np.testing.assert_allclose(fit["fit_seconds"] + fit["generation_seconds"], fit["total_seconds"])
    if not all(np.isfinite(fit[k]) and fit[k] > 0 for k in COST):
        raise ValueError(f"Invalid runtime or memory measurement: {run}")
    stats.update({k: definitions[k] for k in ("valid_pairs", "total_pairs", "valid_marginals", "total_marginals")})
    stats.update({k: fit[k] for k in [*COST, "selected_epoch", "selected_checkpoint", "training_epochs"]})
    stats.update(data_sha256=case["data_sha256"], reference_sha256=case["reference_sha256"],
                 posterior_sha256=posterior_hash, fit_sha256=digest(fit_path),
                 data_path=Path(case["data"]).relative_to(ROOT).as_posix(),
                 reference_path=Path(case["reference"]).relative_to(ROOT).as_posix(),
                 posterior_path=archive.relative_to(ROOT).as_posix(), fit_path=fit_path.relative_to(ROOT).as_posix())
    for name, frame in [("features", features), ("pairs", pairs), ("predictions", predictions),
                        ("score_continuous", pd.DataFrame([stats]))]:
        frame["coefficient_decoder"] = DECODER
        tmp = run / f"{name}.csv.partial"
        frame.to_csv(tmp, index=False)
        tmp.replace(run / f"{name}.csv")
    return stats


def collect():
    rows = [pd.read_csv(WORK / m / f"seed_{s}/score_continuous.csv", keep_default_na=False, na_values=[""])
            for m in METHODS for s in SEEDS]
    per_seed = pd.concat(rows, ignore_index=True)
    if sorted(zip(per_seed.method, per_seed.seed)) != [(m, s) for m in METHODS for s in SEEDS]:
        raise ValueError("Expected both controls on all 10 distinct seeds")
    if not per_seed.coefficient_decoder.eq(DECODER).all():
        raise ValueError("Mixed coefficient decoders")
    for row in per_seed.itertuples():
        posterior = ROOT / row.posterior_path
        fit_path = ROOT / row.fit_path
        fit = json.loads(fit_path.read_text())
        if digest(fit_path) != row.fit_sha256 or digest(posterior) != row.posterior_sha256:
            raise ValueError(f"Posterior or fit changed after scoring: {posterior}")
        with np.load(posterior, allow_pickle=False) as z:
            margin = z["u"] - z["t"]
            expected_beta = z["s"] * expit(margin / fit["selected_temperature"])
            np.testing.assert_allclose(z["B"], expected_beta, rtol=1e-6, atol=1e-7)
            np.testing.assert_array_equal(z["A"], margin > 0)
            np.testing.assert_array_equal(z["PIP"], (margin > 0).mean(axis=0))
    OUT.mkdir(exist_ok=True, parents=True)
    paper = main_summary(per_seed, [{"setting":"baseline", "rows": METHODS, "seeds": SEEDS}])
    intervals = []
    for metric in PERFORMANCE + COST:
        if metric in COST or metric == "marginal_W1":
            values = paired_stat(per_seed, metric, np.median if metric in COST else np.mean)
            for method, est in values.items():
                intervals.append((method, metric, est.value, est.lo, est.hi, est.n))
        else:
            values = paper[paper.metric == metric]
            for row in values.itertuples():
                intervals.append((row.method, metric, row.mean, row.mean_ci95_lower, row.mean_ci95_upper, row.paired_valid_n))
    ci = pd.DataFrame(intervals, columns=["method", "metric", "estimate", "ci95_low", "ci95_high", "paired_seeds"])
    ci.insert(1, "coefficient_decoder", DECODER)
    ci.to_csv(WORK / "bootstrap_intervals.csv", index=False)
    summary = ci.pivot(index="method", columns="metric", values="estimate")[PERFORMANCE + COST].copy()
    for method, group in per_seed.groupby("method"):
        summary.loc[method, "valid_pairs"] = group.valid_pairs.sum()
        summary.loc[method, "total_pairs"] = group.total_pairs.sum()
    summary.insert(0, "seeds", 10)
    summary.insert(0, "coefficient_decoder", DECODER)
    summary.to_csv(OUT / "summary.csv")
    front = ["setting", "method", "seed", "coefficient_decoder", *PERFORMANCE, *COST, "selected_epoch", "selected_checkpoint"]
    per_seed[front + [k for k in per_seed if k not in front]].to_csv(OUT / "per_seed_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--method", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--collect", action="store_true", help="Build the tables from the twenty completed scores")
    args = parser.parse_args()
    if args.collect:
        collect()
    else:
        prior = pd.read_csv(ROOT / "results/ratflow/final_10seed/local/per_seed_scores.csv")
        with threadpool_limits(limits=1):
            for s in args.seed:
                design, ref, accepted = load_case(s, prior[(prior.setting == "baseline") & (prior.seed == s)])
                for m in args.method:
                    result = score_fit(s, m, design, ref, accepted)
                    print(f"{m} {s}: pairwise {result['pairwise_SKL']:.6g} ({result['valid_pairs']}/10)", flush=True)
