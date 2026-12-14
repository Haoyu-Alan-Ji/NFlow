"""Score a fitted posterior against the matched R ESS draws for the supplied case."""
import argparse
from functools import lru_cache
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from threadpoolctl import threadpool_limits

from Python.ratflow.r_bridge import r_executable, r_permutation
from test.AAAI.camera_ready_hpc.data import file_digest, read_json
from test.AAAI.camera_ready_hpc.score import evaluate

ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=None)
def split_permutation(n):
    r = os.environ.get("RSCRIPT") or shutil.which("Rscript") or "C:/Program Files/R/R-4.5.1/bin/Rscript.exe"
    return r_permutation(n, 12345, r_executable(r))


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def read_reference(path, p):
    table = pd.read_csv(path)
    np.testing.assert_array_equal(table.draw_id, np.arange(5000))
    beta = table[[f"b{j}" for j in range(p)]].to_numpy(dtype=float)
    if not np.isfinite(beta).all():
        raise ValueError(f"Invalid R ESS draws: {path}")
    return beta


def save_table(frame, path):
    tmp = path.with_suffix(".csv.partial")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def score_run(setting, method, run, case_path):
    case = read_json(case_path)
    fitfile = run / "fit.json"
    fit = read_json(fitfile)
    task = dict(setting=setting, seed=case["seed"], method=method)
    if case["setting"] != setting or any(fit[k] != v for k, v in task.items()):
        raise ValueError(f"Fit does not match requested design: {fitfile}")
    if fit["draws"] != 5000 or fit["decoder"] != "hard s*I(u>t)":
        raise ValueError(f"Expected 5,000 hard-decoded draws: {fitfile}")
    for k in ("data", "reference", "donor_parameters"):
        if file_digest(ROOT / case[k]) != case[k + "_sha256"] or fit[k + "_sha256"] != case[k + "_sha256"]:
            raise ValueError(f"Wrong {k} in {fitfile}")
    posterior = run / "posterior.npz"
    if file_digest(posterior) != fit["posterior_sha256"]:
        raise ValueError(f"Posterior archive changed: {posterior}")
    with np.load(ROOT / case["data"], allow_pickle=False) as z, np.load(posterior, allow_pickle=False) as post:
        data = dict(z)
        b, a, pip = post["B"], post["A"], post["pip"]
    if not np.isin(a, [0, 1]).all():
        raise ValueError(f"Invalid inclusion draws: {posterior}")
    np.testing.assert_allclose(pip, a.mean(0), rtol=0, atol=1e-7)
    reference = read_reference(ROOT / case["reference"], case["p"])
    with threadpool_limits(limits=1):
        stats, features, pairs, predictions, definitions = evaluate(task, data, b, a.astype(bool), pip, reference)
    truth = data["beta_true"]
    active = np.flatnonzero(truth)
    if len(active) != 10:
        raise ValueError(f"Expected ten active coefficients: {setting}")
    order = sorted(active, key=lambda j: -abs(truth[j]))
    prescribed = [(j+1,k+1) for i,j in enumerate(order) for k in order[i+1:]][:10]
    if list(pairs[["j","k"]].itertuples(index=False, name=None)) != prescribed:
        raise ValueError("Prespecified active pairs differ")
    w1 = [wasserstein_distance(b[:,j],reference[:,j]) for j in active]
    features["marginal_W1"] = np.nan
    features.loc[active, "marginal_W1"] = w1
    stats["marginal_W1"] = float(np.median(w1))
    stats.update({k:definitions[k] for k in ("selection_cutoff","valid_pairs","total_pairs","valid_marginals","total_marginals")})
    np.testing.assert_allclose(fit["selection_cutoff"], stats["selection_cutoff"])
    np.testing.assert_allclose(stats["Brier"], stats["PIP_RMSE"]**2)
    np.testing.assert_allclose(predictions.loss.mean(), stats["test_MSE"] if "test_MSE" in stats else stats["test_NLL"])
    np.testing.assert_allclose(fit["total_seconds"], fit["fit_seconds"]+fit["generation_seconds"])
    for k in ("training_epochs","selected_epoch","selected_checkpoint","fit_seconds","generation_seconds",
              "total_seconds","peak_RSS_MiB","data_sha256","reference_sha256","donor_parameters_sha256",
              "config_sha256","posterior_sha256","decoder"):
        stats[k] = fit[k]
    cfg = fit["config"]
    stats.update(architecture=cfg["architecture"], K=cfg["K"], temperature=cfg["temperature"],
                 learning_rate=cfg["learning_rate"], case_path=rel(case_path), run_path=rel(run),
                 fit_sha256=file_digest(fitfile))
    for name, frame in [("pairs",pairs),("features",features),("predictions",predictions),("score",pd.DataFrame([stats]))]:
        save_table(frame, run / (name + ".csv"))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", required=True)
    parser.add_argument("--method", required=True, choices=("rat", "affine", "semantic_affine_control"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    args = parser.parse_args()
    rec = score_run(args.setting, args.method, args.run, args.case)
    print(f"{args.setting}/{args.method}: pairwise SKL {rec['pairwise_SKL']:.6g} ({rec['valid_pairs']}/10)")
