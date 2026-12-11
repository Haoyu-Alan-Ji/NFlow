"""Score one formal fit on its matched data, held-out set, and fresh R ESS draw table."""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, gammaln, logsumexp
from threadpoolctl import threadpool_limits

from Python.metric import _active_pairs, kde_skl_1d, kde_skl_2d, selection_auc
from Python.ratflow.runner import active_joint_sw2
from .data import file_digest, read_json, write_json


def fdp_cutoff(pip):
    # Keep entire PIP tie groups, exactly as in the accepted binary analysis.
    values, counts = np.unique(pip[pip > 0], return_counts=True)
    values, counts = values[::-1], counts[::-1]
    accepted = np.cumsum((1 - values) * counts) / np.cumsum(counts) <= .20 + 1e-12
    if not accepted.any():
        return 1.
    last = np.flatnonzero(accepted)[-1]
    lower = values[last + 1] if last + 1 < len(values) else 0.
    return float((values[last] + lower) / 2)


def pair_indices(beta_true, originals, seed):
    if beta_true.size:
        return _active_pairs(beta_true, 10)
    pairs = list(itertools.combinations(originals.tolist(), 2))
    chosen = np.random.default_rng(seed + 7482).choice(len(pairs), size=10, replace=False)
    return [pairs[i] for i in sorted(chosen)]


def heldout(data, beta):
    idx = data["test"]
    eta = data["X"][idx].astype(float) @ beta.T
    y = data["y"][idx]
    family = str(data["family"])
    if family == "gaussian":
        pred = eta.mean(axis=1)
        loss = (y - pred) ** 2
        metric = "test_MSE"
    elif family == "logistic":
        pred = np.clip(expit(eta).mean(axis=1), 1e-15, 1 - 1e-15)
        loss = -(y * np.log(pred) + (1 - y) * np.log1p(-pred))
        metric = "test_NLL"
    elif family == "poisson":
        rates = np.exp(eta)
        pred = rates.mean(axis=1)
        log_prob = y[:, None] * eta - rates - gammaln(y[:, None] + 1)
        loss = np.log(len(beta)) - logsumexp(log_prob, axis=1)
        metric = "test_NLL"
    else:
        raise ValueError(family)
    if not np.isfinite(loss).all() or not np.isfinite(pred).all():
        raise ValueError("Nonfinite held-out prediction")
    return metric, float(loss.mean()), pd.DataFrame(dict(index_zero_based=idx, y=y, posterior_mean=pred, loss=loss))


def evaluate(task, data, beta, active, fitted_pip, reference):
    setting, seed, method = task["setting"], int(task["seed"]), task["method"]
    p = data["X"].shape[1]
    if beta.shape != active.shape or beta.shape != reference.shape or beta.shape != (5000, p):
        raise ValueError("Reference, fit and data dimensions differ")
    if not np.isfinite(beta).all() or not np.isfinite(reference).all() or np.any(beta[~active] != 0):
        raise ValueError("Coefficient draws must be finite, with zero decoded inactive coefficients")
    empirical = active.mean(axis=0)
    if method != "mfvb":
        np.testing.assert_allclose(fitted_pip, empirical, rtol=0, atol=1e-7)
    empirical_readout = setting == "logistic_raw_scale" or method != "mfvb"
    pip = empirical if empirical_readout else fitted_pip
    if pip.shape != (p,) or not np.all((pip >= 0) & (pip <= 1)):
        raise ValueError("Expected a finite inclusion probability for every coordinate")
    truth = data["beta_true"]
    if truth.size:
        support = truth != 0
        original = np.flatnonzero(support)
    else:
        original = np.arange(int(data["noise_start"]))
    cutoff = fdp_cutoff(pip) if setting == "logistic_raw_scale" else .5
    selected = pip > cutoff
    marginal = np.full(p, np.nan)
    for j in original:
        try:
            marginal[j] = kde_skl_1d(beta[:, j], reference[:, j])
        except (ValueError, np.linalg.LinAlgError):
            pass  # The frozen scorer excludes singular KDEs from the median.
    pair_rows = []
    for j, k in pair_indices(truth, original, seed):
        try:
            skl = kde_skl_2d(beta[:, [j, k]], reference[:, [j, k]])
        except (ValueError, np.linalg.LinAlgError):
            skl = np.nan
        pair_rows.append(dict(j=int(j+1), k=int(k+1), pairwise_SKL=skl))
    pairs = pd.DataFrame(pair_rows)
    stats = dict(setting=setting, method=method, seed=seed, draws=len(beta),
                 pairwise_SKL=pairs["pairwise_SKL"].median(),
                 marginal_SKL=pd.Series(marginal[original]).median(),
                 Wasserstein_SW2=active_joint_sw2(beta, reference, original, seed))
    features = pd.DataFrame(dict(j=np.arange(1, p+1), feature=data["feature_names"], PIP=pip,
                                 empirical_PIP=empirical, selected=selected.astype(int), marginal_SKL=marginal))
    if truth.size:
        brier = np.mean((pip - support) ** 2)
        auroc, auprc = selection_auc(support, pip)
        stats.update(PIP_RMSE=np.sqrt(brier), Brier=brier, TPR=selected[support].mean(),
                     FPR=selected[~support].mean(), AUROC=auroc, AUPRC=auprc, support_size=int(selected.sum()))
        features["true_beta"] = truth
    else:
        controls = np.arange(int(data["noise_start"]), p)
        if len(controls) != {"boston": 12, "gse32448": 30}[setting]:
            raise ValueError("Unexpected number of injected controls")
        false_inclusions = int(selected[controls].sum())
        stats.update(negative_control_false_inclusions=false_inclusions, negative_controls=len(controls),
                     negative_control_false_inclusion_rate=false_inclusions / len(controls))
        features["injected_control"] = np.isin(np.arange(p), controls)
    name, loss, predictions = heldout(data, beta)
    stats[name] = loss
    definitions = dict(pip_source="empirical hard inclusion draws" if empirical_readout else "analytical Bernoulli PIP",
                       selection_cutoff=cutoff, selection_strict=">", target_expected_fdp=.20 if setting == "logistic_raw_scale" else None,
                       SW2_projections=256, SW2_direction_seed=seed+1927,
                       valid_marginals=int(np.isfinite(marginal).sum()), total_marginals=len(original),
                       valid_pairs=int(pairs["pairwise_SKL"].count()), total_pairs=len(pairs))
    return stats, features, pairs, predictions, definitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("task", "data", "reference", "fit", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    task = read_json(args.task)
    seed, setting, method = int(task["seed"]), task["setting"], task["method"]
    if (task["row"]["setting_id"], task["row"]["method_id"]) != (setting, method):
        raise ValueError("Matrix row differs from scoring task")
    reference_meta = read_json(args.reference / "reference.json")
    fit = read_json(args.fit / "fit.json")
    digest = file_digest(args.data)
    for record in (read_json(args.data.with_name("data.json")), reference_meta, fit):
        if (record["setting"], record["seed"], record["data_sha256"]) != (setting, seed, digest):
            raise ValueError("Dataset, posterior and reference must belong to the same formal run")
    if fit["method"] != method:
        raise ValueError("Fit method differs from frozen matrix")
    ref_dir = args.reference / reference_meta["reference_dir"]
    reference = pd.read_csv(ref_dir / "mcmc_beta_draws.csv.gz").drop(columns="draw_id").to_numpy(dtype=float)
    ref_pip = pd.read_csv(ref_dir / "mcmc_pip.csv").sort_values("j0")["pip"].to_numpy()
    np.testing.assert_allclose(ref_pip, (np.abs(reference) > .05).mean(axis=0))
    with np.load(args.fit / "posterior.npz", allow_pickle=False) as post, np.load(args.data, allow_pickle=False) as z:
        beta, active, pip, data = post["B"], post["A"], post["pip"], dict(z)
    if not np.isin(active, [0, 1]).all():
        raise ValueError("Invalid hard inclusion draws")
    args.out.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    with threadpool_limits(1):
        stats, features, pairs, predictions, definitions = evaluate(task, data, beta, active.astype(bool), pip, reference)
    calculation_s = time.perf_counter() - start
    start_write = time.perf_counter()
    for name, table in (("scores", pd.DataFrame([stats])), ("features", features), ("pairs", pairs),
                        ("predictions", predictions)):
        table.to_csv(args.out / (name + ".csv"), mode="x", index=False)
    if not len(data["beta_true"]):
        features.loc[features.injected_control, ["j", "feature", "PIP", "selected"]].to_csv(
            args.out / "negative_control_pips.csv", mode="x", index=False)
    write_s = time.perf_counter() - start_write
    write_json(args.out / "score.json", dict(setting=setting, method=method, seed=seed, data_sha256=digest,
               posterior_sha256=file_digest(args.fit / "posterior.npz"), reference_sha256=reference_meta["draw_sha256"],
               reference_directory=str(args.reference.resolve()), fit_directory=str(args.fit.resolve()),
               matrix_sha256=reference_meta["matrix_sha256"], metric_s=calculation_s, serialization_s=write_s,
               **definitions))


if __name__ == "__main__":
    main()
