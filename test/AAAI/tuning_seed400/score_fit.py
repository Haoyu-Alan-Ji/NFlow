"""Evaluate one saved 5,000-draw fit using the original seed-400 data and reference."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, gammaln, logsumexp
from threadpoolctl import threadpool_limits


from seed400_paths import PREFLIGHT, ROOT, WITHDRAWN_PREFLIGHT

TUNING = ROOT / "data/ratflow/tuning_seed400"
BINARY_SOURCE = WITHDRAWN_PREFLIGHT
sys.path[:0] = [str(ROOT), str(PREFLIGHT / "config")]
from score import score


def evaluate(setting, method, posterior_file, *, return_items=False, selection_cutoff=.5):
    source = BINARY_SOURCE if setting == "logistic" else PREFLIGHT
    data_path = source / "config/data" / f"{setting}.npz"
    if setting == "logistic_raw_scale":
        source = ROOT / "data/ratflow/logistic_signal_scale_seed400"
        data_path = source / "raw_scale.npz"
    if setting in ("logistic", "logistic_raw_scale"):
        ref_dir = source / "ess/_mcmc_original_R/logistic_baseline/seed_400"
    else:
        references = pd.read_csv(source / "ess/references.csv").set_index("setting")
        ref_dir = source / references.at[setting, "path"]
    with np.load(data_path, allow_pickle=False) as pack:
        data = dict(pack)
    reference = pd.read_csv(ref_dir / "mcmc_beta_draws.csv.gz").drop(columns="draw_id").to_numpy()
    ref_pip = pd.read_csv(ref_dir / "mcmc_pip.csv").sort_values("j0").pip.to_numpy()
    with np.load(posterior_file, allow_pickle=False) as posterior:
        beta, active, pip = posterior["B"], posterior["A"].astype(bool), posterior["pip"]
    if beta.shape != reference.shape or beta.shape[0] != 5000:
        raise ValueError(f"Draw count or coefficient dimensions differ: {beta.shape}, {reference.shape}")
    ref_active = np.abs(reference) > .05
    np.testing.assert_allclose(ref_pip, ref_active.mean(axis=0))
    stats, coords, pairs = score(setting, method, data, beta, active, pip, reference, ref_active, ref_pip)
    stats.pop("protocol")
    known = coords.target.isin(["active", "original"])
    stats["estimable_coordinates"] = int(coords.loc[known, "marginal_SKL"].notna().sum())
    stats["coordinates_total"] = int(known.sum())
    stats["estimable_pairs"] = int(pairs.pair_SKL.notna().sum())
    stats["pairs_total"] = len(pairs)
    selected = pip > selection_cutoff
    stats["selected_original_or_active"] = int(selected[known].sum())
    stats["selected_control_or_null"] = int(selected[~known].sum())
    if selection_cutoff != .5:
        stats["selected_size"] = int(selected.sum())
        stats["TPR"] = float(selected[known].mean()) if data["beta_true"].size else np.nan
        stats["FPR"] = float(selected[~known].mean())
    for name in ("val","test"):
        idx = data[name]
        y = data["y"][idx]
        eta = data["X"][idx].astype(float) @ beta.T
        if str(data["family"]) == "logistic":
            prob = expit(eta).mean(axis=1)
            prob = np.clip(prob, 1e-15, 1 - 1e-15)
            stats[name+"_nll"] = float(-np.mean(y*np.log(prob)+(1-y)*np.log1p(-prob)))
        elif str(data["family"]) == "gaussian":
            stats[name+"_mse"] = float(np.mean((y-eta.mean(axis=1))**2))
        elif str(data["family"]) == "poisson":
            log_prob = y[:, None]*eta - np.exp(eta) - gammaln(y[:, None]+1)
            stats[name+"_nll"] = float(np.mean(np.log(len(beta))-logsumexp(log_prob, axis=1)))
    if return_items:
        return stats, coords.loc[known, ["j", "marginal_SKL"]], pairs[["j", "k", "pair_SKL"]]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting")
    parser.add_argument("variant")
    parser.add_argument("--fit-root", type=Path, default=TUNING)
    args = parser.parse_args()
    folder = args.fit_root / args.setting / args.variant
    meta = json.loads((folder / "fit.json").read_text(encoding="utf-8-sig"))
    with threadpool_limits(1):
        stats = evaluate(args.setting, meta["method"], folder / "posterior.npz")
    table = pd.DataFrame([dict(variant=args.variant, **stats)])
    temp = folder / "score.partial.csv"
    table.to_csv(temp, index=False, float_format="%.10g")
    temp.replace(folder / "score.csv")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
