"""Compare the two baseline controls with their 400–409 paper runs.

The archived statistic is the median over true active coefficients, using soft
draws and the archived ReLU ESS. Camera-ready scores come from the primary CSV.
Run after scoring; --check-inputs reads only the design and reference metadata.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from Python.ratflow.r_bridge import r_permutation
from source_157c693 import metric as historical

HISTORY = ROOT / "data/n160p100"
RESULTS = ROOT / "results/ratflow/baseline_architecture_controls_10seed"
METHODS = ("affine", "semantic_affine_control")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def historical_inputs(seed, r_order):
    old = HISTORY / "n160p100_input/simple"
    xy = pd.read_csv(old / f"dataframe/seed_{seed}.csv")
    truth = pd.read_csv(old / f"beta_true/seed_{seed}_beta_true.csv")["beta_true"].to_numpy(np.float32)
    case = read_json(ROOT / f"data/ratflow/local_tuning_10seed/fixed/baseline/seed_{seed}/case.json")
    current_ref = Path(case["reference"])
    old_ref = HISTORY / f"n160p100_mcmc_output/simple/seed_{seed}"
    old_ref_info = pd.read_csv(old_ref / "mcmc_summary.csv").iloc[0]
    new_ref_info = read_json(current_ref.parent / "reference_protocol.json")
    old_split = read_json(HISTORY / f"n160p100_last_output/affine/simple/seed_{seed}/split_config.json")
    old_vi = np.random.default_rng(old_split["seed"]).permutation(len(xy))
    with np.load(case["data"], allow_pickle=False) as current:
        current_vi = np.concatenate([current[k] for k in ("train", "val", "test")])
        np.testing.assert_array_equal(old_vi, current_vi)
        np.testing.assert_array_equal(xy.drop(columns="y").to_numpy(np.float32), current["X"])
        np.testing.assert_array_equal(truth, current["beta_true"])
        max_y_diff = float(np.max(np.abs(xy["y"].to_numpy(np.float32) - current["y"])))
        r_input = pd.read_csv(current_ref.parent / "r_input.csv")
        r_xy = r_input.drop(columns="y").to_numpy(np.float32)
        np.testing.assert_array_equal(r_xy[r_order], current["X"][current_vi])
        np.testing.assert_allclose(r_input["y"].to_numpy(np.float32)[r_order], current["y"][current_vi], atol=2e-6, rtol=0)
    if (old_split["seed"], old_ref_info.split_seed, new_ref_info["split_seed"]) != (12345, 12345, 12345):
        raise ValueError(f"Unexpected split seed for {seed}")
    n_train = int(old_ref_info.n_train)
    row = dict(seed=seed, historical_and_current_X_beta_VI_split_identical=True,
               historical_vs_current_max_abs_y_difference=max_y_diff, n_train=n_train,
               historical_ESS_train_rows_shared_with_VI=len(set(old_vi[:n_train]) & set(r_order[:n_train])),
               camera_ESS_train_rows_shared_with_VI=n_train, historical_ESS_draws=int(old_ref_info.n_kept),
               historical_ESS_burn=int(old_ref_info.burnin), historical_ESS_beta_eps=float(old_ref_info.beta_eps),
               camera_ESS_draws=new_ref_info["n_iter"] - new_ref_info["burn"],
               camera_ESS_burn=new_ref_info["burn"], camera_ESS_beta_eps=new_ref_info["beta_eps"])
    return row, truth, old_ref, current_ref


def read_beta(path, variables, draws):
    names = [f"b{j}" for j in variables]
    beta = pd.read_csv(path, usecols=names)[names].to_numpy(dtype=float)
    if beta.shape != (draws, len(variables)) or not np.isfinite(beta).all():
        raise ValueError(f"Invalid ESS samples at {path}")
    return beta


def archive_scores(seed, method):
    folder = HISTORY / f"n160p100_last_output/{method}/simple/seed_{seed}"
    row = pd.read_csv(folder / "summary_row.csv").iloc[0]
    checkpoint = int(row.selected_ckpt_id)
    history = pd.read_csv(folder / "history.csv", usecols=["ckpt_id", "epoch"]).set_index("ckpt_id", verify_integrity=True)
    return dict(method=method, archive_soft_active_marginal_SKL=row.active_marg_skl_median,
                archive_soft_pairwise_SKL=row.joint_skl_median, archive_TPR=row.recall,
                archive_support_size=int(row.support_size), archived_selected_checkpoint=checkpoint,
                archived_selected_epoch=int(history.at[checkpoint, "epoch"]))


def calculate(seed, method, truth, old_ref, current_ref, primary):
    fit_dir = HERE / method / f"seed_{seed}"
    metadata = read_json(fit_dir / "fit.json")
    if metadata["posterior_schema"] != "continuous_gate_v1" or metadata["posterior_sha256"] != primary.posterior_sha256:
        raise ValueError(f"Primary scores and continuous posterior differ at {fit_dir}")
    with np.load(fit_dir / "posterior.npz", allow_pickle=False) as fit:
        soft, active = fit["B"], fit["A"]
    if soft.shape != (5000, 100) or active.shape != soft.shape or not np.isfinite(soft).all():
        raise ValueError(f"Invalid posterior at {fit_dir}")
    # Reproduce the paper's draw count, then use all 5000 continuous
    # coefficient draws for the matched camera-ready reference.
    archived = historical.recovery_metrics(
        soft[:4000], active[:4000], truth,
        dict(beta=read_beta(old_ref / "mcmc_beta_draws.csv.gz", range(100), 8000),
             pip=pd.read_csv(old_ref / "mcmc_pip.csv").sort_values("j0")["pip"]))
    idx = np.flatnonzero(truth)
    current_beta = read_beta(current_ref, idx, 5000)
    soft_current = [historical.kde_skl_1d(soft[:, j], current_beta[:, col]) for col, j in enumerate(idx)]
    current_median = float(np.median(soft_current))
    np.testing.assert_allclose(current_median, primary.marginal_SKL, atol=1e-9, rtol=1e-9)
    return dict(refit_soft_old_ESS_active_marginal_SKL=archived["active_marg_skl_median"],
                refit_soft_old_ESS_pairwise_SKL=archived["joint_skl_median"],
                refit_soft_current_ESS_active_marginal_SKL=current_median,
                refit_soft_current_ESS_pairwise_SKL=primary.pairwise_SKL,
                refit_selected_checkpoint=int(primary.selected_checkpoint),
                refit_selected_epoch=int(primary.selected_epoch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    rscript = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    if not rscript:
        rscript = next(iter(sorted(Path("C:/Program Files/R").glob("R-*/bin/Rscript.exe"), reverse=True)), None)
    if not rscript:
        raise FileNotFoundError("Set RSCRIPT to an Rscript executable to verify the original R split")
    r_order = r_permutation(160, 12345, rscript)
    if not args.check_inputs:
        primary = pd.read_csv(RESULTS / "per_seed_scores.csv").set_index(["seed", "method"], verify_integrity=True)
        expected = pd.MultiIndex.from_product([range(400, 410), METHODS], names=["seed", "method"])
        if not primary.sort_index().index.equals(expected) or not primary["coefficient_decoder"].eq("continuous_sigmoid").all():
            raise ValueError("Expected 20 continuous sigmoid scores for the two baseline controls")
    rows = []
    with threadpool_limits(limits=1):
        for seed in range(400, 410):
            info, truth, old_ref, current_ref = historical_inputs(seed, r_order)
            for method in METHODS:
                row = {**info, **archive_scores(seed, method)}
                if not args.check_inputs:
                    row.update(calculate(seed, method, truth, old_ref, current_ref, primary.loc[(seed, method)]))
                rows.append(row)
    df = pd.DataFrame(rows)
    if not args.check_inputs:
        out = HERE / "historical_sanity.csv"
        df.to_csv(out.with_suffix(".tmp"), index=False)
        out.with_suffix(".tmp").replace(out)
    print(df.groupby("method").mean(numeric_only=True).T.to_string())


if __name__ == "__main__":
    main()
