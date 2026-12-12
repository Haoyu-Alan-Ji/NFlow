"""Prepare matched R ESS inputs and score unified camera-ready hard posteriors."""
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
from test.AAAI.camera_ready_hpc.data import file_digest, read_json, write_json
from test.AAAI.camera_ready_hpc.score import evaluate

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/ratflow"
WORK = DATA / "unified_camera_ready"
OUT = ROOT / "results/ratflow/unified_camera_ready"
SEED = 400


@lru_cache(maxsize=None)
def split_permutation(n):
    r = os.environ.get("RSCRIPT") or shutil.which("Rscript") or "C:/Program Files/R/R-4.5.1/bin/Rscript.exe"
    return r_permutation(n, 12345, r_executable(r))


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def prepare():
    index = pd.read_csv(DATA / "final_10seed/local_artifact_index.csv")
    frozen = pd.read_csv(ROOT / "results/ratflow/final_10seed/local/per_seed_scores.csv")
    sources = index.loc[index.seed == SEED, ["setting", "data", "reference", "mfvb_fit"]].to_dict("records")
    official = set(read_json(ROOT / "test/AAAI/final_10seed/settings.json"))
    if {r["setting"] for r in sources} != official or len(sources) != 8:
        raise ValueError("Eight accepted seed-400 input records required")
    pre = DATA / "camera_ready_preflight_seed400"
    sources.insert(0, dict(setting="p_gt_n", data=rel(pre/"config/data/p_gt_n.npz"),
                   reference=rel(pre/"ess/_mcmc_original_R/p_gt_n/seed_400/mcmc_beta_draws.csv.gz"),
                   mfvb_fit=rel(pre/"vi/p_gt_n/mfvb.json")))
    cases = []
    for source in sources:
        setting = source["setting"]
        data, ref, mf = (ROOT / source[k] for k in ("data", "reference", "mfvb_fit"))
        donor = mf.with_name("mfvb.parameters.npz")
        case = dict(setting=setting, seed=SEED, data=rel(data), reference=rel(ref),
                    donor_parameters=rel(donor), donor_fit=rel(mf), data_sha256=file_digest(data),
                    reference_sha256=file_digest(ref), donor_parameters_sha256=file_digest(donor))
        if setting in official:
            old = frozen[(frozen.setting == setting) & (frozen.seed == SEED)]
            if len(old) != 2 or any(set(old[k]) != {case[k]} for k in ("data_sha256", "reference_sha256")):
                raise ValueError(f"Unmatched local final input: {setting}")
        fit = read_json(mf)
        if (fit["setting"], fit["seed"], fit["method"]) != (setting, SEED, "mfvb"):
            raise ValueError(f"Wrong same-seed Traditional MFVB-DSS donor: {mf}")
        protocol = read_json(ref.with_name("reference_protocol.json"))
        with np.load(data, allow_pickle=False) as z, np.load(donor, allow_pickle=False) as par:
            x, y, truth = z["X"], z["y"], z["beta_true"]
            n, p = x.shape
            if any(par[k].shape != (p,) or not np.isfinite(par[k]).all() for k in ("pip","mean_active","sd_active")):
                raise ValueError(f"Incomplete donor: {donor}")
            if np.any((par["pip"] < 0) | (par["pip"] > 1)) or np.any(par["sd_active"] <= 0):
                raise ValueError(f"Invalid donor parameters: {donor}")
            if fit.get("data_sha256"):
                if fit["data_sha256"] != case["data_sha256"]:
                    raise ValueError(f"Unmatched donor data: {mf}")
            else:
                with np.load(pre / fit["input"], allow_pickle=False) as original:
                    for k in ("X","y","beta_true","train","val","test"):
                        np.testing.assert_array_equal(z[k], original[k])
            keys = ("sampler", "family", "n_iter", "burn", "thin", "beta_eps", "split_seed")
            if [protocol[k] for k in keys] != ["original run(1).R ESS.Gibbs",str(z["family"]),6000,1000,1,.05,12345]:
                raise ValueError(f"Unexpected reference configuration: {ref}")
            order = np.concatenate([z[k] for k in ("train","val","test")])
            np.testing.assert_array_equal(np.sort(order), np.arange(n))
            original = pd.read_csv(ref.with_name("r_input.csv")).to_numpy(dtype=x.dtype)
            np.testing.assert_array_equal(original[split_permutation(n)], np.column_stack([y,x])[order])
            np.testing.assert_array_equal(pd.read_csv(ref.with_name("r_beta.csv")).beta_true.to_numpy(dtype=truth.dtype),truth)
            case.update(n=n,p=p,family=str(z["family"]),n_train=len(z["train"]),n_val=len(z["val"]),n_test=len(z["test"]))
        reference = read_reference(ref, p)
        ref_pip = pd.read_csv(ref.with_name("mcmc_pip.csv")).sort_values("j0").pip
        np.testing.assert_allclose(ref_pip, (np.abs(reference) > .05).mean(axis=0))
        folder = WORK / "inputs" / setting
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "case.json"
        if path.exists():
            if read_json(path) != case:
                raise ValueError(f"Input records differ: {path}")
        else:
            write_json(path, case)
        cases.append(case)
        print(f"Matched {setting}: {n} x {p}, {len(reference)} R ESS draws, seed {SEED} donor", flush=True)
    pd.DataFrame(cases).to_csv(WORK / "seed400_inputs.csv",index=False)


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


def score_run(setting, method, run, case_path=None):
    case_path = case_path or WORK / "inputs" / setting / "case.json"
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


def collect(hd_rat_run=None):
    protocol = read_json(Path(__file__).with_name("protocol.json"))
    if len(protocol["settings"]) != 9:
        raise ValueError("Complete the high-dimensional selection before collecting the pilot")
    rows = []
    for setting, methods in protocol["settings"].items():
        if set(methods) != {"rat","affine","semantic_affine_control"}:
            raise ValueError(f"Incomplete method list: {setting}")
        for method, config in methods.items():
            run = WORK / "runs" / setting / "seed_400" / method
            if setting == "p_gt_n" and method == "rat" and hd_rat_run:
                run = hd_rat_run
            fit = read_json(run / "fit.json")
            if any(fit["config"].get(k) != v for k, v in config.items()):
                raise ValueError(f"Fit differs from selected protocol: {run}")
            if fit["training_epochs"] != config["full_budget"] or fit["draws"] != protocol["evaluation"]["draws"]:
                raise ValueError(f"Unexpected fit or sampling budget: {run}")
            row = pd.read_csv(run / "score.csv").iloc[0]
            if (row.seed, row.setting, row.method) != (400, setting, method):
                raise ValueError(f"Invalid score identity: {run}")
            if file_digest(run / "fit.json") != row.fit_sha256 or file_digest(run / "posterior.npz") != row.posterior_sha256:
                raise ValueError(f"Scored files changed: {run}")
            rows.append(row)
    result = pd.DataFrame(rows)
    if len(result)!=27 or any(result.groupby("setting")[k].nunique().ne(1).any() for k in
                             ("data_sha256","reference_sha256","donor_parameters_sha256")):
        raise ValueError("Incomplete paired pilot")
    OUT.mkdir(parents=True, exist_ok=True)
    front = ["setting","method","seed","K","temperature","learning_rate","training_epochs",
             "pairwise_SKL","marginal_SKL","marginal_W1","valid_pairs","total_pairs","valid_marginals",
             "total_marginals","PIP_RMSE","Brier","TPR","FPR","AUROC","AUPRC","support_size","test_MSE","test_NLL",
             "fit_seconds","generation_seconds","total_seconds","peak_RSS_MiB","selected_checkpoint","selected_epoch"]
    save_table(result[front+[k for k in result if k not in front]], OUT / "per_seed_scores.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--hd-rat-run", type=Path, help="Selected high-dimensional pilot, when retained in its search directory")
    parser.add_argument("--setting")
    parser.add_argument("--method", choices=("rat","affine","semantic_affine_control"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--case", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.collect:
        collect(args.hd_rat_run)
    elif args.setting and args.method and args.run:
        rec = score_run(args.setting,args.method,args.run,args.case)
        print(f"{args.setting}/{args.method}: pairwise SKL {rec['pairwise_SKL']:.6g} ({rec['valid_pairs']}/10)",flush=True)
    else:
        parser.error("Use --prepare, --collect, or specify --setting, --method and --run")
