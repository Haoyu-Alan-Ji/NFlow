"""Prepare or score the single uncapped-signal logistic contrast at seed 400."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from score_fit import BINARY_SOURCE, PREFLIGHT, ROOT, score
from seed400_paths import TUNING_RESULTS
from Python.metric import selection_auc


DATA = ROOT / "data/ratflow/logistic_signal_scale_seed400"
RESULTS = TUNING_RESULTS / "logistic_signal_scale"
OLD = BINARY_SOURCE / "config/data/logistic.npz"
NEW = DATA / "raw_scale.npz"
ORIGINAL = PREFLIGHT / "config/data/baseline.npz"


def prepare():
    with np.load(OLD, allow_pickle=False) as saved, np.load(ORIGINAL, allow_pickle=False) as gaussian:
        pack = dict(saved)
        for key in ("X", "train", "val", "test"):
            np.testing.assert_array_equal(saved[key], gaussian[key])
        raw = gaussian["beta_true"].copy()
    x = pack["X"].astype(float)
    eta = x @ raw.astype(float)
    old_factor = min(1., 1./(eta.std()+1.e-12))
    np.testing.assert_array_equal((raw.astype(float)*old_factor).astype(np.float32), pack["beta_true"])
    assert np.count_nonzero(raw) == 10 and x.shape == (160, 100)
    summaries = []
    for regime, factor in (("sd_cap_1", old_factor), ("raw_scale", 1.)):
        logits = x @ (raw.astype(float)*factor)
        probs = 1/(1+np.exp(-logits))
        labels = np.random.default_rng(1391).binomial(1, probs).astype(pack["y"].dtype)
        if regime == "sd_cap_1":
            np.testing.assert_array_equal(labels, pack["y"])
        beta = raw.astype(float)*factor
        nz = beta[beta != 0]
        summary = dict(regime=regime, scale=factor, signed_min=nz.min(), signed_max=nz.max(),
                       abs_min=np.abs(nz).min(), abs_max=np.abs(nz).max(), eta_sd=logits.std(),
                       eta_min=logits.min(), eta_max=logits.max(), prob_min=probs.min(),
                       prob_max=probs.max(), prob_mean=probs.mean(), events=int(labels.sum()))
        for key in ("train","val","test"):
            summary[key+"_events"] = int(labels[pack[key]].sum())
            summary[key+"_size"] = len(pack[key])
        summaries.append(summary)
    pack.update(y=labels, beta_true=raw)
    DATA.mkdir(parents=True, exist_ok=True)
    if NEW.exists():
        with np.load(NEW, allow_pickle=False) as saved:
            for key, value in pack.items():
                np.testing.assert_array_equal(value, saved[key])
    else:
        temporary = DATA/"raw_scale.partial.npz"
        np.savez_compressed(temporary, **pack)
        temporary.replace(NEW)
    def source(path):
        return dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest = dict(data_seed=400, label_seed=1391, split_seed=12345, intercept=0,
                    likelihood="Bernoulli(expit(X @ beta))", original_data=source(OLD),
                    unscaled_coefficients_from=source(ORIGINAL), new_data=source(NEW),
                    active_one_based=(np.flatnonzero(raw)+1).tolist(), dgp=summaries)
    (DATA/"dgp.json").write_text(json.dumps(manifest,indent=2,allow_nan=False), encoding="utf-8")


def assess(regime, data_path, posterior, reference, fit):
    with np.load(data_path, allow_pickle=False) as saved:
        z = dict(saved)
    with np.load(posterior, allow_pickle=False) as saved:
        b, a, pip = saved["B"], saved["A"].astype(bool), saved["pip"]
    r = pd.read_csv(reference/"mcmc_beta_draws.csv.gz").drop(columns="draw_id").to_numpy()
    rpip = pd.read_csv(reference/"mcmc_pip.csv").sort_values("j0").pip.to_numpy()
    assert b.shape == a.shape == r.shape == (5000, 100)
    np.testing.assert_allclose(pip, a.mean(axis=0), atol=1e-7)
    ref_on = np.abs(r) > .05
    np.testing.assert_allclose(rpip,ref_on.mean(axis=0))
    metrics, coords, pairs = score("logistic","rat",z,b,a,pip,r,ref_on,rpip)
    truth = z["beta_true"] != 0
    chosen = pip > .5
    test = z["test"]
    pred = expit(z["X"][test].astype(float) @ b.T).mean(axis=1)
    nll = -np.log(np.clip(np.where(z["y"][test] == 1, pred, 1-pred),1e-15,1.)).mean()
    test_auroc, test_auprc = selection_auc(z["y"][test], pred)
    m = json.loads(fit.read_text(encoding="utf-8-sig"))
    row = dict(regime=regime, draws=len(b), selected_epoch=m["selected_epoch"],
               pairwise_SKL=metrics["pairwise_SKL"], marginal_SKL=metrics["marginal_SKL"],
               estimable_pairs=pairs.pair_SKL.count(), total_pairs=len(pairs),
               estimable_active_marginals=coords.loc[truth,"marginal_SKL"].count(),
               selected=int(chosen.sum()), TP=int((chosen&truth).sum()), FP=int((chosen&~truth).sum()),
               FN=int((~chosen&truth).sum()), active_mean_PIP=pip[truth].mean(), null_mean_PIP=pip[~truth].mean(),
               Brier=metrics["Brier"], PIP_RMSE=metrics["PIP_RMSE"], AUROC=metrics["AUROC"],
               AUPRC=metrics["AUPRC"], test_NLL=nll, test_AUROC=test_auroc, test_AUPRC=test_auprc)
    return row, pd.DataFrame(dict(feature=z["feature_names"], is_active=truth,
                                  **{f"beta_{regime}":z["beta_true"], f"PIP_{regime}":pip,
                                     f"selected_{regime}":chosen}))


def compare():
    suffix = Path("_mcmc_original_R/logistic_baseline/seed_400")
    previous = BINARY_SOURCE/"vi/logistic"
    with threadpool_limits(1):
        old, old_pip = assess("sd_cap_1", OLD, previous/"rat_5000.npz", BINARY_SOURCE/"ess"/suffix, previous/"rat.json")
        new, new_pip = assess("raw_scale", NEW, DATA/"rat/posterior.npz", DATA/"ess"/suffix, DATA/"rat/fit.json")
    prior_table = ROOT/"data/ratflow/initialization_transfer_seed400/scoring/logistic/standard_rat/score.csv"
    previous_row = pd.read_csv(prior_table).iloc[0]
    for key in ("pairwise_SKL","marginal_SKL","Brier","AUROC","AUPRC","PIP_RMSE"):
        np.testing.assert_allclose(previous_row[key],old[key],rtol=1e-8)
    np.testing.assert_allclose(previous_row["test_nll"],old["test_NLL"],rtol=1e-8)
    RESULTS.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([old,new]).to_csv(RESULTS/"scores.csv",index=False,float_format="%.10g")
    old_pip.merge(new_pip,on=["feature","is_active"],validate="one_to_one").to_csv(
        RESULTS/"pip.csv",index=False,float_format="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","score"))
    if parser.parse_args().action == "prepare":
        prepare()
    else:
        compare()
