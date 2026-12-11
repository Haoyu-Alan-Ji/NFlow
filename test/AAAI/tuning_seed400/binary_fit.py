"""Seed-400 binary sensitivity fits. Training and validation are independent of support labels."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
from scipy.special import expit, ndtri
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold, StratifiedKFold

from seed400_paths import PREFLIGHT, ROOT, WITHDRAWN_PREFLIGHT

WITHDRAWN = WITHDRAWN_PREFLIGHT
OUT = ROOT / "data/ratflow/tuning_seed400"
sys.path.insert(0, str(PREFLIGHT / "config"))
from vi_fit import archive_source, REV

VARIANTS = ("narrow_replay", "unit_start", "sparse_start", "sparse_score_start", "mid_start", "anneal_start",
            "lasso_start", "laplace_start", "laplace_slow", "mfvb_long", "mfvb_half", "mfvb_lasso")


def binary_nll(x, y, b):
    probs = expit(x.astype(float) @ b.astype(float).T).mean(axis=1)
    return float(-np.log(np.where(y == 1, probs, 1 - probs)).mean())


def lasso_initialization(data):
    idx = data["train"]
    x, y = data["X"][idx], data["y"][idx]
    if len(data["groups"]):
        folds = list(GroupKFold(4).split(x, y, data["groups"][idx]))
    else:
        folds = list(StratifiedKFold(4, shuffle=True, random_state=400).split(x, y))
    grid = [.03, .06, .125, .25, .5, 1., 2.]
    fit = LogisticRegressionCV(Cs=grid, penalty="l1", solver="liblinear", fit_intercept=False,
                               scoring="neg_log_loss", cv=folds, random_state=400,
                               tol=1e-6, max_iter=2000).fit(x, y)
    coeff = fit.coef_.reshape(-1)
    return coeff, dict(lasso_C=float(fit.C_[0]), lasso_C_grid=grid, lasso_folds=4,
                       lasso_n_nonzero=int((np.abs(coeff)>1e-6).sum()),
                       lasso_grouped=bool(len(data["groups"])), lasso_scoring="training-fold log loss")


def fit_rat(data, setting, variant, output, old):
    from Python import framework as fw
    from Python.config import StagewiseAnnealConfig

    fw.set_all_seeds(400)
    i, j = data["train"], data["val"]
    x = torch.as_tensor(data["X"][i], dtype=torch.float32)
    y = torch.as_tensor(data["y"][i], dtype=torch.float32)
    p = x.shape[1]
    options = dict(old["config"]["schedule_config"], diag_R_final=5000)
    if variant == "anneal_start":
        options["tau_start"] = .8
    if variant == "laplace_slow":
        options["base_lr"] = 5e-5
    schedule = StagewiseAnnealConfig(**options)
    model = fw.build_flow_vi(X=x, y=y, sigma2=1., tau=schedule.tau_start,
                             family="logistic", beta_mode="sigmoid", K_q=4, K_g=4,
                             coupling_type="semantic", conditioner_type="mlp",
                             hidden_units=64, num_hidden_layers=2)
    lasso = {}
    sd = .5 if variant in {"mid_start", "anneal_start", "lasso_start"} else 1.
    if variant == "narrow_replay":
        sd = np.exp(-2.5)
    sparse_initialization = variant in {"sparse_start", "sparse_score_start", "laplace_start", "laplace_slow"}
    threshold_sd = .5 if sparse_initialization else sd
    tloc = np.sqrt(1.25) * ndtri(.9) if sparse_initialization else 0.
    with torch.no_grad():
        model.q0.raw_log_scale.fill_(np.log(sd))
        model.q0.raw_log_scale[-1] = np.log(threshold_sd)
        model.q0.loc[-1] = tloc
        if variant == "lasso_start":
            coeff, lasso = lasso_initialization(data)
            prob = np.where(np.abs(coeff)>1e-6, .9, .1)
            model.q0.loc[:p] = torch.as_tensor(coeff)
            model.q0.loc[p:2*p] = torch.as_tensor(np.hypot(sd,threshold_sd)*ndtri(prob))
        if variant == "sparse_score_start":
            # One training-only univariate Newton step from the intercept. A
            # unit ridge penalty stabilizes coordinates with low information.
            xc = x - x.mean(0)
            rate = y.mean()
            info = (rate * (1 - rate) * xc.square().sum(0)).clamp_min(1e-12)
            grad = xc.T @ (y - rate)
            model.q0.loc[:p] = (grad / (info + 1.)).clamp(-2., 2.)
            z = (grad / info.sqrt()).abs()
            model.q0.loc[p:2*p] = (0.5 * (z - z.median())).clamp(-2., 2.)
        if variant in {"laplace_start", "laplace_slow"}:
            # Gaussian expansion of each univariate logistic log likelihood at
            # its null intercept, integrated against a unit Gaussian slab.
            xc = x - x.mean(0)
            rate = y.mean()
            info = rate * (1-rate) * xc.square().sum(0)
            grad = xc.T @ (y - rate)
            log_bf = .5 * (grad.square() / (1 + info) - torch.log1p(info))
            init_rate = 1 / np.sqrt(p)
            prob = torch.sigmoid(log_bf + np.log(init_rate/(1-init_rate))).clamp(.01,.99)
            model.q0.loc[:p] = grad / (1 + info)
            model.q0.raw_log_scale[:p] = .5 * torch.log(1 - prob + prob/(1 + info))
            model.q0.loc[p:2*p] = tloc + np.hypot(sd,threshold_sd) * torch.special.ndtri(prob)
            lasso = dict(initial_score="univariate null logistic Laplace Bayes factor",
                         initial_inclusion_rate=float(init_rate), initial_expected_support=prob.sum().item(),
                         initial_selected=int((prob>.5).sum()))
    trained = fw.train_flow_stagewise(model, torch.as_tensor(data["X"][j], dtype=torch.float32),
                                       torch.as_tensor(data["y"][j], dtype=torch.float32),
                                       1., "logistic", schedule, torch.device("cpu"))
    best = trained["checkpoints"][trained["selected_ckpt_id"]]
    fw.load_model_state(model, best["state"], device=torch.device("cpu"))
    model.generative_model.set_tau(best["meta"]["tau"])
    torch.manual_seed(130400)
    samples = fw.sample_posterior_latents(model, 5000)
    b = samples["beta_hard"].numpy()
    a = samples["active"].numpy().astype(bool)
    trained["history_df"].to_csv(output / "trajectory.csv", index=False)
    torch.save(best["state"], output / "checkpoint.pt")
    meta = dict(method="rat", K=8, model_config=old["config"]["model_config"],
                schedule_config=vars(schedule), tau_start=schedule.tau_start, tau_end=schedule.tau_end,
                temperature=float(best["meta"]["tau"]), selected_temperature=float(best["meta"]["tau"]),
                checkpoint_rule=old["checkpoint_rule"], selected_epoch=int(best["meta"]["epoch"]),
                epochs=int(trained["history_df"].epoch.max()), optimizer="Adam",
                init_log_sd=float(np.log(sd)), init_shared_threshold_sd=threshold_sd,
                init_shared_threshold_mean=float(tloc),
                training_score_initialization=variant=="sparse_score_start", **lasso)
    return b, a, a.mean(axis=0), meta


def fit_mfvb(data, variant, output):
    from rebuttal27 import mfvb
    fit = mfvb._fit_mfvb_adam
    lasso = {}
    if variant in {"mfvb_half", "mfvb_lasso"}:
        source = inspect.getsource(fit)
        target = "torch.full((p,), -2.4, dtype=torch.float64)"
        if source.count(target) != 1:
            raise ValueError("Unexpected archived MFVB initialization")
        namespace = vars(mfvb).copy()
        if variant == "mfvb_half":
            source = source.replace(target, "torch.full((p,), 0.0, dtype=torch.float64)")
        else:
            coeff, lasso = lasso_initialization(data)
            namespace.update(initial_slab=coeff, initial_logits=np.where(np.abs(coeff)>1e-6, np.log(9.), -np.log(9.)))
            source=source.replace(target,"torch.tensor(initial_logits, dtype=torch.float64)")
            mean="torch.zeros(p, dtype=torch.float64)"
            if source.count(mean)!=1:
                raise ValueError("Unexpected archived MFVB slab initialization")
            source=source.replace(mean,"torch.tensor(initial_slab, dtype=torch.float64)")
        exec(source, namespace)
        fit = namespace[fit.__name__]
    idx = data["train"]
    result = fit(data["X"][idx], data["y"][idx], family="logistic", epochs=2000,
                 lr=.035, seed=400, draws=0, slab_var=1.)
    rng = np.random.default_rng(130400)
    pip = result["pip"]
    a = rng.random((5000, len(pip))) < pip
    b = (a * rng.normal(result["mean_active"], result["sd_active"], size=a.shape)).astype(np.float32)
    np.savez_compressed(output / "parameters.npz", pip=pip, mean_active=result["mean_active"],
                        sd_active=result["sd_active"])
    meta = dict(method="mfvb", epochs=2000, lr=.035, optimizer="Adam", slab_var=1.,
                logistic_bound="Jaakkola-Jordan", prior_inclusion_rate="Beta(1,1)",
                init_logit={"mfvb_half":0., "mfvb_long":-2.4, "mfvb_lasso":"logit(.9) for L1 nonzero; logit(.1) otherwise"}[variant],
                **lasso,
                neg_elbo_bound=result["neg_elbo_bound"], checkpoint_rule="minimum training negative bound")
    return b, a, pip, meta


def run(setting, variant, threads):
    base = WITHDRAWN if setting=="logistic" else PREFLIGHT
    data_path = base / "config/data" / f"{setting}.npz"
    old = json.loads((base/"vi"/setting/"rat.json").read_text())
    with np.load(data_path, allow_pickle=False) as pack:
        data = {k: pack[k] for k in ("X", "y", "train", "val", "groups")}
    parent = OUT/setting
    parent.mkdir(parents=True, exist_ok=True)
    label = variant if threads == 2 else f"{variant}_t{threads}"
    dest = parent/label
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=parent) as staging:
        out = Path(staging)
        before = time.monotonic()
        b, a, pip, meta = (fit_mfvb(data, variant, out) if variant.startswith("mfvb")
                           else fit_rat(data, setting, variant, out, old))
        meta.update(setting=setting, variant=label, fit_seconds=time.monotonic()-before,
                    data_file=data_path.relative_to(ROOT).as_posix(),
                    input_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
                    likelihood="Binomial(1, expit(X beta))", seed=400, split_seed=12345,
                    draw_seed=130400, draws=len(b), source_revision=REV,
                    device="cpu", threads=torch.get_num_threads(), torch_version=str(torch.__version__),
                    prior="Beta(1,1) shared inclusion rate and standard-normal slab",
                    validation_NLL=binary_nll(data["X"][data["val"]], data["y"][data["val"]], b))
        assert b.shape == a.shape == (5000, data["X"].shape[1]) and np.isfinite(b).all()
        assert (b[~a] == 0).all() and ((pip >= 0) & (pip <= 1)).all()
        np.savez_compressed(out/"posterior.npz", B=b, A=a, pip=pip)
        (out/"fit.json").write_text(json.dumps(meta, indent=2, allow_nan=False, default=str))
        os.rename(staging, dest)
    print(setting, variant, "fitted", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=("gse32448", "logistic"))
    parser.add_argument("variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--threads", type=int, choices=(2,8), default=2)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as archive:
        archive_source(archive)
        from rebuttal27.runner import set_threads
        set_threads(args.threads)
        for variant in args.variants:
            run(args.setting, variant, args.threads)
