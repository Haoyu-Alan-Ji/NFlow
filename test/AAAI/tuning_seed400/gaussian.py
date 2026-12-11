"""Seed-400 Gaussian initialization and temperature comparisons using the archived RAT trainer."""

import argparse
import hashlib
import inspect
import json
import sys
import tempfile
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtri
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold
import torch
from threadpoolctl import threadpool_limits

from seed400_paths import PREFLIGHT, ROOT

sys.path.insert(0, str(PREFLIGHT / "config"))
import vi_fit as replay


def initialize_lasso(x, y, sigma2):
    """Estimate starting gate probabilities and slab moments using training data only."""
    cv = KFold(n_splits=5, shuffle=True, random_state=400)
    scale = np.max(np.abs(x.T @ y)) / len(y)
    pilot = LassoCV(
        alphas=np.geomspace(scale, scale * 0.01, 80), cv=cv, fit_intercept=False, max_iter=10000, n_jobs=1
    ).fit(x, y)
    # Refit the pilot support with a unit Gaussian slab to remove Lasso shrinkage.
    active = pilot.coef_ != 0
    center = np.zeros(x.shape[1])
    if active.any():
        xa = x[:, active]
        center[active] = np.linalg.solve(xa.T @ xa + sigma2 * np.eye(active.sum()), xa.T @ y)
    norm2 = (x * x).sum(axis=0)
    score = x.T @ (y - x @ center) + norm2 * center
    variance = sigma2 / (sigma2 + norm2)
    mean = score / (sigma2 + norm2)
    pi = np.clip(active.mean(), 0.02, 0.35)
    log_bf = 0.5 * (np.log(variance) + mean**2 / variance)
    probability = np.clip(expit(logit(pi) + log_bf), 0.02, 0.98)
    sd_s = np.sqrt(probability * variance + (1 - probability))
    params = dict(
        pilot="5-fold LassoCV; refit selected coefficients with unit Gaussian ridge",
        lasso_alpha=float(pilot.alpha_),
        lasso_selected=int(active.sum()),
        cv_seed=400,
        probability_clip=[0.02, 0.98],
    )
    return pi, probability, mean, sd_s, params


def initialize(model, x, y, sigma2, setting, variant):
    if variant == "mfvb_fixed":
        path = PREFLIGHT / "vi" / setting / "mfvb.parameters.npz"
        with np.load(path, allow_pickle=False) as fit:
            probability = np.clip(fit["pip"], 0.001, 0.999)
            mean, sd_s = fit["mean_active"], fit["sd_active"]
        pi = float(probability.mean())
        mfvb_meta = json.loads((path.parent / "mfvb.json").read_text())
        params = dict(
            pilot="archived MFVB fit on the identical training split",
            pilot_source=path.relative_to(ROOT).as_posix(),
            probability_clip=[0.001, 0.999],
            pilot_fit_seconds=mfvb_meta["fit_seconds"],
        )
    else:
        pi, probability, mean, sd_s, params = initialize_lasso(x, y, sigma2)
    sd_u, sd_t = 0.85, 0.35
    t = -ndtri(pi)
    u = t + np.hypot(sd_u, sd_t) * ndtri(probability)
    loc = np.r_[mean, u, t]
    sd = np.r_[sd_s, np.full_like(u, sd_u), sd_t]
    with torch.no_grad():
        model.q0.loc.copy_(torch.tensor(loc, dtype=model.q0.loc.dtype))
        model.q0.raw_log_scale.copy_(torch.tensor(np.log(sd), dtype=model.q0.loc.dtype))
    return dict(
        **params,
        prior_rate_for_initialization=float(pi),
        initial_q0_mean=loc.tolist(),
        initial_q0_sd=sd.tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=("baseline", "weak_signal", "low_snr"))
    parser.add_argument(
        "variant",
        choices=(
            "lasso_fixed",
            "lasso_anneal",
            "mfvb_fixed",
            "cold_replay",
            "cold_T035",
            "cold_T0250",
            "refine_checkpoint",
            "temperature_match",
        ),
    )
    parser.add_argument("--temperature", type=float, choices=(0.02, 0.03, 0.04, 0.05, 0.065, 0.075))
    parser.add_argument("--lr-multiplier", type=float, choices=(1.0, 0.5), default=1.0)
    args = parser.parse_args()
    matched = args.variant == "temperature_match"
    if matched != (args.temperature is not None):
        parser.error("temperature_match requires --temperature; archived variants use their saved temperature")
    half_lr_tau = 0.05 if args.setting == "low_snr" else 0.02
    if args.lr_multiplier != 1 and not (matched and args.temperature == half_lr_tau):
        parser.error(f"the half-learning-rate comparison for {args.setting} uses temperature {half_lr_tau}")
    comparator = ROOT / "data/ratflow/tuning_seed400" / args.setting / "cold_T035"
    if matched:
        args.variant = "tau_" + str(args.temperature).replace(".", "p")
        if args.lr_multiplier != 1:
            args.variant += "_half_lr"
    run_name = "fine_tuning_seed400" if matched else "tuning_seed400"
    folder = ROOT / "data/ratflow" / run_name / args.setting / args.variant
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "fit.json").exists():
        raise FileExistsError(folder / "fit.json")
    source = PREFLIGHT / "config/data" / (args.setting + ".npz")
    with np.load(source, allow_pickle=False) as z:
        tr, va = z["train"], z["val"]
        x, y = z["X"][tr].astype(float), z["y"][tr].astype(float)
        vx, vy = z["X"][va], z["y"][va]
        sigma2 = float(z["sigma2"])
    historic = json.loads((PREFLIGHT / "vi" / args.setting / "rat.json").read_text())
    original = historic["config"]
    arch = original["model_config"]
    temperatures = {"cold_T035": (0.035, 0.035), "cold_T0250": (0.25, 0.25), "lasso_anneal": (0.4, 0.1)}
    start, end = temperatures.get(args.variant, (0.1, 0.1))
    if matched:
        start = end = args.temperature
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with tempfile.TemporaryDirectory() as archive, threadpool_limits(1):
        replay.archive_source(archive)
        from Python import config as cfg, framework as fw

        fw.set_all_seeds(400)
        options = {**original["schedule_config"], "tau_start": start, "tau_end": end, "diag_R_final": 5000}
        if args.lr_multiplier != 1:
            options["base_lr"] *= args.lr_multiplier
        if args.variant == "refine_checkpoint":
            # A small-step continuation from the old optimizer's selected state.
            # Restart Adam and double the ELBO sample size to reduce gradient noise.
            options.update(
                base_lr=options["base_lr"] * 0.25,
                num_samples=128,
                n_anneal_stages=3,
                warmup_epochs=100,
                min_stage_epochs=100,
                max_stage_epochs=100,
            )
        schedule = cfg.StagewiseAnnealConfig(**options)
        train = inspect.getsource(fw.train_flow_stagewise)
        assert train.count("    checkpoints = {}") == 1
        context = {**vars(fw), "SelectedState": replay.SelectedState}
        if matched:
            budget_fields = ["epoch", "stage", "epoch_in_stage", "lr"]
            prior_trace = pd.read_csv(comparator / "trajectory.csv", usecols=budget_fields)
            lengths = prior_trace.groupby("stage").epoch_in_stage.max().tolist()
            stop = "if not is_warmup and stage_can_advance(stage_records, epoch_in_stage, cfg):"
            assert train.count(stop) == 1
            train = train.replace(stop, "if not is_warmup and epoch_in_stage == lengths[stage_index]:")
            context["lengths"] = lengths
        exec(train.replace("    checkpoints = {}", "    checkpoints = SelectedState(cfg)"), context)
        as_tensor = lambda arr: torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float32)
        begun = time.perf_counter()
        model = fw.build_flow_vi(
            X=as_tensor(x),
            y=as_tensor(y),
            sigma2=sigma2,
            tau=start,
            family="gaussian",
            beta_mode="sigmoid",
            coupling_type="semantic",
            hidden_units=arch["hidden_units"],
            num_hidden_layers=arch["num_hidden_layers"],
            K_q=arch["K_q"],
            K_g=arch["K_g"],
        )
        if args.variant == "refine_checkpoint":
            path = PREFLIGHT / "vi" / args.setting / "rat.pt"
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            initialization = dict(
                pilot="archived RAT checkpoint on the same training and validation split",
                pilot_source=path.relative_to(ROOT).as_posix(),
                pilot_epoch=historic["selected_epoch"],
                pilot_fit_seconds=historic["fit_seconds"],
            )
        elif matched or args.variant.startswith("cold_"):
            initialization = dict(
                pilot="original zero initialization", initial_q0_loc=0.0, initial_q0_log_sd=-2.5
            )
        else:
            initialization = initialize(model, x, y, sigma2, args.setting, args.variant)
        result = context["train_flow_stagewise"](
            model, as_tensor(vx), as_tensor(vy), sigma2, "gaussian", schedule, torch.device("cpu")
        )
        if matched:
            np.testing.assert_array_equal(result["history_df"][budget_fields[:3]], prior_trace[budget_fields[:3]])
            np.testing.assert_allclose(result["history_df"]["lr"], prior_trace["lr"] * args.lr_multiplier,
                                       rtol=0, atol=0 if args.lr_multiplier == 1 else 1e-8)
        ck = result["checkpoints"][result["selected_ckpt_id"]]
        fw.load_model_state(model, ck["state"], device=torch.device("cpu"))
        model.generative_model.set_tau(ck["meta"]["tau"])
        fit_seconds = time.perf_counter() - begun
        torch.manual_seed(130400)
        with torch.no_grad():
            post = fw.sample_posterior_latents(model, 5000)
        B = post["beta_hard"].numpy()
        A = post["active"].numpy().astype(bool)
        assert B.shape == A.shape == (5000, x.shape[1]) and np.isfinite(B).all() and (B[~A] == 0).all()
        np.savez_compressed(folder / "posterior.npz", B=B, A=A, pip=A.mean(0))
        torch.save(ck["state"], folder / "weights.pt")
        result["history_df"].to_csv(folder / "trajectory.csv", index=False)
        meta = dict(
            setting=args.setting,
            variant=args.variant,
            method="rat",
            family="gaussian",
            seed=400,
            split_seed=12345,
            draws=5000,
            draw_seed=130400,
            source_revision=historic["source_revision"],
            input=source.relative_to(ROOT).as_posix(),
            input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            prior="iid standard Gaussian s,u,t",
            likelihood_sigma2=sigma2,
            optimizer="Adam",
            posterior_mapping="s * (u > t)",
            initialization=initialization,
            model_config=arch,
            schedule=asdict(schedule),
            device="cpu",
            threads=1,
            checkpoint_rule="archived eligible minimum rounded recovery score, loss, epoch",
            selected_epoch=int(ck["meta"]["epoch"]),
            selected_temperature=float(ck["meta"]["tau"]),
            selected_checkpoint=int(result["selected_ckpt_id"]),
            validation_mse=float(ck["meta"]["val_mse"]),
            training_epochs=int(result["history_df"].epoch.max()),
            fit_seconds=fit_seconds,
            timing_scope="Model construction, initialization, fitting, and checkpoint restore; excludes previously fitted pilots and sampling.",
            torch_version=str(torch.__version__),
            python_version=sys.version.split()[0],
        )
        if matched:
            meta.update(stage_lengths=lengths, lr_multiplier=args.lr_multiplier,
                        comparator=(comparator/"fit.json").relative_to(ROOT).as_posix())
        (folder / "fit.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False, default=str), encoding="utf-8"
        )
        print(f"{args.setting} {args.variant} selected epoch {meta['selected_epoch']}", flush=True)


if __name__ == "__main__":
    main()
