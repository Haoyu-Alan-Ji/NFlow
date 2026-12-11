"""Compare RAT depth and training-only initializations at seed 400, p > n."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from scipy.special import ndtri
import torch


from seed400_paths import PREFLIGHT, ROOT

OUTPUT = ROOT / "data/ratflow/tuning_seed400/p_gt_n"
sys.path.insert(0, str(PREFLIGHT / "config"))
from vi_fit import archive_source


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(build, data, depth):
    return build(
        X=torch.from_numpy(data["X"][data["train"]]).float(),
        y=torch.from_numpy(data["y"][data["train"]]).float(),
        sigma2=float(data["sigma2"]), tau=.1, family="gaussian", beta_mode="sigmoid",
        K_q=depth // 2, K_g=depth // 2, hidden_units=64, num_hidden_layers=2,
        coupling_type="semantic", conditioner_type="mlp", scale_clip=2.,
    )


def sparse_pilot(X, y, mode):
    from sklearn.model_selection import KFold
    folds = KFold(n_splits=5, shuffle=True, random_state=400)
    if mode == "omp_init":
        from sklearn.linear_model import OrthogonalMatchingPursuitCV
        pilot = OrthogonalMatchingPursuitCV(cv=folds, max_iter=min(20,len(y)//3),
                                            fit_intercept=False).fit(X,y)
        return pilot.coef_, dict(initialization="training-only OMP, five-fold cross-validation, no intercept",
                                 pilot_max_nonzero=20)
    from sklearn.linear_model import LassoCV, Lasso
    alpha_max = np.max(np.abs(X.T @ y)) / len(y)
    grid = alpha_max * np.geomspace(1., .001, 100)
    pilot = LassoCV(alphas=grid, cv=folds, fit_intercept=False, max_iter=10000, tol=1e-6).fit(X,y)
    risk = pilot.mse_path_.mean(1)
    best = np.argmin(risk)
    se = pilot.mse_path_[best].std(ddof=1)/math.sqrt(folds.get_n_splits())
    alpha = float(np.max(pilot.alphas_[risk <= risk[best]+se]))
    lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=10000, tol=1e-6).fit(X,y)
    support = lasso.coef_ != 0
    coeff = np.zeros(X.shape[1], dtype=float)
    coeff[support] = np.linalg.lstsq(X[:, support], y, rcond=None)[0]
    return coeff, dict(initialization="training-only LassoCV one-standard-error support and least-squares refit",
                       pilot_cv_folds=5, pilot_minimum_mse=float(risk[best]), pilot_standard_error=float(se),
                       pilot_alpha_minimum_mse=float(pilot.alphas_[best]), pilot_alpha=alpha,
                       pilot_alpha_grid="100 log-spaced values from max(abs(X' y))/n to 0.001 times that value",
                       pilot_intercept=False, pilot_lasso_max_iter=10000, pilot_lasso_tol=1e-6)


@torch.no_grad()
def initialize(model, build, data, depth, mode):
    p = model.generative_model.p
    if mode in {"omp_init","lasso_init"}:
        X = model.generative_model.X.numpy().astype(float)
        y = model.generative_model.y.numpy().astype(float)
        coefficients, info = sparse_pilot(X,y,mode)
        support = coefficients != 0
        prob = np.where(support,.9,.02)
        threshold_sd = .25
        margin_sd = math.hypot(1.,threshold_sd)
        threshold = -margin_sd * ndtri(prob.mean())
        slab_sd = np.ones(p)
        slab_sd[support] = np.sqrt(float(data["sigma2"])*np.diag(np.linalg.pinv(X[:,support].T @ X[:,support])))
        location = np.r_[coefficients, threshold+margin_sd*ndtri(prob),threshold]
        model.q0.loc.copy_(torch.from_numpy(location))
        model.q0.raw_log_scale.copy_(torch.from_numpy(np.log(np.r_[slab_sd,np.ones(p),threshold_sd])))
        return dict(**info, pilot_kfold_shuffle_seed=400, pilot_nonzero=int(support.sum()),
                    pilot_selected_1based=(np.flatnonzero(support)+1).tolist(),
                    initial_threshold_sd=threshold_sd, initial_threshold_mean=threshold,
                    initial_gate_sd=1., initial_inclusion_probabilities=[.9,.02],
                    initial_slab="pilot least-squares coefficients; LS standard errors on pilot support and unit sd elsewhere")
    if mode in {"mfvb_init","mfvb_start"}:
        path = PREFLIGHT / "vi/p_gt_n/mfvb.parameters.npz"
        with np.load(path, allow_pickle=False) as params:
            prob = params["pip"].clip(1e-6, 1-1e-6)
            threshold_sd = .25
            margin_sd = math.hypot(1., threshold_sd)
            threshold = -margin_sd * ndtri(prob.mean())
            # Match the fitted inclusion probabilities at initialization. A slab
            # for a mostly inactive coordinate starts with near-prior variance.
            slab_var = prob * params["sd_active"]**2 + (1-prob)
            location = np.r_[params["mean_active"], threshold + margin_sd * ndtri(prob), threshold]
            sd = np.r_[np.sqrt(slab_var), np.ones(p), threshold_sd]
        model.q0.loc.copy_(torch.from_numpy(location))
        model.q0.raw_log_scale.copy_(torch.from_numpy(np.log(sd)))
        return dict(initialization="training-only archived MFVB variational parameters",
                    initialization_file=str(path.relative_to(ROOT)), initialization_sha256=digest(path),
                    initial_threshold_sd=threshold_sd, initial_threshold_mean=threshold,
                    initial_gate_sd=1., initial_slab="MFVB active mean; variance = PIP * MFVB active variance + (1-PIP)",
                    initial_gate_mean="threshold mean + sqrt(1+threshold_sd^2) * normal_ppf(clipped MFVB PIP)",
                    pip_clip=[1e-6,1-1e-6])

    path = PREFLIGHT / "vi/p_gt_n/rat.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert torch.equal(saved["generative_model.X"], model.generative_model.X)
    assert torch.equal(saved["generative_model.y"], model.generative_model.y)
    missing, unexpected = model.load_state_dict(saved, strict=depth == 64)
    assert not unexpected
    assert all(k.startswith("posterior_flow.layers.") and int(k.split(".")[2]) >= 192 for k in missing)
    # Verify both the transport and the change-of-variables term on identical inputs.
    original = load_model(build, data, 64)
    original.load_state_dict(saved)
    _, z = original.q0.rsample(64)
    before = original.posterior_flow(z, return_logdet=True)
    after = model.posterior_flow(z, return_logdet=True)
    assert all(torch.isfinite(x).all() and torch.equal(x,y) for x,y in zip(before,after))
    return dict(initialization="archived K64 RAT, epoch 9350; added cycles start at identity",
                initialization_file=str(path.relative_to(ROOT)), initialization_sha256=digest(path),
                initial_transport_max_error=0., initial_logdet_max_error=0.)


@torch.no_grad()
def readout(model, n, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        z, _ = model.sample_posterior(n)
        decoded = model.generative_model.decode(z)
    return decoded["beta_hard"], decoded["active"].bool()


def run(depth, mode):
    source = PREFLIGHT / "config/data/p_gt_n.npz"
    with np.load(source, allow_pickle=False) as pack:
        data = {k: pack[k] for k in ("train","val","X","y","sigma2")}
    variant = f"k{depth}_{mode}"
    dest = OUTPUT / variant
    if dest.exists():
        raise FileExistsError(dest)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as code, tempfile.TemporaryDirectory(dir=OUTPUT) as staging:
        archive_source(code)
        from Python.model import build_flow_vi
        torch.set_num_threads(2)
        torch.manual_seed(400)
        model = load_model(build_flow_vi, data, depth)
        initial = initialize(model, build_flow_vi, data, depth, mode)
        torch.manual_seed(240400)  # common training draws across both depths
        epochs, interval, lr = (0 if mode == "mfvb_start" else 200), 25, 2.5e-5
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        Xv = torch.from_numpy(data["X"][data["val"]]).double()
        yv = torch.from_numpy(data["y"][data["val"]]).double()
        variance = float(data["sigma2"])
        history, best = [], None
        start = time.perf_counter()
        for epoch in range(epochs+1):
            if epoch:
                optimizer.zero_grad(set_to_none=True)
                loss = model.neg_elbo(64)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite ELBO at epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
                optimizer.step()
            if epoch % interval:
                continue
            beta, active = readout(model, 512, 150400)
            residual = yv[:, None] - Xv @ beta.double().T
            ll = -.5*(math.log(2*math.pi*variance)+residual.square()/variance)
            val_nll = -(ll.logsumexp(dim=1)-math.log(len(beta))).mean().item()
            history.append(dict(epoch=epoch, validation_nll=val_nll,
                                train_negative_elbo=loss.item() if epoch else None,
                                selected_size=int((active.float().mean(0)>.5).sum())))
            print(variant, epoch, round(val_nll,4), history[-1]["selected_size"], flush=True)
            if (epoch or not epochs) and (best is None or val_nll < best[0]):
                best = (val_nll, epoch, copy.deepcopy(model.state_dict()))
        elapsed = time.perf_counter()-start
        model.load_state_dict(best[2])
        beta, active = readout(model, 5000, 130400)
        B, A = beta.numpy(), active.numpy()
        assert B.shape == A.shape == (5000,500) and np.isfinite(B).all() and not np.any(B[~A])
        d = Path(staging)
        np.savez_compressed(d/"posterior.npz", B=B, A=A, pip=A.mean(axis=0))
        torch.save(best[2], d/"selected.pt")
        with (d/"trajectory.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        meta=dict(setting="p_gt_n", variant=variant, method="rat", family="gaussian",
                  source_revision="31fb5f3056c439b3b3e1e2246636fb0bb4fa69d0", K=depth,
                  K_q=depth//2, K_g=depth//2, coupling="semantic", conditioner="MLP",
                  width=64, hidden_layers=2, data_seed=400, split_seed=12345,
                  dataset=str(source.relative_to(ROOT)), data_sha256=digest(source),
                  n=100, p=500, train=60, validation=20, test=20, sigma2=variance,
                  prior="independent standard normal s, u, shared t", tau=.1, support_threshold=.5,
                  optimizer="Adam", learning_rate=lr, schedule="constant", optimizer_reset=True,
                  optimizer_betas=[.9,.999], grad_clip=3., epochs=epochs, elbo_samples=64,
                  training_seed=240400, initialization_seed=400, selected_epoch=best[1],
                  validation_seed=150400, validation_draws=512, validation_nll=best[0],
                  checkpoint_rule=("untrained initializer" if not epochs else
                                   "lowest hard posterior predictive Gaussian validation NLL every 25 steps (epochs 25..200)"),
                  draws=5000, posterior_seed=130400, inference="hard", device="cpu", threads=2,
                  fit_seconds=elapsed, torch_version=str(torch.__version__), **initial)
        (d/"fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False),encoding="utf-8")
        os.rename(staging, dest)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("depth",type=int,choices=[64,80])
    parser.add_argument("initialization",choices=["continuation","mfvb_init","mfvb_start","omp_init","lasso_init"])
    a=parser.parse_args()
    run(a.depth,a.initialization)
