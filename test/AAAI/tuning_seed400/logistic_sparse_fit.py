"""Train RAT from two sparse logistic pilots on the frozen strong-signal split."""
import argparse
import copy
import csv
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.special import expit, gammaln, ndtri
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from threadpoolctl import threadpool_limits
import torch

from highdim import ROOT, archive_source, digest, readout
from vi_fit import REV


SOURCE = ROOT / "data/ratflow/logistic_signal_scale_seed400/raw_scale.npz"
DEST = ROOT / "data/ratflow/logistic_selection_seed400"
STEPS = 700
DRAW_SEED = 130400


def logistic_slab(X, y):
    """Joint conditional unit-slab MAP, covariance diagonal and Laplace evidence."""
    k = X.shape[1]
    w = np.zeros(k)
    if k == 0:
        return w, w, -len(y) * math.log(2)
    identity = np.eye(k)

    def penalized(v):
        eta = X @ v
        return y @ eta - np.logaddexp(0, eta).sum() - .5 * (v @ v)

    for _ in range(50):
        prob = expit(X @ w)
        hessian = identity + X.T @ ((prob * (1 - prob))[:, None] * X)
        step = np.linalg.solve(hessian, X.T @ (y - prob) - w)
        if np.abs(step).max() < 1e-8:
            break
        previous = penalized(w)
        for _ in range(20):
            if penalized(w + step) >= previous - 1e-10:
                break
            step *= .5
        w += step
    prob = expit(X @ w)
    hessian = identity + X.T @ ((prob * (1 - prob))[:, None] * X)
    sd = np.sqrt(np.diag(np.linalg.inv(hessian)))
    return w, sd, penalized(w) - .5 * np.linalg.slogdet(hessian)[1]


def lasso(X, y, c):
    return LogisticRegression(penalty="l1", solver="liblinear", fit_intercept=False,
                              C=c, max_iter=1000, tol=1e-7, random_state=400).fit(X, y).coef_[0]


def select_c(X, y):
    grid = np.array([.03, .06, .125, .25, .5, 1., 2., 4., 8.])
    losses = []
    for train, val in StratifiedKFold(5, shuffle=True, random_state=400).split(X, y):
        fold = []
        for c in grid:
            # Liblinear's C multiplies the summed likelihood. Match mean-loss penalties.
            eta = X[val] @ lasso(X[train], y[train], c * len(y) / len(train))
            fold.append(np.mean(np.logaddexp(0, eta) - y[val] * eta))
        losses.append(fold)
    losses = np.array(losses)
    index = np.argmin(losses.mean(0))
    se = losses[:, index].std(ddof=1) / np.sqrt(len(losses))
    c = float(grid[losses.mean(0) <= losses.mean(0)[index] + se][0])
    return c, dict(l1_C=c, l1_C_grid=grid.tolist(), cv_seed=400, 
                   cv_mean_nll=losses.mean(0).tolist(), cv_minimum_se=float(se),
                   rule="smallest C within one standard error of minimum five-fold stratified CV NLL")


def stability(X, y, c):
    p, reps = X.shape[1], 96
    count, sums, second = np.zeros(p), np.zeros(p), np.zeros(p)
    splitter = StratifiedShuffleSplit(reps, train_size=.8, random_state=140400)
    for subset, _ in splitter.split(X, y):
        Xs, ys = X[subset], y[subset]
        support = lasso(Xs, ys, c * len(y) / len(subset)) != 0
        mu, sd, _ = logistic_slab(Xs[:, support], ys)
        count[support] += 1
        sums[support] += mu
        second[support] += sd**2 + mu**2
    mu = sums / np.maximum(count, 1)
    variance = np.where(count > 0, second / np.maximum(count, 1) - mu**2, 1.)
    phi = (count + .5) / (reps + 1)
    return (phi, mu, np.sqrt(variance)), dict(resamples=reps, train_fraction=.8, seed=140400,
                      initialization="stratified subsample L1 selection frequency with half-count smoothing; conditional unit-slab Laplace moments")


def search(X, y, c):
    p = X.shape[1]
    cache = {}

    def fit(indices):
        key = tuple(sorted(indices))
        if key not in cache:
            mu, sd, evidence = logistic_slab(X[:, key], y)
            k = len(key)
            log_subset_prior = gammaln(k+1) + gammaln(p-k+1) - gammaln(p+1)
            cache[key] = (evidence + log_subset_prior, mu, sd)
        return cache[key]

    def climb(start):
        current = frozenset(start)
        while True:
            neighbors = [current ^ {j} for j in range(p)]
            candidate = max(neighbors, key=lambda s: fit(s)[0])
            if fit(candidate)[0] <= fit(current)[0] + 1e-8:
                return current
            current = candidate

    starts = [(), np.flatnonzero(lasso(X, y, c))]
    modes = [climb(start) for start in starts]
    mode = max(modes, key=lambda s: fit(s)[0])
    phi, mu, sd = np.zeros(p), np.zeros(p), np.ones(p)
    for j in range(p):
        included = sorted(mode | {j})
        score, means, scales = fit(included)
        index = included.index(j)
        phi[j] = expit(score - fit(mode - {j})[0])
        mu[j], sd[j] = means[index], scales[index]
    return (phi, mu, sd), dict(initialization="add/drop Laplace subset search, unit Gaussian slab, beta-binomial(1,1) model size, one-coordinate conditional probabilities around best visited mode",
                               start_sizes=[len(s) for s in starts], local_mode_sizes=[len(s) for s in modes],
                               mode_feature_indices_zero_based=sorted(map(int, mode)), subset_fits=len(cache))


@torch.no_grad()
def place_pilot(model, pilot):
    prob, mu, sd = pilot
    prob = prob.clip(1e-6, 1-1e-6)
    margin_sd = math.hypot(1, .25)
    threshold = -margin_sd * ndtri(prob.mean())
    loc = np.r_[mu, threshold + margin_sd * ndtri(prob), threshold]
    scale = np.r_[np.sqrt(prob * sd**2 + (1-prob)), np.ones(len(prob)), .25]
    model.q0.loc.copy_(torch.from_numpy(loc))
    model.q0.raw_log_scale.copy_(torch.from_numpy(np.log(scale)))


@torch.no_grad()
def evaluate(model, X, y):
    B, A = readout(model, 1024, 150400)
    signs = (2*y - 1)[:, None]
    loglik = torch.nn.functional.logsigmoid((X @ B.double().T) * signs)
    nll = -(loglik.logsumexp(dim=1) - math.log(len(B))).mean().item()
    return nll, int((A.double().mean(0) > .5).sum())


def save(dest, model, history, meta):
    if (dest / "fit.json").exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        B, A = readout(model, 5000, DRAW_SEED)
    B, A = B.numpy(), A.numpy()
    assert B.shape == A.shape == (5000, 100) and np.isfinite(B).all() and not np.any(B[~A])
    np.savez_compressed(dest/"posterior.npz", B=B, A=A, pip=A.mean(0))
    torch.save(model.state_dict(), dest/"selected.pt")
    with (dest/"trajectory.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    (dest/"fit.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{dest.name} epoch={meta['selected_epoch']} val={meta['validation_nll']:.5f}", flush=True)


def run(family):
    common = dict(seed=400, family="logistic", method="RAT", data_file=SOURCE.relative_to(ROOT).as_posix(),
                  data_sha256=digest(SOURCE), archived_commit=REV, script_sha256=digest(Path(__file__)),
                  training_seed=240400, posterior_draws=5000, posterior_seed=DRAW_SEED,
                  validation_draws=1024, validation_seed=150400, validation_score="hard posterior predictive NLL",
                  donor=family, checkpoint_interval=50, optimizer="Adam", lr=.0001, elbo_samples=64,
                  gradient_clip=3., tau=.1, schedule="fixed", K_q_K_g="K/2 each",
                  coupling_type="semantic", conditioner_type="mlp", hidden_units=64, num_hidden_layers=2,
                  scale_clip=2., beta_mode="sigmoid", sigma2=1., prior="archived generative defaults",
                  threads=1, device="cpu", split="stored train and val indices", threshold_sd=.25,
                  initial_slab_sd="sqrt(phi*conditional_sd^2 + (1-phi))", pilot_probability_clip=[1e-6,1-1e-6])
    with np.load(SOURCE, allow_pickle=False) as source:
        tr, va = source["train"], source["val"]
        X, y = source["X"], source["y"]
        Xt, yt = X[tr].astype(float), y[tr].astype(float)
        Xv, yv = torch.from_numpy(X[va]).double(), torch.from_numpy(y[va]).double()
    start = time.perf_counter()
    c, cv = select_c(Xt, yt)
    pilot, info = (stability if family == "stability_l1" else search)(Xt, yt, c)
    t_pilot = time.perf_counter() - start
    pilot_dir = DEST / "_pilots"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    path = pilot_dir / (family+".npz")
    np.savez_compressed(path, prob=pilot[0], mean_active=pilot[1], sd_active=pilot[2])
    common.update(pilot_file=path.relative_to(ROOT).as_posix(), pilot_sha256=digest(path),
                  pilot_seconds=t_pilot, pilot_config=dict(**cv, **info))
    print(f"{family} C={c}, pilot size at .5={np.sum(pilot[0]>.5)}", flush=True)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as src:
        archive_source(src)
        from Python.model import build_flow_vi
        for depth in (8, 16):
            torch.manual_seed(400)
            model = build_flow_vi(X=torch.from_numpy(Xt).float(), y=torch.from_numpy(yt).float(),
                             sigma2=1., tau=.1, family="logistic", beta_mode="sigmoid",
                             K_q=depth//2, K_g=depth//2, hidden_units=64, num_hidden_layers=2,
                             coupling_type="semantic", conditioner_type="mlp", scale_clip=2.)
            place_pilot(model, pilot)
            initial_nll, size = evaluate(model, Xv, yv)
            history = [dict(epoch=0, validation_nll=initial_nll, train_negative_elbo=None, selected_size=size)]
            if depth == 8:
                variant = family+"_start"
                save(DEST/variant, model, history, dict(common, variant=variant, K=depth, depth=depth,
                            epochs=0, selected_epoch=0, validation_nll=initial_nll, initial_validation_nll=initial_nll,
                            checkpoint_rule="untrained donor in identity-initialized RAT"))
            torch.manual_seed(240400)
            opt = torch.optim.Adam(model.parameters(), lr=.0001)
            clock = time.perf_counter()
            best = None
            for epoch in range(1, STEPS + 1):
                opt.zero_grad(set_to_none=True)
                loss = model.neg_elbo(64)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite loss at epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
                opt.step()
                if epoch % 50 == 0:
                    val, size = evaluate(model, Xv, yv)
                    history.append(dict(epoch=epoch, validation_nll=val, train_negative_elbo=loss.item(),
                                        selected_size=size))
                    if best is None or val < best[0]:
                        best = (val, epoch, copy.deepcopy(model.state_dict()))
            model.load_state_dict(best[2])
            elapsed = time.perf_counter() - clock
            variant = f"{family}_k{depth}"
            save(DEST/variant, model, history, dict(common, variant=variant, K=depth, depth=depth,
                 epochs=STEPS, selected_epoch=best[1], validation_nll=best[0], initial_validation_nll=initial_nll,
                 best_including_zero_epoch=best[1] if best[0] < initial_nll else 0,
                 best_including_zero_nll=min(best[0], initial_nll), training_seconds=elapsed,
                 checkpoint_rule="minimum positive-step validation NLL; independent donor saved for the zero-inclusive comparison"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["stability_l1", "laplace_search"])
    with threadpool_limits(limits=1):
        run(parser.parse_args().family)
