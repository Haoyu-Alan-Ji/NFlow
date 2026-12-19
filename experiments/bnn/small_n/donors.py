"""Train-only input scores for the small-sample experiment.

Only the vector under 'score' is passed to the BNN. The remaining arrays
are for replay and evaluation, with indices relative to the training subset.
"""
import torch
import numpy as np

from Python.ratflow.mfvb import fit_mfvb


def _training(X_train, y_train):
    x, y = np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=float)
    if x.ndim != 2 or x.shape[0] != 100 or x.shape[1] < 2 or y.shape != (100,):
        raise ValueError("Expected 100 training rows and a vector of noisy responses")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite training observations")
    return x, y


def _oof(codes, cells, y, fold, prior):
    """One histogram per row of codes, shrinking to held-out prior predictions."""
    rows = len(codes)
    # Disjoint integer labels let a single bincount fit every histogram.
    labels = codes + cells * np.arange(rows)[:, None]
    pred = np.empty_like(labels, dtype=float)
    for i in range(5):
        test = fold == i
        train_labels = labels[:, ~test].ravel()
        n = np.bincount(train_labels, minlength=rows*cells)
        sums = np.bincount(train_labels, np.tile(y[~test], rows), minlength=rows*cells)
        at = labels[:, test]
        m = prior[:, test]
        pred[:, test] = np.where(n[at], (sums[at] + 3*m)/(n[at] + 3), m)
    return pred


def nonparametric(X_train, y_train, seed):
    """Cross-fit three-bin gains and calibrate the *maximum* by permutation."""
    x, y = _training(X_train, y_train)
    n, p = x.shape
    bins = np.searchsorted([-2.5/3, 2.5/3], x.T, side="right")
    streams = np.random.SeedSequence(seed).spawn(1+p)
    fold = np.random.default_rng(streams[0]).permutation(n) % 5
    constant = np.array([y[fold != i].mean() for i in range(5)])[fold][None, :]
    single = _oof(bins, 3, y, fold, constant)
    mse0 = np.mean((constant - y)**2)
    mse1 = np.mean((single - y)**2, axis=1)
    gains = mse0 - mse1
    conditional = np.full((p, p), np.nan)  # [added column j, existing partner k]
    maxima = np.empty((p, 100))
    for j in range(p):
        # Row 0 is observed. Each later row independently permutes column j,
        # using that same permutation for the single fit and every partner.
        rng = np.random.default_rng(streams[j+1])
        candidates = np.tile(bins[j], (100, 1))
        rng.permuted(candidates[1:], axis=1, out=candidates[1:])
        univariate = _oof(candidates, 3, y, fold, constant)
        marginal = mse0 - np.mean((univariate - y)**2, axis=1)
        partners = np.flatnonzero(np.arange(p) != j)
        codes = 3*candidates[:, None, :] + bins[partners]
        pair = _oof(codes.reshape(-1, n), 9, y, fold, np.tile(single[partners], (100, 1)))
        gain = mse1[partners] - np.mean((pair.reshape(codes.shape) - y)**2, axis=2)
        conditional[j, partners] = gain[0]
        maxima[j] = np.maximum(marginal, gain.max(axis=1))

    observed, null = maxima[:, 0], maxima[:, 1:]
    u = (1 + (null >= observed[:, None]).sum(axis=1))/100
    score = np.where(observed > 0, np.maximum(0., 1 - u/.10), 0.)
    return dict(score=score, G=gains, G_conditional=conditional, D=observed,
                D_perm=null, u=u, s=score, fold=fold, seed=np.asarray(seed))


def traditional(X_train, y_train, seed):
    """Gaussian Bernoulli–slab MFVB from the frozen RAT-Flow protocol.

    Centering to handle the intercept is specific to this small-n interface.
    Preserve raw units and isolate the donor's torch.manual_seed call.
    """
    x, y = _training(X_train, y_train)
    x_mean, y_mean = x.mean(axis=0), y.mean()
    with torch.random.fork_rng():
        fit = fit_mfvb(
            x - x_mean, y - y_mean, family="gaussian", sigma2=1.0,
            epochs=700, lr=0.035, seed=seed, draws=0,
            slab_var=1.0, slab_mode="em", restarts=1, print_every=0,
        )
    expected = dict(method="traditional_spike_slab_mfvb", family="gaussian",
                    optimizer="gaussian_Adam_variational_EM", em_iterations=30,
                    restarts=1, cavi_sweeps=0, slab_mode="em", slab_prior_initial_var=1.)
    if any(fit[k] != v for k, v in expected.items()):
        raise RuntimeError("MFVB fit differs from the Gaussian donor protocol")
    rho = fit["pip"]
    for key in ("pip", "mean_active", "sd_active", "pi_hat", "slab_prior_var", "neg_elbo_bound"):
        if not np.isfinite(fit[key]).all():
            raise FloatingPointError(f"Nonfinite MFVB output {key}")
    if rho.dtype != np.float64 or rho.shape != (x.shape[1],) or ((rho < 0) | (rho > 1)).any():
        raise ValueError("Invalid MFVB inclusion probabilities")
    # fit_mfvb reports the actual M-step count, not the number of Adam steps.
    # The regression test counts optimizer calls including the last 10 E steps.
    metadata = {k: np.asarray(fit[k]) for k in (*expected, "neg_elbo_bound")}
    return dict(score=rho, rho=rho, x_mean=x_mean, y_mean=np.asarray(y_mean),
                seed=np.asarray(seed), epochs_requested=np.asarray(700), **metadata)
