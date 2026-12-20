"""Offline evaluation of the fixed direct polynomial and actual BNN draws.

The primary projection matches poly_transfer (all main effects and true
pairs through degree ten). A second projection records *all* signed terms
through degree six, including every off-support pair. No fitted parameter
or training random stream is touched.
"""
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch
from scipy.stats import qmc

from ..fit import CONSTANT_SD
from ..poly_transfer import basis, design, evaluate as old, geometry
from ..recovery import projection_math as pm, projection_predict as pp
from .network import decoder

DEV_SEED, FORMAL_SEED = 4383120, 5383120
R, POINTS, D = pm.SCRAMBLES, 2**pm.POWER[20], pm.MAX_DEGREE
TERMS = basis.indices()
INDEX = {tuple(term): i for i, term in enumerate(TERMS)}


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


@lru_cache(2)
def _inputs(formal):
    start = FORMAL_SEED if formal else DEV_SEED
    grids = [qmc.Sobol(20, scramble=True, seed=start+i).random_base2(pm.POWER[20])
             for i in range(R)]
    return 2.5*(2*np.concatenate(grids)-1)


@lru_cache(1)
def _grid(formal, device):
    x = _inputs(formal)
    psi = np.ascontiguousarray(pm.orthonormal(x)[:, :, 1:])
    return (torch.as_tensor(x, dtype=torch.float32, device=device),
            torch.as_tensor(psi, device=device))


@lru_cache(4)
def _truth(spec, formal):
    signal = design.values(spec, _inputs(formal)).sum(1).reshape(R, POINTS)
    truth = geometry.truth(spec)
    c6 = np.array([truth.get(tuple(a), 0.) for a in geometry.as_indices(TERMS)])
    c6[np.abs(c6) < 1e-13] = 0.
    return signal, c6


def _project6(psi, mu, origin, a):
    """All pair moments in one product per scramble, never a 131072 x 2970 matrix.

    The factors of a bivariate term of total degree <= 6 have degree <= 5.
    Subtracting the prediction at zero is an unbiased control variate for
    each nonconstant orthogonal term, as in the original projection.
    """
    z = psi[:, :, :5].reshape(R, POINTS, 100)
    delta = (mu-origin).reshape(R, POINTS, 1)
    moments = torch.bmm((z*delta).transpose(1, 2), z).cpu().numpy()/POINTS
    j, r, k, s = TERMS.T
    single = k < 0
    out = np.empty((R, len(TERMS)))
    out[:, single] = a[:, (j*D+r)[single]]
    out[:, ~single] = moments[:, (j*5+r-1)[~single], (k*5+s-1)[~single]]
    return out


def _draws(xi, dec, device):
    draws = torch.as_tensor(xi, dtype=torch.float32, device=device)
    if draws.shape != (500, dec.layout.dim):
        raise ValueError(f"Expected 500 joint draws for {dec.layout.widths}, got {draws.shape}")
    return draws


def _structure(dec, xi):
    pip = dec.events(xi)["active"].double().mean(0).cpu().numpy()
    paths = dec.paths(xi)
    return dict(pip=pip[:20], hidden_pip=pip[20:],
                path_density=paths.double().mean().item(),
                no_path=(paths == 0).double().mean().item())


@torch.no_grad()
def score(data, *, teacher=None, xi=None, width=20, device="cuda", formal=False):
    """NPZ record for a teacher OR a single snapshot, with matched frozen draws."""
    if (teacher is None) == (xi is None):
        raise ValueError("Supply exactly one frozen predictor")
    device = torch.device(device)
    start = _clock(device)
    test = data["test"]
    xt = data["X"][test]
    if teacher is None:
        dec = decoder(width, device)
        draws = _draws(xi, dec, device)
        pred = dec(torch.as_tensor(xt, dtype=torch.float32, device=device), draws)
        pred = pred.double().mean(0).cpu().numpy()
        aux = _structure(dec, draws)
    else:
        pred = teacher(xt)
    mid = _clock(device)
    spec = design.components(data)
    alpha, c = geometry.evaluation_basis(spec)
    f, c6 = _truth(spec, formal)
    x, psi = _grid(formal, device)
    if teacher is None:
        mu, origin = pp.mean_function(x, draws, dec)
    else:
        mu, origin, _, aux = old._poly(teacher, spec, psi, xt[:0])
        exact = np.zeros(len(TERMS))
        exact[[INDEX[tuple(t)] for t in teacher.terms]] = teacher.beta
        aux.update(exact6=exact, exact_intercept=teacher.intercept)
        exact_r2 = (2*exact@c6 - exact@exact - teacher.intercept**2)/pm.VAR
        np.testing.assert_allclose(exact_r2, aux["polynomial_exact_r2"], atol=1e-12)
    a = old._project(psi, mu, origin, spec)
    a6 = _project6(psi, mu, origin, a)
    mse = np.square(mu.cpu().numpy().reshape(R, POINTS)-f).mean(1)
    if not all(np.isfinite(v).all() for v in (a, a6, mse, pred)):
        raise FloatingPointError("Nonfinite evaluation")
    end = _clock(device)
    return dict(alpha=alpha, c=c, a=a, terms6=TERMS, a6=a6, c6=c6,
                loss=mse, f2=np.square(f).mean(1), points_each=POINTS,
                groups=data["groups"], kinds=np.array([kind for kind, _ in spec]),
                sobol_seed=FORMAL_SEED if formal else DEV_SEED,
                test_pred=pred, test_signal=data["signal"][test], test_y=data["y"][test],
                test_s=mid-start, integration_s=end-mid, evaluation_s=end-start, **aux)


@torch.no_grad()
def dynamics(check_x, check_y, draws, width=20, device="cuda"):
    """Draws maps logged step -> already transformed xi. No resampling or CP."""
    device = torch.device(device)
    start = _clock(device)
    dec = decoder(width, device)
    x = torch.as_tensor(check_x, dtype=torch.float32, device=device)
    y = torch.as_tensor(check_y, dtype=torch.float64, device=device)
    if x.ndim != 2 or x.shape[1] != 20 or y.shape != (len(x),) or not draws:
        raise ValueError("Expected 20-column check points, scalar targets and draws")
    records = []
    for step, value in sorted(draws.items()):
        xi = _draws(value, dec, device)
        pred = torch.cat([dec(block, xi) for block in x.split(512)], 1).double()
        mu = pred.mean(0)
        err, draw_err, var = torch.stack(((mu-y).square().mean(), (pred-y).square().mean(),
                                         (pred-mu).square().mean())).cpu().numpy()
        np.testing.assert_allclose(draw_err, err+var, rtol=1e-10, atol=1e-12)
        if not np.isfinite([err, draw_err, var]).all():
            raise FloatingPointError("Nonfinite dynamic prediction")
        aux = _structure(dec, xi)
        h1, h2 = aux["hidden_pip"].reshape(2, width).sum(1)
        records.append(dict(step=step, teacher_mean_mse=err, teacher_draw_mse=draw_err,
                            predictive_variance=var, h1=h1, h2=h2, input_pip_sum=aux["pip"].sum(),
                            path_density=aux["path_density"], no_path=aux["no_path"]))
    return dict(diagnostic_s=_clock(device)-start,
                **{k: np.array([row[k] for row in records]) for k in records[0]})


def _selection(d, spec):
    if "order_energy" in d:
        return old._support(d, spec)
    active = np.zeros(20, bool)
    for _, group in spec:
        active[list(group)] = True
    out = old._selection(active, d["pip"], np.full(20, np.nan))
    h1, h2 = d["hidden_pip"].reshape(2, -1)
    out.update(h1=h1.sum(), h2=h2.sum(), h1_selected=(h1 > .5).sum(),
               h2_selected=(h2 > .5).sum(), path_density=float(d["path_density"]),
               no_path=float(d["no_path"]), input_pip_sum=d["pip"].sum())
    return out, []


def _errors(d, spec, a, c):
    """Original MSE units. Cross-scramble products remove integration noise bias.

    The three sets overlap. False pairs are a subset of false terms. True
    nonzero terms also include degrees 7-10 of the main/true-pair projection.
    No cross-scramble estimate is clipped at zero.
    """
    c6, a6 = d["c6"], d["a6"]
    j, _, k, _ = d["terms6"].T
    off = k >= 0
    for _, group in spec:
        if len(group) == 2:
            off &= ~((j == min(group)) & (k == max(group)))
    if np.any(c6[off]):
        raise ValueError("A nonzero coefficient fell outside the true pairs")
    err = pm.cross_square(a-c)
    err6 = pm.cross_square(a6-c6)
    out = dict(true_error=err[c != 0].sum(), true6_error=err6[c6 != 0].sum(),
               false_term_error=err6[c6 == 0].sum(), false_pair_error=err6[off].sum())
    if "exact6" in d:
        exact = np.square(d["exact6"]-c6)
        out.update(exact_true6_error=exact[c6 != 0].sum(),
                   exact_false_term_error=exact[c6 == 0].sum(),
                   exact_false_pair_error=exact[off].sum())
    return out


def rows(d):
    """Summary, degree, individual component and direct ranking records.

    As in poly_transfer, d=0 in a component row sums all covered orders
    over that exact support. Aggregate gains are divided by 2.25. Component
    normalized_gain is relative to that component's own signal variance.
    """
    a, c, alpha = d["a"], d["c"], d["alpha"]
    if a.shape != (R, len(c)) or len(c) != len(alpha)+1 or d["a6"].shape != (R, len(TERMS)):
        raise ValueError("Mismatched integration archive")
    spec = [(str(kind), tuple(int(i) for i in group if i >= 0))
            for kind, group in zip(d["kinds"], d["groups"], strict=True)]
    gains = np.stack([pm.statistics(a, c)] +
                     [pm.statistics(np.delete(a, i, 0), c) for i in range(R)])
    loss = old._replicates(d["loss"])
    r2 = 1-loss/pm.VAR
    controlled = r2+(old._replicates(d["f2"])-pm.VAR)/pm.VAR
    pred = d["test_pred"]
    test = d["test_signal"].astype(float)
    mse = np.square(pred-test).mean()
    out = dict(test_mse=mse, test_r2=1-mse/test.var(),
               test_y_mse=np.square(pred-d["test_y"]).mean(),
               pred_sd=pred.std(), near_constant=pred.std() < CONSTANT_SD,
               evaluation_s=float(d["evaluation_s"]), test_s=float(d["test_s"]),
               integration_s=float(d["integration_s"]), intercept=a[:, 0].mean(),
               scrambles=R, points_each=int(d["points_each"]), sobol_seed=int(d["sobol_seed"]),
               polynomial_exact_r2=float(d.get("polynomial_exact_r2", np.nan)))
    covered = gains[:, 1:].sum(1)
    for key, v in dict(population_r2=r2, population_mse=loss, population_r2_cv=controlled,
                       constant_gain=gains[:, 0], covered_gain=covered,
                       remainder_gain=r2-covered-gains[:, 0]).items():
        out.update(old._estimate(key, v))
    support, ranks = _selection(d, spec)
    out.update(support)
    out.update(_errors(d, spec, a, c))
    g = gains[:, 1:]
    degree = alpha.sum(1)
    arity = np.count_nonzero(alpha, axis=1)
    main, pair = arity == 1, arity == 2
    degrees, groups = [], []
    true_support = np.zeros(len(alpha), bool)
    for index, (kind, cols) in enumerate(spec, 1):
        target = np.zeros(20, bool)
        target[list(cols)] = True
        selected = np.all((alpha > 0) == target, axis=1)
        true_support |= selected
        for i in (0, *range(len(cols), D+1)):
            mask = selected if i == 0 else selected & (degree == i)
            net = g[:, mask].sum(1)
            groups.append(dict(component=index, kind=kind, j=cols[0],
                               k=cols[1] if len(cols) == 2 else -1, d=i,
                               delta=c[1:][mask]@c[1:][mask]/pm.VAR,
                               **old._estimate("gain", net),
                               **old._estimate("normalized_gain", len(spec)*net)))
    masks = dict(g_ge3=degree >= 3, g_main=main, g_pair=pair, g_ge3_main=main & (degree >= 3),
                 g_true2_main=main & true_support & (degree == 2),
                 g_true_ge3_main=main & true_support & (degree >= 3),
                 g_true2_pair=pair & (degree == 2), g_true4_pair=pair & (degree == 4),
                 g_true6_pair=pair & (degree == 6), g_true_ge7_pair=pair & (degree >= 7))
    for key, mask in masks.items():
        out.update(old._estimate(key, g[:, mask].sum(1)))
    for i in range(1, D+1):
        for k, label in ((1, "main"), (2, "pair")):
            if i < k:
                continue
            mask = (degree == i) & (arity == k)
            value = g[:, mask].sum(1)
            out.update(old._estimate(f"g{i}_{label}", value))
            degrees.append(dict(d=i, k=k, n_terms=mask.sum(), delta=c[1:][mask]@c[1:][mask]/pm.VAR,
                                **old._estimate("gain", value)))
    return out, degrees, groups, ranks
