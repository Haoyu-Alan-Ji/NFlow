"""Independent integration of a frozen polynomial or a natural 500-draw BNN.

All input dimensions enter the fixed prediction and squared loss. Projection
coefficients cover 200 univariate terms and 45 interactions per true pair.
Only this scoring layer and the explicit Oracle use population coefficients.
"""
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch
from scipy.stats import qmc, rankdata
from sklearn.metrics import average_precision_score

from ..recovery import projection_math as pm, projection_predict as pp
from .design import components, values
from .geometry import as_indices, evaluation_basis, truth

DEV_SEED = pm.SOBOL_SEED + 2000
FORMAL_SEED = DEV_SEED + 1_000_000
R, POWER, D = pm.SCRAMBLES, pm.POWER[20], pm.MAX_DEGREE
POINTS = 2**POWER
J, K = np.triu_indices(20, 1)


@lru_cache(2)
def _inputs(formal):
    seed = FORMAL_SEED if formal else DEV_SEED
    nets = [qmc.Sobol(d=20, scramble=True, seed=seed+i).random_base2(POWER) for i in range(R)]
    return 2.5*(2*np.concatenate(nets)-1)


@lru_cache(1)
def _grid(formal, device):
    x = _inputs(formal)
    # Keep the quadrature input and Legendre basis double precision. Only
    # network decoding uses float32 as in the archived recovery protocol.
    psi = torch.as_tensor(np.ascontiguousarray(pm.orthonormal(x)[:, :, 1:]), device=device)
    return torch.as_tensor(x, device=device, dtype=torch.float32), psi


@lru_cache(4)
def _signal(spec, formal):
    return values(spec, _inputs(formal)).sum(axis=1).reshape(R, POINTS)


def _project(psi, mu, origin, spec):
    # Subtract mu(0) only for basis elements with known zero expectation.
    delta = (mu-origin).reshape(R, POINTS, 1)
    z = psi.reshape(R, POINTS, 20, D)
    main = torch.bmm(delta.transpose(1, 2), z.flatten(2))[:, 0]
    parts = [mu.reshape(R, POINTS).sum(1, keepdim=True), main]
    # Match recovery.basis_indices: within each pair, powers ordered by
    # first coordinate then second. No full 131072 x 2970 allocation.
    powers = np.arange(1, D+1)
    mask = torch.as_tensor(powers[:, None]+powers <= D, device=psi.device)
    for _, group in spec:
        if len(group) == 2:
            j, k = group
            block = torch.bmm((delta*z[:, :, j]).transpose(1, 2), z[:, :, k])
            parts.append(block[:, mask])
    return (torch.cat(parts, 1)/POINTS).cpu().numpy()


def _poly(teacher, spec, psi, test):
    """Evaluate the posterior mean in original coordinates as a quadratic form."""
    alpha = as_indices(teacher.terms)
    beta = np.asarray(teacher.beta, dtype=float)
    j, r, k, s = np.asarray(teacher.terms, dtype=int).T
    u, v = j*D+r-1, k*D+s-1
    size = 20*D
    main = np.zeros(size)
    pair = np.zeros((size, size))
    single = k == -1
    main[u[single]] = beta[single]
    pair[u[~single], v[~single]] = beta[~single]
    b = float(teacher.intercept)
    mu = psi.flatten(1) @ torch.as_tensor(main, device=psi.device) + b
    if np.any(pair):
        mat = torch.as_tensor(pair, device=psi.device)
        for out, block in zip(mu.split(POINTS), psi.flatten(1).split(POINTS)):
            out.add_(((block @ mat)*block).sum(1))
    control_test = teacher(np.vstack([np.zeros((1, 20)), test]))
    origin = float(control_test[0])
    # An independent exact check is available for every direct polynomial,
    # including the penalty for spurious pairs outside the projection set.
    c = truth(spec)
    exact = (2*sum(c.get(tuple(a), 0.)*v for a, v in zip(alpha, beta))
             - beta@beta - b*b)/pm.VAR
    order_energy = np.zeros((6, 20, 20))
    ids = r+s-1, j, np.where(single, j, k)
    np.add.at(order_energy, ids, beta**2)
    np.testing.assert_allclose(order_energy.sum(0), teacher.energy, atol=1e-12)
    selected = np.full((6, 20, 20), np.nan)
    if teacher.pip is not None:
        selected.fill(0.)
        np.add.at(selected, ids, np.asarray(teacher.pip) > .5)
    gp = np.full((20, 20), np.nan) if teacher.group_pip is None else teacher.group_pip
    aux = dict(pip=np.diag(gp), pair_pip=gp[J, K], polynomial_exact_r2=exact,
               order_energy=order_energy, order_selected=selected)
    return mu, origin, np.asarray(control_test[1:]), aux


def _bnn(xi, x, test):
    dec = pp.decoder(20, x.device)
    draws = torch.as_tensor(xi, dtype=x.dtype, device=x.device)
    if draws.shape != (500, dec.layout.dim):
        raise ValueError("Expected the 500 final joint draws")
    mu, origin = pp.mean_function(x, draws, dec)
    pred = dec(torch.as_tensor(test, dtype=x.dtype, device=x.device), draws).double().mean(0)
    pip = dec.events(draws)["active"].double().mean(0)
    aux = dict(pip=pip[:20].cpu().numpy(), hidden_pip=pip[20:].cpu().numpy(),
               path_density=dec.paths(draws).double().mean().item())
    return mu, origin, pred.cpu().numpy(), aux


@torch.no_grad()
def score(data, *, teacher=None, xi=None, device="cuda", formal=False):
    """NPZ-compatible per-scramble results. Use rows() for publication tables."""
    if (teacher is None) == (xi is None):
        raise ValueError("Supply exactly one frozen predictor")
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    spec = components(data)
    alpha, c = evaluation_basis(spec)
    test = data["test"]
    x, psi = _grid(formal, device)
    f = _signal(spec, formal)
    xt = data["X"][test]
    if teacher is None:
        mu, origin, pred, aux = _bnn(xi, x, xt)
    else:
        mu, origin, pred, aux = _poly(teacher, spec, psi, xt)
    a = _project(psi, mu, origin, spec)
    mse = np.square(mu.cpu().numpy().reshape(R, POINTS) - f).mean(1)
    if not all(np.isfinite(v).all() for v in (a, mse, pred)):
        raise FloatingPointError("Nonfinite integrated prediction")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return dict(alpha=alpha, c=c, a=a, loss=mse, f2=np.square(f).mean(1),
                sobol_seed=FORMAL_SEED if formal else DEV_SEED, points_each=POINTS,
                groups=data["groups"], kinds=np.array([kind for kind, _ in spec]),
                test_pred=pred, test_signal=data["signal"][test], test_y=data["y"][test],
                evaluation_s=perf_counter()-start, **aux)


def _replicates(x):
    return np.r_[x.mean(), (x.sum()-x)/(len(x)-1)]


def _estimate(name, values):
    return {name: values[0], name+"_se": pm.standard_error(values[1:])}


def _selection(target, pip, energy, prefix=""):
    def ap(x):
        return (average_precision_score(target, x)
                if target.any() and np.isfinite(x).all() else np.nan)
    out = dict(ap=ap(pip), energy_ap=ap(energy))
    if np.isfinite(pip).all():
        use = pip > .5
        out.update(tpr=use[target].mean() if target.any() else np.nan,
                   fdp=(use & ~target).sum()/max(1, use.sum()),
                   exact=np.array_equal(target, use), n_selected=use.sum(),
                   all_selected=use.all(), empty=~use.any())
    else:
        out.update(dict.fromkeys(("tpr", "fdp", "exact", "n_selected", "all_selected", "empty"),
                                 np.nan))
    return {prefix+k: v for k, v in out.items()}


def _support(d, spec):
    active = np.zeros(20, bool)
    pairs = np.zeros((20, 20), bool)
    for _, group in spec:
        active[list(group)] = True
        if len(group) == 2:
            pairs[tuple(sorted(group))] = True
    pip, polynomial = d["pip"], "order_energy" in d
    if not polynomial:
        out = _selection(active, pip, np.full(20, np.nan))
        h1, h2 = d["hidden_pip"].reshape(2, 20)
        out.update(h1=h1.sum(), h2=h2.sum(), h1_selected=(h1 > .5).sum(),
                   h2_selected=(h2 > .5).sum(), path_density=float(d["path_density"]))
        return out, []
    # Variable-level strength includes each incident pair once. Also export
    # disjoint component energies for summation without double counting.
    e = d["order_energy"]
    group = e.sum(0)
    strength = group.sum(0)+group.sum(1)-group.diagonal()
    ppip = d["pair_pip"]
    out = _selection(active, pip, strength)
    out.update(_selection(pairs[J, K], ppip, group[J, K], "pair_"))
    ranks = []
    for ii, kk, scores, prob, target in (
            (np.arange(20), np.full(20, -1), strength, pip, active),
            (J, K, group[J, K], ppip, pairs[J, K])):
        pos = rankdata(-scores, method="average")
        ppos = rankdata(-prob, method="average")
        for j, k, s, p, r, pr, true in zip(ii, kk, scores, prob, pos, ppos, target):
            energy = e[:, j, j if k == -1 else k]
            ranks.append(dict(j=j, k=k, active=true, strength=s, strength_rank=r, pip=p,
                              pip_rank=pr, energy=energy.sum(),
                              **{f"e{i+1}": val for i, val in enumerate(energy)}))
    return out, ranks


def rows(d):
    """Return summary, degree, component and rank records from a score archive.

    'd=0' in the component table combines all included degrees of that exact
    support. The intercept and uncovered directions remain in the summary.
    """
    a, c, alpha = d["a"], d["c"], d["alpha"]
    spec = [(str(kind), tuple(i for i in group if i >= 0))
            for kind, group in zip(d["kinds"], d["groups"], strict=True)]
    if len(a) != R or a.shape[1] != len(c) or len(c) != len(alpha)+1:
        raise ValueError("Mismatched projection archive")
    gains = np.stack([pm.statistics(a, c)] +
                     [pm.statistics(np.delete(a, i, 0), c) for i in range(R)])
    loss = _replicates(d["loss"])
    r2 = 1-loss/pm.VAR
    controlled = r2+(_replicates(d["f2"])-pm.VAR)/pm.VAR
    pred = d["test_pred"]
    test = d["test_signal"].astype(float)
    mse = np.square(pred-test).mean()
    out = dict(test_mse=mse, test_r2=1-mse/test.var(),
               test_y_mse=np.square(pred-d["test_y"]).mean(),
               evaluation_s=float(d["evaluation_s"]), intercept=a[:, 0].mean(),
               scrambles=R, points_each=int(d["points_each"]), sobol_seed=int(d["sobol_seed"]),
               polynomial_exact_r2=float(d.get("polynomial_exact_r2", np.nan)))
    covered = gains[:, 1:].sum(1)
    for key, v in dict(population_r2=r2, population_mse=loss, population_r2_cv=controlled,
                       constant_gain=gains[:, 0], covered_gain=covered,
                       remainder_gain=r2-covered-gains[:, 0]).items():
        out.update(_estimate(key, v))
    support, ranks = _support(d, spec)
    out.update(support)
    g = gains[:, 1:]
    degree = alpha.sum(1)
    arity = np.count_nonzero(alpha, axis=1)
    for key, mask in dict(g_ge3=degree >= 3, g_main=arity == 1, g_pair=arity == 2,
                          g_ge3_main=(degree >= 3) & (arity == 1)).items():
        out.update(_estimate(key, g[:, mask].sum(1)))
    degrees, groups = [], []
    energy = d.get("order_energy")
    count = d.get("order_selected")
    for i in range(1, D+1):
        for k, label in ((1, "main"), (2, "pair")):
            if i < k:
                continue
            mask = (degree == i) & (arity == k)
            value = g[:, mask].sum(1)
            out.update(_estimate(f"g{i}_{label}", value))
            row = dict(d=i, k=k, n_terms=mask.sum(), delta=c[1:][mask]@c[1:][mask]/pm.VAR,
                       **_estimate("gain", value))
            if energy is not None and i <= 6:
                coords = np.diag_indices(20) if k == 1 else (J, K)
                row.update(fit_energy=energy[i-1][coords].sum(),
                           hard_terms=count[i-1][coords].sum())
            degrees.append(row)
    for index, (kind, cols) in enumerate(spec, 1):
        target = np.zeros(20, bool)
        target[list(cols)] = True
        selected = np.all((alpha > 0) == target, axis=1)
        for i in (0, *range(len(cols), D+1)):
            mask = selected if i == 0 else selected & (degree == i)
            groups.append(dict(component=index, kind=kind, j=cols[0],
                               k=cols[1] if len(cols) == 2 else -1, d=i,
                               delta=c[1:][mask]@c[1:][mask]/pm.VAR,
                               **_estimate("gain", g[:, mask].sum(1))))
    return out, degrees, groups, ranks
