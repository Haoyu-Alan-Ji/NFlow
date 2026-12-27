"""One paired eight-scenario dataset per data seed. No fit or selection code."""
from itertools import combinations_with_replacement
import math

import numpy as np
from scipy.special import ndtr, roots_hermitenorm

from .. import design
from .protocol import SCENARIOS, SMOOTH

V = 2.5**2 / 3
SINES = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (0, 2))
PRODUCTS = ((0, 1), (2, 3))
LAGS = (1, 2, 5, 10, 20)


def seed_map(data_seed):
    s = int(data_seed)
    return dict(base=s, split=s+123456, a=s+90000000, append=s+100000000,
                append_a=s+110000000, copula=s+120000000, copula_a=s+130000000)


def _raw(u, omega):
    # u contains the ten variables in role order, irrespective of physical column.
    return (sum(np.sin(omega*(u[:, i]+u[:, j])) for i, j in SINES)
            + sum(u[:, i]*u[:, j] for i, j in PRODUCTS)/(2*V))


def _copula(rho, columns):
    c = rho**np.abs(np.subtract.outer(columns, columns))
    sigma = 2*np.sin((np.pi/6)*c)
    np.fill_diagonal(sigma, 1.)
    lower = np.linalg.cholesky(sigma)
    errors = dict(cholesky_max_abs=float(np.abs(lower@lower.T-sigma).max()),
                  pearson_max_abs=float(np.abs((6/np.pi)*np.arcsin(sigma/2)-c).max()))
    if max(errors.values()) > 1e-13:
        raise ValueError('Gaussian copula calibration failed')
    return lower, errors


def _second_moment(rho, support, orders):
    """E[g²] by Gauss-Hermite rules on the distinct coordinates of each term pair.

    Sine × product integrates to zero by central symmetry. Terms with four
    distinct coordinates contain no squared sine and converge at lower order.
    Cache translations of identical pairs on the stationary column grid.
    """
    cache = {}
    total = 0.
    for terms in (SINES, PRODUCTS):
        for left, right in combinations_with_replacement(terms, 2):
            cols = np.array([support[i] for i in left+right])
            cols -= cols.min()
            key = (terms is SINES, *cols)
            if key not in cache:
                unique, (i, j, k, l) = np.unique(cols, return_inverse=True)
                dim = len(unique)
                lower, _ = _copula(rho, unique)
                z, w = roots_hermitenorm(orders[dim-2])
                # Negligible weights outside ±9 SD, safely below float64 precision.
                keep = np.abs(z) <= 9
                nodes = np.ix_(*([z[keep]]*dim))
                mass = math.prod(np.ix_(*([w[keep]/math.sqrt(2*math.pi)]*dim)))
                x = [5*ndtr(sum(a*n for a, n in zip(row[:h+1], nodes)))-2.5
                     for h, row in enumerate(lower)]
                if terms is SINES:
                    pair = np.sin(x[i]+x[j])*np.sin(x[k]+x[l])
                else:
                    pair = x[i]*x[j]*x[k]*x[l]/(2*V)**2
                cache[key] = float(np.sum(mass*pair))
            total += (1 if left == right else 2)*cache[key]
    return total


def _verification(spec, center, scale, lower, seed):
    """Independent iid draws. Average empirical Pearson r over all pairs per lag."""
    rng = np.random.default_rng(seed)
    rows, p = 65536, spec['p']
    sx, xx = np.zeros(p), np.zeros((p, p))
    signals = []
    for _ in range(rows//2048):
        x = (rng.uniform(-2.5, 2.5, (2048, p)) if lower is None else
             5*ndtr(rng.standard_normal((2048, p))@lower.T)-2.5)
        sx += x.sum(axis=0)
        xx += x.T@x
        signals.append((_raw(x[:, spec['support']], spec['omega'])-center)*scale)
    f = np.concatenate(signals)
    cov = xx/rows - np.outer(sx/rows, sx/rows)
    sd = np.sqrt(cov.diagonal())
    corr = cov/np.outer(sd, sd)
    lags = {str(lag): float(corr.diagonal(lag).mean()) for lag in LAGS}
    if (abs(f.mean()) > .04 or abs(f.var()-2.25) > .08 or abs(sx.mean()/rows) > .01
            or abs(cov.diagonal().mean()-V) > .02
            or any(abs(lags[str(h)]-spec['rho']**h) > .01 for h in LAGS)):
        raise ValueError('Independent population check failed')
    return dict(seed=seed, rows=rows, p=p, mean_x=float(sx.mean()/rows),
                mean_column_variance=float(cov.diagonal().mean()), pearson=lags,
                mean_f=float(f.mean()), variance_f=float(f.var()))


def calibrate():
    """Freeze once before formal data generation. No empirical rescaling."""
    low, high = (112, 112, 48), (160, 160, 72)
    records = {}
    for n, (name, spec) in enumerate(SCENARIOS.items(), 1):
        rho, omega, support = (spec[k] for k in ('rho', 'omega', 'support'))
        if spec['p'] > 200:
            # No extra active variables. Use exactly the Smooth function and check.
            records[name] = dict(records[SMOOTH], **spec)
            continue
        extra = {}
        lower = None
        if rho:
            lower, checks = _copula(rho, np.arange(spec['p']))
            center = sum(rho**abs(support[i]-support[j]) for i, j in PRODUCTS)/2
            coarse = _second_moment(rho, support, low)-center**2
            variance = _second_moment(rho, support, high)-center**2
            delta = abs(variance-coarse)
            if delta > 1e-8 or center != rho**20:
                raise ValueError('Check active columns or quadrature convergence')
            extra = dict(**checks, variance_low=coarse, variance_delta=delta)
        else:
            a = 2.5*omega
            b, c = math.sin(a)/a, math.sin(2*a)/(2*a)
            center, variance = 0., 3*(1-c*c)+.5+2*b*b*(1-c)
        scale = 1.5/math.sqrt(variance)
        if not rho and abs(scale-{1: .7987937314, 2: .7940303203}[omega]) > 1e-10:
            raise ValueError('Unexpected independent signal scale')
        check = _verification(spec, center, scale, lower, 140000000+n)
        records[name] = dict(**spec, **extra, center=center, variance=variance,
                             scale=scale, verification=check)
    return dict(scenarios=records, orders_low=low, orders_high=high,
                method='Independent analytic; correlated analytic center, E[g^2] by '
                       'tensor Gauss-Hermite after Cholesky (orders for 2,3,4 distinct '
                       'variables; omit |z|>9); Gaussian copula targets Pearson on X.',
                verification='Independent PCG64 samples, per-lag mean Pearson over '
                             'column pairs. High-p uses the identical Smooth signal check.',
                streams='CPU Torch design.generate for X and noise, NumPy PCG64 split, '
                        'float32 uniform append and float64 Gaussian innovations.')


def _extend(x, seed):
    # One draw per source, then slice the common prefix for each requested p.
    extra = np.random.default_rng(seed).random((len(x), 4000-x.shape[1]), dtype=np.float32)
    extra *= 5
    extra -= 2.5
    return np.concatenate((x, extra), axis=1)


def _signal(x, spec):
    u = x[:, spec['support']].astype(np.float64)
    return ((_raw(u, spec['omega'])-spec['center'])*spec['scale']).astype(np.float32)


def generate_group(data_seed, calibration):
    """Return train, A, and B arrays. Only the scoring stage sees B truth."""
    seeds = seed_map(data_seed)
    base = design.generate(seeds['base'], 'sine')
    val = design.generate(seeds['a'], 'sine')
    tr, te = (base[k].astype(np.int64) for k in ('train_idx', 'test_idx'))
    if not np.array_equal(np.r_[tr, te], np.random.default_rng(seeds['split']).permutation(5000)):
        raise ValueError('Unexpected split')
    wide = _extend(base['X'], seeds['append'])
    wide_a = _extend(val['X'][:1000], seeds['append_a'])
    z = np.random.default_rng(seeds['copula']).standard_normal((5000, 200))
    za = np.random.default_rng(seeds['copula_a']).standard_normal((1000, 200))
    out = {}
    for name, spec in SCENARIOS.items():
        p, rho = spec['p'], spec['rho']
        frozen = calibration['scenarios'][name]
        if (any(frozen[k] != v for k, v in spec.items()) or frozen['center'] != rho**20
                or not math.isclose(frozen['scale']**2*frozen['variance'], 2.25, rel_tol=1e-13)):
            raise ValueError('Inconsistent frozen calibration for '+name)
        if rho:
            lower, _ = _copula(rho, np.arange(p))
            x, xa = ((5*ndtr(e@lower.T)-2.5).astype(np.float32) for e in (z, za))
        else:
            x, xa = wide[:, :p], wide_a[:, :p]
        if not rho and spec['omega'] == 1:
            if not math.isclose(frozen['scale'], base['signal_scale'], rel_tol=1e-14):
                raise ValueError('Smooth scale drift')
            f, y, ya = base['signal'], base['y'], val['y'][:1000]
        else:
            f = _signal(x, frozen)
            y = f+base['noise']
            ya = _signal(xa, frozen)+val['noise'][:1000]
        out[name] = dict(x=x[tr], y=y[tr], xa=np.ascontiguousarray(xa), ya=ya,
                         xb=x[te], b=f[te], train_idx=tr, test_idx=te)
    _check_group(out)
    return out


def _check_group(out):
    previous = ref = out[SMOOTH]
    for name, spec in SCENARIOS.items():
        d, p = out[name], spec['p']
        expected = dict(x=(4000, p), y=(4000,), xa=(1000, p), ya=(1000,), xb=(1000, p), b=(1000,))
        if any(d[k].dtype != np.float32 or d[k].shape != shape or not np.isfinite(d[k]).all()
               for k, shape in expected.items()):
            raise ValueError('Invalid arrays for '+name)
        if any(not np.array_equal(d[k], ref[k]) for k in ('train_idx', 'test_idx')):
            raise ValueError('Unpaired split')
        if not spec['rho']:
            width = previous['x'].shape[1]
            if any(not np.array_equal(d[k][:, :width], previous[k]) for k in ('x', 'xa', 'xb')):
                raise ValueError('Independent X prefix mismatch')
            if p > 200 and any(not np.array_equal(d[k], ref[k]) for k in ('y', 'ya', 'b')):
                raise ValueError('High-dimensional truth or response drift')
            previous = d
