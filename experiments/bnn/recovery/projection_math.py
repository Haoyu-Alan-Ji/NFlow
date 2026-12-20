"""Population Legendre geometry and unbiased cross-scramble gain estimates.

Only the simulation/evaluation code sees the true coordinate groups. All
nonconstant indices are in physical input-column order, never sorted by PIP.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from ..small_n import design

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/bnn/recovery"
VAR = design.TARGET_SD**2
MAX_DEGREE = 10
SCRAMBLES = 8
SOBOL_SEED = 381120
POWER = {6: 16, 20: 14}


def write_frame(name, frame):
    RESULTS.mkdir(parents=True, exist_ok=True)
    dest = RESULTS / f"projection_{name}.csv"
    tmp = dest.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, float_format="%.12g", lineterminator="\n")
    tmp.replace(dest)
    print(dest.relative_to(ROOT), len(frame), flush=True)


def orthonormal(x):
    """Psi_j for one coordinate in [-2.5,2.5], constant included."""
    return (np.polynomial.legendre.legvander(np.asarray(x)/design.HALF_WIDTH, MAX_DEGREE)
            * np.sqrt(2*np.arange(MAX_DEGREE+1)+1))


@lru_cache(None)
def component(shape, order):
    """Integrate 1D or 2D true components. Split both axes at zero, including ReLU."""
    x, w = design.nodes(order)
    b = orthonormal(x)*w[:, None]
    if shape not in design.PAIRED:
        return b.T @ design.truth(shape, x)
    return b.T @ design.truth(shape, x[:, None], x[None, :]) @ b


def truth_map(shape, p, groups, order):
    """Combine duplicate multi-indices before computing any energies."""
    c = defaultdict(float)
    local = component(shape, order) / sqrt(len(groups))
    for group in groups:
        if len(group) != local.ndim:
            raise ValueError("Group arity does not match DGP")
        for powers in np.ndindex(local.shape):
            if sum(powers) <= MAX_DEGREE:
                a = np.zeros(p, dtype=int)
                a[group] = powers
                c[tuple(a)] += float(local[powers])
    return c


def basis_indices(p, groups):
    """A1 all nonzero six-dimensional indices; A2 all main and true within-pair terms."""
    terms = []
    if p == 6:
        # Stars and bars for each total degree, in input-column order.
        for d in range(1, MAX_DEGREE+1):
            for cuts in combinations(range(1, p+d), p-1):
                terms.append(np.diff((0, *cuts, p+d))-1)
    else:
        for i in range(p):
            for j in range(1, MAX_DEGREE+1):
                a = np.zeros(p, dtype=int)
                a[i] = j
                terms.append(a)
        for group in groups:
            if len(group) == 2:
                for i in range(1, MAX_DEGREE):
                    for j in range(1, MAX_DEGREE+1-i):
                        a = np.zeros(p, dtype=int)
                        a[group] = (i, j)
                        terms.append(a)
    return np.array(terms, dtype=np.int16)


def target(shape, groups, x):
    values = design.truth(shape, *(x[:, indices] for indices in groups.T))
    return values.sum(1)/sqrt(len(groups))


def truth_geometry():
    rows = []
    reference = {"linear": {1: 1.}, "square": {2: 1.}, "product": {2: 1.},
                 "sine": {1: .8721, 3: .9990},
                 "sin_product": {2: .0282, 4: .7089, 6: .9395, 8: .9926}}
    for study in ("A1", "A2"):
        for shape in design.SHAPES[study]:
            # The energy is invariant to permutation. Check all archived seeds' mappings.
            prev = None
            for seed in (811, 812, 813):
                data = design.generate(study, shape, seed)
                p, groups = data["X"].shape[1], data["groups"]
                small = truth_map(shape, p, groups, 48)
                full = truth_map(shape, p, groups, 96)
                diff = max(abs(full[a]-small[a]) for a in full)
                assert diff < 1e-11 and abs(full[(0,)*p]) < 1e-11
                tab = np.zeros((MAX_DEGREE+1, 3))
                for alpha, c in full.items():
                    d = sum(alpha)
                    if d:
                        tab[d, np.count_nonzero(alpha)] += c*c/VAR
                    if shape == "sin_product" and abs(c) > 1e-11:
                        assert np.count_nonzero(alpha) == 2 and all(i % 2 for i in alpha if i)
                if prev is not None:
                    np.testing.assert_allclose(prev, tab, rtol=0, atol=2e-14)
                prev = tab
            cum = np.cumsum(tab.sum(1))
            for d in range(1, MAX_DEGREE+1):
                ref = reference.get(shape, {}).get(d, np.nan)
                if np.isfinite(ref):
                    assert abs(cum[d]-ref) < 5.1e-5
                rows.append(dict(study=study, shape=shape, d=d, p=p, components=len(groups),
                                 main=tab[d, 1], interaction=tab[d, 2], delta=tab[d].sum(),
                                 cumulative=cum[d], residual=1-cum[d],
                                 main_to_d=tab[:d+1, 1].sum(), interaction_to_d=tab[:d+1, 2].sum(),
                                 reference=ref, difference=cum[d]-ref,
                                 gl48_vs_96_max_abs=diff, F=VAR))
    return pd.DataFrame(rows)


def sobol(p, r, power=None):
    """Matched, independently scrambled Sobol sets, independent of all fit RNGs."""
    seed = SOBOL_SEED + 100*p + r
    z = qmc.Sobol(d=p, scramble=True, seed=seed).random_base2(POWER[p] if power is None else power)
    return design.HALF_WIDTH*(2*z-1)


def products(x, alpha, chunk=128):
    """Reference basis evaluation for validation."""
    x = np.asarray(x)
    table = orthonormal(x)
    out = np.empty((len(x), len(alpha)))
    for begin in range(0, len(alpha), chunk):
        a = alpha[begin:begin+chunk]
        block = out[:, begin:begin+len(a)]
        block.fill(1.)
        for j in np.where(a.any(0))[0]:
            use = np.where(a[:, j] > 0)[0]
            block[:, use] *= table[:, j, a[use, j]]
    return out


def cross_square(estimates):
    """Mean over independent distinct pairs. First axis indexes scrambles."""
    r = len(estimates)
    if r < 2:
        raise ValueError("Need two independent scrambles")
    return (estimates.sum(0)**2 - np.square(estimates).sum(0))/(r*(r-1))


def standard_error(leave_one_out):
    return leave_one_out.std(axis=0, ddof=0)*sqrt(len(leave_one_out)-1)


def statistics(estimates, c):
    """Per-index reduction in true MSE relative to E[f*], including constant."""
    gains = (2*estimates.mean(0)*c - cross_square(estimates))/VAR
    gains[0] -= c[0]**2/VAR
    return gains


def truth_table():
    frame = truth_geometry()
    write_frame("truth", frame)
    print(frame[frame.reference.notna() & (frame.study == "A1")].to_string(index=False))
    print("Largest quadrature difference", frame.gl48_vs_96_max_abs.max())
