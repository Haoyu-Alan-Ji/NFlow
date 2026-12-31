"""Post-lock net recovery in known degree-three and degree-five directions of smooth w=1."""
from collections import defaultdict
from functools import lru_cache
from math import sqrt

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from ..multistart550.datasets import SINES, PRODUCTS

SCALE = 1.5/sqrt(3.526250997596287)
SIGNAL_VAR = 2.25
# Independently integrated sine shares from results/bnn/persistent_cp/degrees.csv.
REFERENCE = {3: .6177380701791108, 5: .10236074822735283}


def _basis(x):
    return legvander(np.asarray(x, dtype=np.float64)/2.5, 5)*np.sqrt(2*np.arange(6)+1)


def coefficients(order):
    """Merge the degree-d axis terms on coordinates shared by multiple sine pairs."""
    x, w = leggauss(order)
    x *= 2.5
    basis = _basis(x)*w[:, None]/2
    sine = basis.T @ np.sin(x[:, None]+x) @ basis
    product = basis.T @ (.24*np.outer(x, x)) @ basis
    merged = {d: defaultdict(float) for d in REFERENCE}
    for a, b in SINES:
        coefs = SCALE*(sine+product if (a,b) in PRODUCTS else sine)
        for d, values in merged.items():
            for j in range(d+1):
                key = tuple((col,k) for col,k in ((a,j), (b,d-j)) if k)
                values[key] += float(coefs[j,d-j])
    return merged


@lru_cache(None)
def geometry():
    low, high = coefficients(48), coefficients(96)
    directions = {}
    for d, target in REFERENCE.items():
        keys = sorted(high[d])
        coeff = np.array([high[d][k] for k in keys])
        mass = float(coeff@coeff/SIGNAL_VAR)
        if (len(keys) != 10 + 6*(d-1) or sum(len(k)==1 for k in keys) != 10
                or any(abs(low[d][k]-high[d][k])>1e-11 for k in keys)
                or abs(mass-target)>1.e-11):
            raise ValueError('Population Legendre calibration mismatch')
        directions[d] = keys, coeff, mass
    return directions


def matrices(x):
    """Only post-selection B enters here. Rows retain their original order."""
    psi = _basis(x[:, :10])
    return {d: np.column_stack([np.prod([psi[:,col,k] for col,k in key], axis=0) for key in keys])
            for d, (keys, _, _) in geometry().items()}


def cross_square(z):
    n = len(z)
    if n < 2:
        raise ValueError('Two independent B rows required')
    return (np.square(z.sum(axis=0))-np.square(z).sum(axis=0))/(n*(n-1))


def estimate(basis, prediction):
    """U-statistic for a² removes same-row products. No clipping, centering or refitting."""
    for d, (_, coef, mass) in geometry().items():
        X = basis[d]
        record = dict(degree=d, directions=len(coef), s=mass, n_b=len(X), gain=None,
                      relative=None, twice_cross=None, model_square=None)
        if prediction is not None:
            pred = np.asarray(prediction, dtype=np.float64)
            if pred.shape != (len(X),) or not np.isfinite(pred).all():
                raise ValueError('Invalid final prediction in Legendre recovery')
            z = X*pred[:, None]
            cross = float(2*(coef@z.mean(axis=0)))
            model = float(cross_square(z).sum())
            gain = (cross-model)/SIGNAL_VAR
            record.update(gain=gain, relative=gain/mass, twice_cross=cross, model_square=model)
        yield record
