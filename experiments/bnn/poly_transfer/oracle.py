"""Restricted development controls. Never imported by blind fitting code."""
import numpy as np

from .design import components
from .geometry import as_indices, truth


def restrict(data, terms):
    """All powers on true groups, including both mains for each true pair."""
    spec = components(data)
    valid = {tuple(sorted(group)) for _, group in spec}
    valid.update((i,) for _, group in spec for i in group)
    return np.array([tuple(np.flatnonzero(a)) in valid for a in as_indices(terms)], dtype=bool)


def coefficients(data, terms):
    """Original-coordinate projection from population quadrature, never training y."""
    spec = components(data)
    alpha = as_indices(terms)
    full, check = truth(spec), truth(spec, 48)
    if max(abs(v-check[a]) for a, v in full.items()) > 1e-11 or abs(full[(0,)*20]) > 1e-11:
        raise ArithmeticError("Oracle quadrature or centering failed")
    beta = np.array([full.get(tuple(a), 0.) for a in alpha])
    beta[np.abs(beta) < 1e-13] = 0.
    return 0., beta
