"""Population geometry for scoring and the explicit Oracle only."""
from functools import lru_cache
from math import sqrt

import numpy as np

from ..recovery import projection_math as pm


@lru_cache(None)
def truth(spec, order=96):
    """Aggregate components in physical input order, checking all shared terms."""
    result = {}
    for kind, group in spec:
        local = pm.truth_map(kind, 20, [list(group)], order)
        for alpha, c in local.items():
            result[alpha] = result.get(alpha, 0.) + c/sqrt(len(spec))
    return result


@lru_cache(None)
def evaluation_basis(spec):
    """Intercept, all univariate terms, then interactions within true pairs."""
    alpha = pm.basis_indices(20, [list(group) for _, group in spec])
    full, check = truth(spec), truth(spec, 48)
    if max(abs(v-check[a]) for a, v in full.items()) > 1e-11:
        raise ArithmeticError("Inconsistent component quadrature")
    c = np.array([full[(0,)*20], *(full.get(tuple(a), 0.) for a in alpha)])
    if abs(c[0]) > 1e-11:
        raise ArithmeticError("Unexpected nonzero signal mean")
    c[np.abs(c) < 1e-13] = 0.
    return alpha, c


def as_indices(terms):
    """Map a candidate dictionary, with physical columns j<k, to multi-indices."""
    j, r, k, s = np.asarray(terms, dtype=int).T
    single = (k == -1) & (s == 0)
    pair = (j < k) & (k < 20) & (s > 0)
    if not np.all((j >= 0) & (j < 20) & (r > 0) & (single | pair) & (r+s <= 6)):
        raise ValueError("Illegal polynomial index")
    alpha = np.zeros((len(j), 20), dtype=np.int16)
    rows = np.arange(len(j))
    alpha[rows, j] = r
    alpha[rows[pair], k[pair]] = s[pair]
    return alpha
