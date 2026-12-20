"""The learner's full dictionary. No simulator, test rows, or projection indices."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


def indices(degree=6, width=20):
    if not 1 <= degree <= 6:
        raise ValueError(degree)
    values = []
    for d in range(1, degree+1):
        values.extend((j, d, -1, 0) for j in range(width))
        for j, k in combinations(range(width), 2):
            values.extend((j, r, k, d-r) for r in range(1, d))
    return np.asarray(values, dtype=np.int64)


def dictionary(x, terms):
    """The free intercept is handled separately. Negative k always has power zero."""
    x = np.asarray(x, dtype=np.float64)
    j, r, k, s = terms.T
    d = int((r+s).max(initial=0))
    leg = np.polynomial.legendre.legvander(x / 2.5, d) * np.sqrt(2*np.arange(d+1)+1)
    return leg[:, j, r] * leg[:, k, s]


def folds(size, seed):
    out = np.empty(size, dtype=int)
    out[np.random.default_rng(seed + 3000000).permutation(size)] = np.arange(size) % 5
    return out


@dataclass
class Center:
    mean: np.ndarray
    scale: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, x, y):
        scale = x.std(axis=0)
        if not (np.isfinite(x).all() and np.isfinite(y).all() and len(y) == len(x)):
            raise ValueError("Invalid training data")
        return cls(x.mean(axis=0), np.where(scale > 1e-12, scale, 1.), float(y.mean()))

    def transform(self, x):
        return (x-self.mean)/self.scale

    def invert(self, b):
        beta = b/self.scale[:len(b)]
        return self.intercept-self.mean[:len(b)]@beta, beta


def groups(terms, pip, events=None):
    """Diagonal = at least one selected term containing j. Off diagonal = exact pair."""
    if pip is None:
        return None
    j, _, k, _ = terms.T
    result = np.zeros((20, 20))
    def union(ix):
        if events is None:
            return 1.-(1.-pip[ix]).prod()
        return events[:, ix].any(1).mean()
    for a in range(20):
        result[a, a] = union((j == a) | (k == a))
        for b in range(a+1, 20):
            result[a, b] = union((j == a) & (k == b))
    return result


@dataclass(frozen=True)
class Teacher:
    terms: np.ndarray
    intercept: float
    beta: np.ndarray
    pip: np.ndarray | None = None
    group_pip: np.ndarray | None = None

    def __post_init__(self):
        if len(self.beta) != len(self.terms) or not np.isfinite(self.beta).all() or not np.isfinite(self.intercept):
            raise ValueError("Bad coefficients")
        for arr in (self.terms, self.beta, self.pip, self.group_pip):
            if arr is not None:
                arr.setflags(write=False)

    @property
    def constant(self):
        return not np.any(self.beta)

    @property
    def energy(self):
        j, _, k, _ = self.terms.T
        out = np.zeros((20, 20))
        np.add.at(out, (j, np.where(k < 0, j, k)), self.beta**2)
        return out

    def __call__(self, x):
        idx = self.beta != 0
        pred = np.full(len(x), float(self.intercept))
        if idx.any():
            t, b = self.terms[idx], self.beta[idx]
            for start in range(0, len(x), 2048):
                sl = slice(start, start + 2048)
                pred[sl] += dictionary(x[sl], t) @ b
        return pred

    @classmethod
    def load(cls, archive):
        return cls(archive["terms"], float(archive["intercept"]), archive["beta"],
                   archive.get("pip"), archive.get("group_pip"))
