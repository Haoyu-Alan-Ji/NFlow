"""Nested matched designs. Truth and permutation stay outside all learning APIs."""
from math import sqrt

import numpy as np

from ..hidden_layers.starts import extend
from ..small_n import design as small

SHAPES = ("linear", "square", "sine", "product", "sin_product", "mixed")
MIXED = ("linear", "linear", "square", "square", "sine", "sine", "product", "sin_product")


def components(data):
    """Return (kind, original column indices) in physical component order.

    In the mixed archive singletons pad their second column with -1. Strip
    padding here so it never indexes the last input in evaluation or Oracle.
    """
    shape = str(data["shape"])
    groups = data["groups"]
    kinds = MIXED if shape == "mixed" else (shape,)*len(groups)
    return tuple((kind, tuple(int(i) for i in row if i >= 0))
                 for kind, row in zip(kinds, groups, strict=True))


def values(spec, x):
    return np.column_stack([small.truth(kind, *(x[:, j] for j in cols))
                            for kind, cols in spec])/sqrt(len(spec))


def generate(shape, seed, n):
    if n not in (100, 2000) or shape not in SHAPES:
        raise ValueError((shape, seed, n))
    # Reuse the exact old RNG streams, row order and floating-point convention.
    base = small.generate("A2", "linear" if shape == "mixed" else shape, seed)
    data = base if n == 100 else extend(base, seed)
    if shape == "mixed":
        active = data["permutation"][:10]
        groups = np.full((8, 2), -1, dtype=int)
        groups[:6, 0] = active[:6]
        groups[6:] = active[6:].reshape(2, 2)
        mu, var = np.array([small.moments(kind) for kind in MIXED]).T
        data.update(shape=shape, groups=groups, kinds=MIXED, raw_mean=mu, raw_var=var,
                    population_component_var=small.TARGET_SD**2/len(groups))
        parts = values(components(data), data["X"])
        signal = parts.sum(1).astype(np.float32)
        data.update(parts=parts, signal=signal, y=(signal+data["noise"]).astype(np.float32),
                    signal_var=signal.var(dtype=float), component_var=parts.var(axis=0))
    return {k: np.asarray(v) for k, v in data.items()}
