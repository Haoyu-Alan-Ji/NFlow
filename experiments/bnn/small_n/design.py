"""Matched small-sample designs. Only the simulator and evaluation see groups."""
from functools import lru_cache
from math import sqrt

import numpy as np

from ..design import HALF_WIDTH, ORDER, TARGET_SD
from ..nonlinear.shapes import nodes


N, N_TRAIN = 125, 100
PAIRED = ("product", "sin_product", "cos_product")
A2 = ("linear", "square", "sine", "cosine", "product", "sin_product")
SHAPES = {
    "A1": ("linear", "square", "cubic", "poly", "relu", "sine", "cosine", *PAIRED),
    "A2": A2,
    "A3": ("square", "sine", "product", "sin_product"),
    "B": A2,
}


def seeds(seed):
    return dict(x_seed=seed, column_seed=seed + 10000, noise_seed=seed + 20000,
                split_seed=seed + 30000, extra_seed=seed + 40000)


def _raw(shape, x, z=None):
    if shape == "linear":
        return x
    if shape == "square":
        return x**2
    if shape == "cubic":
        return x**3
    if shape == "poly":
        return x**3 - 3*x
    if shape == "relu":
        return np.maximum(x, 0.)
    if shape == "sine":
        return np.sin(x)
    if shape == "cosine":
        return np.cos(x)
    if shape == "product":
        return x*z
    if shape == "sin_product":
        return np.sin(x*z)
    if shape == "cos_product":
        return np.cos(x*z)
    raise ValueError(shape)


@lru_cache(None)
def moments(shape):
    """Raw population mean and variance, with the GL rule split at zero."""
    x, w = nodes(ORDER)
    if shape in PAIRED:
        g, w = _raw(shape, x[:, None], x), np.outer(w, w)
    else:
        g = _raw(shape, x)
    mean = np.sum(w*g)
    return mean, np.sum(w*(g-mean)**2)


def truth(shape, x, z=None):
    """One component at A1 scale, also used for the function plots."""
    mean, var = moments(shape)
    if (shape in PAIRED) != (z is not None):
        raise ValueError(f"Wrong number of inputs for {shape}")
    g = _raw(shape, np.asarray(x, float), None if z is None else np.asarray(z, float))
    return TARGET_SD * (g-mean) / sqrt(var)


def _columns(seed, p):
    return np.random.default_rng(seed).uniform(-HALF_WIDTH, HALF_WIDTH, (N, p)).astype(np.float32)


def generate(stage, shape, seed):
    """Return arrays in original row order, using zero-based indices throughout."""
    if shape not in SHAPES[stage]:
        raise ValueError(f"{shape} is outside the design for {stage}")
    streams = seeds(seed)
    if stage == "A3":
        data = generate("A2", shape, seed)
        data["X"] = np.column_stack((data["X"], _columns(streams["extra_seed"], 30)))
        data["permutation"] = np.r_[data["permutation"], np.arange(20, 50)]
        data["stage"] = np.asarray(stage)
        return data

    p = 6 if stage == "A1" else 20
    X = _columns(streams["x_seed"], 20)[:, :p].copy()
    permutation = np.random.default_rng(streams["column_seed"]).permutation(p)
    arity = 2 if shape in PAIRED else 1
    active = permutation[:arity if stage == "A1" else 10].copy()
    groups = active.reshape(-1, arity)
    k = len(groups)
    parts = truth(shape, *(X[:, indices] for indices in groups.T)) / sqrt(k)
    signal = parts.sum(axis=1).astype(np.float32)
    noise = np.random.default_rng(streams["noise_seed"]).normal(size=N)
    y = (signal + noise).astype(np.float32)
    rows = np.random.default_rng(streams["split_seed"]).permutation(N)
    mu, var = moments(shape)
    data = dict(stage=stage, shape=shape, seed=seed, **streams, X=X, signal=signal,
                y=y, noise=noise, train=rows[:N_TRAIN], test=rows[N_TRAIN:],
                permutation=permutation, active=active, groups=groups, parts=parts,
                quadrature_per_half=ORDER, raw_mean=mu, raw_var=var,
                population_var=TARGET_SD**2, population_component_var=TARGET_SD**2/k,
                component_var=parts.var(axis=0), signal_var=signal.var(dtype=float))
    return {name: np.asarray(value) for name, value in data.items()}
