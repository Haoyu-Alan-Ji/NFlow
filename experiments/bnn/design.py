"""Paired variance allocation study. Only the simulated truth uses all n rows."""
import math
from numbers import Real

import numpy as np
import torch


N, P, ACTIVE = 5000, 200, 10
HALF_WIDTH, TARGET_SD = 2.5, 1.5
LEVELS = (0., .25, .5, .75, 1.)
ORDER = 96


def _terms(products):
    a, b, c, d, e = products
    return np.stack((a + np.sin(a), b + np.cos(b), np.sin(c)**2,
                     np.cos(d)**2, np.sin(e)), axis=-1)


def moments(order=ORDER):
    """Tensor-product Gauss–Legendre expectations under two iid uniforms."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = HALF_WIDTH * nodes
    product = np.outer(x, x).ravel()
    mass = np.outer(weights, weights).reshape(-1, 1) / 4
    h = _terms([product] * 5)
    mu = (mass * h).sum(axis=0)
    return mu, (mass * (h - mu)**2).sum(axis=0)


MU, V = moments()
BASE_SHARES = V / V.sum()


def _paired(seed, t):
    if t == "swap":
        shares = BASE_SHARES[[2, 3, 0, 1, 4]]
    elif isinstance(t, Real) and not isinstance(t, bool) and 0 <= t <= 1:
        shares = (1 - t) / 5 + t * BASE_SHARES
    else:
        raise ValueError("expected a variance concentration in [0, 1], 'swap' or 'sine'")

    rng = np.random.default_rng(seed)
    X = rng.uniform(-HALF_WIDTH, HALF_WIDTH, (N, P)).astype(np.float32)
    x = X[:, :ACTIVE].astype(np.float64)
    h = _terms((x[:, ::2] * x[:, 1::2]).T)
    parts = np.sqrt(shares) * ((h - MU) / np.sqrt(V))
    g = parts.sum(axis=1)
    center, sd = g.mean(), g.std(ddof=0)
    signal = (TARGET_SD * (g - center) / sd).astype(np.float32)
    noise = np.random.default_rng(seed + 777777).normal(size=N)
    y = (signal.astype(np.float64) + noise).astype(np.float32)

    # Omitted centered terms have population mean zero. Keep the full signal's
    # shift and scale even when only the first two pairs are retained.
    oracle = TARGET_SD * (parts[:, :2].sum(axis=1) - center) / sd
    cov = np.cov(parts, rowvar=False, ddof=0)
    var_g = cov.diagonal().copy()
    cross_g = 2 * np.triu(cov, k=1).sum()
    scale = TARGET_SD / sd
    return dict(X=X, y=y, signal=signal, noise=noise, oracle=oracle,
                mu=MU.copy(), v=V.copy(), shares=shares, g=g, g_mean=center, g_sd=sd,
                signal_scale=scale, component_var_g=var_g, cov_term_g=cross_g,
                component_var=var_g * scale**2, cov_term=cross_g * scale**2)


def _sine(seed):
    """Numerical reference only. The sine design used a CPU Torch stream."""
    a = HALF_WIDTH
    phi1, phi2 = math.sin(a) / a, math.sin(2 * a) / (2 * a)
    var_sin = 0.5 * (1 - phi2**2)
    cov_shared = 0.5 * phi1**2 * (1 - phi2)
    scale = TARGET_SD / math.sqrt(6 * var_sin + 0.5 + 4 * cov_shared)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    X = -a + (2 * a) * torch.rand(N, P, generator=rng, device="cpu", dtype=torch.float32)
    raw = sum(torch.sin(X[:, i] + X[:, i + 1]) for i in range(0, ACTIVE, 2))
    raw += torch.sin(X[:, 0] + X[:, 2])
    for i in (0, 2):
        raw += 0.5 * ((X[:, i] * X[:, i + 1]) / (a**2 / 3))
    signal = scale * raw
    noise = torch.randn(N, generator=rng, device="cpu", dtype=torch.float32)
    return dict(X=X.numpy(), y=(signal + noise).numpy(), signal=signal.numpy(),
                noise=noise.numpy(), signal_scale=scale)


def generate(seed: int, t: float | str):
    """Return NumPy arrays in original row order, with a separate split stream."""
    data = _sine(seed) if t == "sine" else _paired(seed, t)
    perm = np.random.default_rng(seed + 123456).permutation(N)
    cut = int(0.8 * N)
    data.update(feature_true=(np.arange(P) < ACTIVE).astype(np.float32),
                train_idx=perm[:cut], test_idx=perm[cut:])
    return data
