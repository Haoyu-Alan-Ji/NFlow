"""Five exchangeable odd interactions with fixed population normalization."""
import math
from numbers import Real

import numpy as np

from ..design import ACTIVE, HALF_WIDTH, N, ORDER, P, TARGET_SD


MAIN = ("product", "product_sine", "sine")
EXTRA = (.75, .5, .25, 0.)
PAIRS = ACTIVE // 2
SCALE = TARGET_SD / math.sqrt(PAIRS)
SIGMA_T = HALF_WIDTH**2 / 3


def quadrature(order=ORDER):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = HALF_WIDTH * nodes
    return np.outer(x, x).ravel(), np.outer(weights, weights).ravel() / 4


def moments(order=ORDER):
    t, mass = quadrature(order)
    s = np.sin(t)
    b = float(np.sum(mass * t * s) / np.sum(mass * t**2))
    d = math.sqrt(np.sum(mass * (s - b*t)**2))
    return b, d


B, D_SD = moments()
SINE_SD = math.hypot(B * SIGMA_T, D_SD)
SINE_ALPHA = B**2 * SIGMA_T**2 / (B**2 * SIGMA_T**2 + D_SD**2)


def basis(t):
    return t / SIGMA_T, (np.sin(t) - B*t) / D_SD


def _number(x, name):
    if not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x) or x < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(x)


def _weights(gamma):
    # Scale the two raw coefficients together to avoid overflow for large gamma.
    gamma = _number(gamma, "gamma")
    scale = max(1., gamma)
    return 1 / scale, gamma / scale


def alpha_from_gamma(gamma):
    a, c = _weights(gamma)
    linear = SIGMA_T**2 * (a + B*c)**2
    return linear / (linear + c**2 * D_SD**2)


ALPHAS = dict(product=1., product_sine=alpha_from_gamma(1.), sine=SINE_ALPHA)


def spec(condition=None, *, gamma=None):
    """Exact aliases share the same fit. Never round alpha for cache identity."""
    if gamma is not None:
        if condition is not None:
            raise ValueError("Pass a condition or gamma, not both")
        gamma = _number(gamma, "gamma")
        name = {0.: "product", 1.: "product_sine"}.get(gamma, f"gamma_{gamma!r}")
        alpha = alpha_from_gamma(gamma)
    elif isinstance(condition, str):
        if condition not in MAIN:
            raise ValueError(f"Unknown interaction {condition!r}")
        name, alpha = condition, ALPHAS[condition]
    else:
        alpha = _number(condition, "alpha")
        if alpha > 1:
            raise ValueError("alpha must be in [0, 1]")
        name = next((k for k, v in ALPHAS.items() if v == alpha), f"alpha_{alpha!r}")
    if name in MAIN:
        gamma = {"product": 0., "product_sine": 1., "sine": None}[name]
    parameterization = "sine" if name == "sine" else "gamma" if gamma is not None else "alpha"
    return dict(name=name, alpha=alpha, gamma=gamma, parameterization=parameterization,
                scaling="fixed population", sigma_T=SIGMA_T, b=B, d=D_SD,
                sine_sd=SINE_SD, quadrature=ORDER, pair_scale=SCALE,
                pair_share=1 / PAIRS, population_var=TARGET_SD**2)


def shape(t, condition=None, *, gamma=None):
    """Evaluate either parameterization directly, including the pure sine."""
    cfg = spec(condition, gamma=gamma)
    if gamma is None and not isinstance(condition, str):
        linear, residual = basis(t)
        return math.sqrt(cfg["alpha"]) * linear + math.sqrt(1 - cfg["alpha"]) * residual
    if cfg["name"] == "sine":
        return np.sin(t) / SINE_SD
    a, c = _weights(cfg["gamma"])
    sd = math.hypot((a + B*c) * SIGMA_T, c * D_SD)
    return (a*t + c*np.sin(t)) / sd


def generate(seed, condition=None, *, gamma=None):
    """T, L and D are for the simulator and post-fit projections only."""
    cfg = spec(condition, gamma=gamma)
    X = np.random.default_rng(seed).uniform(-HALF_WIDTH, HALF_WIDTH, (N, P)).astype(np.float32)
    x = X[:, :ACTIVE].astype(np.float64)
    t = x[:, ::2] * x[:, 1::2]
    linear, residual = basis(t)
    parts = SCALE * shape(t, condition, gamma=gamma)
    signal = parts.sum(axis=1).astype(np.float32)
    noise = np.random.default_rng(seed + 777777).normal(size=N)
    y = (signal.astype(np.float64) + noise).astype(np.float32)
    perm = np.random.default_rng(seed + 123456).permutation(N)
    cut = int(.8 * N)
    cov = np.cov(parts, rowvar=False, ddof=0)
    return dict(name=cfg["name"], alpha=cfg["alpha"], X=X, y=y, noise=noise, signal=signal,
                feature_true=(np.arange(P) < ACTIVE).astype(np.float32),
                train_idx=perm[:cut], test_idx=perm[cut:], T=t, L=linear, D=residual,
                signal_mean=signal.mean(dtype=np.float64), signal_var=signal.var(dtype=np.float64),
                component_mean=parts.mean(axis=0), component_var=cov.diagonal().copy(),
                cov_term=2 * np.triu(cov, k=1).sum(), population_var=TARGET_SD**2)
