from __future__ import annotations
import json, math, os, tempfile
from pathlib import Path
import numpy as np
import torch
from . import final_mlp_config as fcfg
from .paired_product_0924 import signal_from_X as paired_product_signal

# X_j ~ Uniform(-a,a), a=2.5. For independent centered X_j,X_k,
# SD(X_j X_k) = E(X_j^2) = a^2/3 = 25/12.
_A = float(fcfg.X_HIGH)
if not math.isclose(fcfg.X_LOW, -fcfg.X_HIGH, rel_tol=0.0, abs_tol=1e-12):
    raise ValueError("The fixed DGP assumes a symmetric Uniform(-a,a) design.")
PRODUCT_SD = _A * _A / 3.0

# Population SD of the fixed main f_raw under iid Uniform(-a,a).
_phi1 = math.sin(_A) / _A
_phi2 = math.sin(2.0 * _A) / (2.0 * _A)
_v_sin = 0.5 * (1.0 - _phi2 * _phi2)
_cov_shared = 0.5 * _phi1 * _phi1 * (1.0 - _phi2)
RAW_POP_VAR = 6.0 * _v_sin + 0.5 + 4.0 * _cov_shared
RAW_POP_SD = math.sqrt(RAW_POP_VAR)
SIGNAL_SCALE = float(fcfg.TARGET_SIGNAL_SD) / RAW_POP_SD


def raw_fixed_signal(X: torch.Tensor) -> torch.Tensor:
    """Fixed ten-predictor trigonometric-interaction signal before scaling."""
    if X.shape[1] < 10:
        raise ValueError("The fixed DGP requires at least 10 predictors.")
    x = X[:, :10]
    z12 = (x[:, 0] * x[:, 1]) / PRODUCT_SD
    z34 = (x[:, 2] * x[:, 3]) / PRODUCT_SD
    return (
        torch.sin(x[:, 0] + x[:, 1])
        + torch.sin(x[:, 2] + x[:, 3])
        + torch.sin(x[:, 4] + x[:, 5])
        + torch.sin(x[:, 6] + x[:, 7])
        + torch.sin(x[:, 8] + x[:, 9])
        + torch.sin(x[:, 0] + x[:, 2])
        + 0.5 * z12
        + 0.5 * z34
    )


def _simulate_fixed(spec, seed, device, dtype):
    n, p, sigma2 = int(spec["n"]), int(spec["p"]), float(spec["sigma2"])
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    X = fcfg.X_LOW + (fcfg.X_HIGH - fcfg.X_LOW) * torch.rand(
        n, p, generator=gen, device=device, dtype=dtype
    )
    raw = raw_fixed_signal(X)
    signal = float(SIGNAL_SCALE) * raw
    y = signal + math.sqrt(sigma2) * torch.randn(
        n, generator=gen, device=device, dtype=dtype
    )
    extra = {
        "dgp_version": "final_fixed_sine_interaction_v1",
        "target_population_signal_sd": float(fcfg.TARGET_SIGNAL_SD),
        "raw_population_sd": float(RAW_POP_SD),
        "signal_scale": float(SIGNAL_SCALE),
        "product_sd": float(PRODUCT_SD),
        "teacher_units": 6,
        "fixed_teacher": True,
        "raw_function": (
            "sin(x1+x2)+sin(x3+x4)+sin(x5+x6)+sin(x7+x8)+"
            "sin(x9+x10)+sin(x1+x3)+0.5*z12+0.5*z34"
        ),
        "interaction_definition": "z12=x1*x2/(25/12); z34=x3*x4/(25/12)",
        "scaling": "Fixed population scaling shared by all datasets.",
    }
    return X, signal, y, extra


def _simulate_paired_0924(spec, seed, device, dtype):
    # Preserve the 2026-09-24 paired-product DGP itself. Only n/p/seeds are
    # supplied by the current 2026-09-23 formal experiment harness.
    n, p, sigma2 = int(spec["n"]), int(spec["p"]), float(spec["sigma2"])
    rng = np.random.default_rng(seed)
    X_np = rng.uniform(fcfg.X_LOW, fcfg.X_HIGH, size=(n, p)).astype(np.float32)
    active_idx = np.arange(fcfg.ACTIVE, dtype=np.int64)
    signal_np, raw_mean, raw_sd = paired_product_signal(
        X_np, active_idx, target_signal_sd=fcfg.TARGET_SIGNAL_SD
    )
    noise_rng = np.random.default_rng(seed + 777777)
    y_np = (
        signal_np.astype(np.float64)
        + math.sqrt(sigma2) * noise_rng.normal(size=n)
    ).astype(np.float32)
    X = torch.as_tensor(X_np, device=device, dtype=dtype)
    signal = torch.as_tensor(signal_np, device=device, dtype=dtype)
    y = torch.as_tensor(y_np, device=device, dtype=dtype)
    extra = {
        "dgp_version": "paired_product_trig_v1_0924",
        "teacher_units": 5,
        "fixed_teacher": True,
        "raw_function": (
            "sin(x1*x2)+cos(x3*x4)+sin(x5*x6)^2+cos(x7*x8)^2+"
            "sin(x9*x10)+x1*x2+x3*x4"
        ),
        "interaction_definition": "raw x1*x2 and x3*x4 terms with scale 1.0",
        "raw_signal_mean": raw_mean,
        "raw_signal_sd": raw_sd,
        "scaling": "2026-09-24 rule: sample-center and rescale full noiseless signal to SD 1.5.",
    }
    return X, signal, y, extra


def simulate(regime: str, seed: int, device="cpu", dtype=torch.float32):
    regime = str(regime)
    seed = int(seed)
    if regime not in fcfg.REGIMES:
        raise ValueError(f"unknown regime: {regime}")
    if seed not in fcfg.SEEDS:
        raise ValueError(f"seed must be one of {fcfg.SEEDS[0]}-{fcfg.SEEDS[-1]}")

    spec = fcfg.REGIMES[regime]
    n, p, sigma2 = int(spec["n"]), int(spec["p"]), float(spec["sigma2"])
    if p < fcfg.ACTIVE:
        raise ValueError("p must be at least ACTIVE")

    device = torch.device(device)
    if spec["dgp"] == "fixed_sine_interaction":
        X, signal, y, extra = _simulate_fixed(spec, seed, device, dtype)
    elif spec["dgp"] == "paired_product_0924":
        X, signal, y, extra = _simulate_paired_0924(spec, seed, device, dtype)
    else:
        raise ValueError(f"unknown dgp: {spec['dgp']}")

    feature_true = torch.zeros(p, device=device, dtype=dtype)
    feature_true[:fcfg.ACTIVE] = 1.0

    split_rng = np.random.default_rng(seed + 123456)
    perm = split_rng.permutation(n)
    n_train = int(round(fcfg.TRAIN_FRAC * n))
    train_idx = perm[:n_train]
    eval_idx = np.asarray([], dtype=int)
    test_idx = perm[n_train:]

    info = {
        **extra,
        "regime": regime,
        "condition": regime,
        "label": spec["label"],
        "fit_mode": spec["fit_mode"],
        "seed": seed,
        "n": n,
        "p": p,
        "n_active": fcfg.ACTIVE,
        "active_idx": list(range(fcfg.ACTIVE)),
        "x_distribution": f"Uniform({fcfg.X_LOW}, {fcfg.X_HIGH})",
        "sigma2": sigma2,
        "target_signal_sd": float(fcfg.TARGET_SIGNAL_SD),
        "realized_signal_mean": float(signal.mean().detach().cpu()),
        "realized_signal_sd": float(signal.std(unbiased=False).detach().cpu()),
        "split_seed": seed + 123456,
        "train_fraction": float(fcfg.TRAIN_FRAC),
    }
    return X, y, feature_true, signal, info, train_idx, eval_idx, test_idx


def _atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        Path(tmp).write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_dataset(path, regime, seed):
    X, y, truth, signal, info, tr, ev, te = simulate(regime, seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp = tempfile.mkstemp(prefix=path.stem + ".", suffix=".npz.tmp", dir=path.parent)
    os.close(fd)
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(
                fh,
                X=X.cpu().numpy(),
                y=y.cpu().numpy(),
                signal=signal.cpu().numpy(),
                feature_true=truth.cpu().numpy(),
                train_idx=np.asarray(tr),
                eval_idx=np.asarray(ev),
                test_idx=np.asarray(te),
                condition=np.asarray(str(regime)),
                regime=np.asarray(str(regime)),
                seed=np.asarray(int(seed)),
                setting=np.asarray(str(info["fit_mode"])),
                n_true_units=np.asarray(int(info.get("teacher_units", 0))),
                sigma2=np.asarray(float(info["sigma2"])),
            )
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

    _atomic_write_text(path.with_suffix(".json"), json.dumps(info, indent=2))
    return path
