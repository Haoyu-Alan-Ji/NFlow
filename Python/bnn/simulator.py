from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from . import experiment_config as cfg


def _standardize(term: torch.Tensor) -> torch.Tensor:
    return (term - term.mean()) / term.std(unbiased=False).clamp_min(1e-8)


def _teacher_supports(rng, n_active, n_units, features_per_unit):
    m = min(int(features_per_unit), int(n_active))
    if n_units * m < n_active:
        raise ValueError("teacher_units * features_per_unit must cover all active predictors")
    supports = [set() for _ in range(n_units)]
    for pos, feat in enumerate(rng.permutation(n_active)):
        supports[pos % n_units].add(int(feat))
    for unit in range(n_units):
        while len(supports[unit]) < m:
            supports[unit].add(int(rng.integers(n_active)))
    return [tuple(sorted(s)) for s in supports]


def _simulate(*, condition, seed, n, p, active_idx, teacher_units,
              features_per_unit, train_frac, eval_frac=0.0,
              device="cpu", dtype=torch.float32):
    if condition not in cfg.CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    spec = cfg.CONDITIONS[condition]
    activation = spec["activation"]
    n_interactions = int(spec["n_interactions"])
    n_quadratic = int(spec["n_quadratic"])
    active_idx = np.asarray(active_idx, dtype=int)
    s = len(active_idx)
    rng = np.random.default_rng(int(seed))
    device = torch.device(device)
    gen = torch.Generator(device=device); gen.manual_seed(int(seed))

    X = cfg.X_LOW + (cfg.X_HIGH - cfg.X_LOW) * torch.rand(
        int(n), int(p), generator=gen, device=device, dtype=dtype
    )
    Xa = X[:, torch.as_tensor(active_idx, device=device, dtype=torch.long)]
    supports = _teacher_supports(rng, s, teacher_units, features_per_unit)

    W = np.zeros((teacher_units, s), dtype=np.float32)
    for unit, support in enumerate(supports):
        idx = np.asarray(support, dtype=int)
        signs = rng.choice([-1.0, 1.0], size=len(idx))
        magnitude = rng.uniform(0.8, 1.2)
        W[unit, idx] = magnitude * signs / np.sqrt(len(idx))
    bias = rng.uniform(-0.8, 0.8, size=teacher_units).astype(np.float32)
    amp = rng.uniform(0.8, 1.2, size=teacher_units).astype(np.float32)
    pre = Xa @ torch.as_tensor(W, device=device, dtype=dtype).T - torch.as_tensor(bias, device=device, dtype=dtype)

    if activation == "relu":
        hidden = F.relu(pre)
    elif activation == "trig":
        hidden = torch.sin(pre)
    else:
        raise ValueError("activation must be relu or trig")
    signal = hidden @ torch.as_tensor(amp, device=device, dtype=dtype)

    # Interaction is always a raw predictor product x_j*x_k. For the trig case
    # this is deliberately distinct from products of trigonometric bases.
    pair_candidates = []
    for support in supports:
        if len(support) == 2:
            pair = tuple(sorted(support))
            if pair not in pair_candidates:
                pair_candidates.append(pair)
    all_pairs = [(j, k) for j in range(s) for k in range(j + 1, s)]
    rng.shuffle(pair_candidates); rng.shuffle(all_pairs)
    pair_candidates += [z for z in all_pairs if z not in pair_candidates]
    interaction_pairs = pair_candidates[:min(n_interactions, len(pair_candidates))]
    for j, k in interaction_pairs:
        signal = signal + cfg.EXTRA_SCALE * _standardize(Xa[:, j] * Xa[:, k])

    quadratic_features = []
    if n_quadratic:
        quadratic_features = rng.choice(s, size=min(n_quadratic, s), replace=False).tolist()
        for j in quadratic_features:
            signal = signal + cfg.EXTRA_SCALE * _standardize(Xa[:, j].square())

    signal = signal - signal.mean()
    signal = signal * cfg.TARGET_SIGNAL_SD / signal.std(unbiased=False).clamp_min(1e-8)
    y = signal + math.sqrt(cfg.SIGMA2) * torch.randn(
        int(n), generator=gen, device=device, dtype=dtype
    )
    feature_true = torch.zeros(int(p), device=device, dtype=dtype)
    feature_true[torch.as_tensor(active_idx, device=device, dtype=torch.long)] = 1.0

    split_rng = np.random.default_rng(int(seed) + 123456)
    perm = split_rng.permutation(int(n))
    n_train = int(round(float(train_frac) * int(n)))
    n_eval = int(round(float(eval_frac) * int(n)))
    train_idx = perm[:n_train]
    eval_idx = perm[n_train:n_train + n_eval]
    test_idx = perm[n_train + n_eval:]

    info = {
        "condition": condition,
        "activation": activation,
        "n": int(n), "p": int(p), "n_active": int(s),
        "active_idx": active_idx.tolist(),
        "n_true_units": int(teacher_units),
        "teacher_units": int(teacher_units),
        "features_per_unit": int(features_per_unit),
        "supports_local": [list(z) for z in supports],
        "interaction_pairs_local": [list(z) for z in interaction_pairs],
        "interaction_pairs_global": [[int(active_idx[j]), int(active_idx[k])] for j, k in interaction_pairs],
        "quadratic_features_local": [int(z) for z in quadratic_features],
        "quadratic_features_global": [int(active_idx[z]) for z in quadratic_features],
        "target_signal_sd": float(cfg.TARGET_SIGNAL_SD),
        "sigma2": float(cfg.SIGMA2),
        "seed": int(seed),
    }
    return X, y, feature_true, signal, info, train_idx, eval_idx, test_idx


def simulate_mlp(condition, seed, device="cpu", dtype=torch.float32):
    return _simulate(
        condition=condition, seed=seed,
        n=cfg.MLP_N, p=cfg.MLP_P,
        active_idx=np.arange(cfg.MLP_ACTIVE),
        teacher_units=cfg.MLP_TEACHER_UNITS,
        features_per_unit=cfg.MLP_FEATURES_PER_UNIT,
        train_frac=cfg.MLP_TRAIN_FRAC, eval_frac=0.0,
        device=device, dtype=dtype,
    )


def simulate_shallow(condition, seed, device="cpu", dtype=torch.float32):
    return _simulate(
        condition=condition, seed=seed,
        n=cfg.SHALLOW_N, p=cfg.SHALLOW_P,
        active_idx=np.asarray(cfg.SHALLOW_ACTIVE_IDX),
        teacher_units=cfg.SHALLOW_TEACHER_UNITS,
        features_per_unit=cfg.SHALLOW_FEATURES_PER_UNIT,
        train_frac=cfg.SHALLOW_TRAIN_FRAC,
        eval_frac=cfg.SHALLOW_EVAL_FRAC,
        device=device, dtype=dtype,
    )


def save_dataset(path, condition, seed, setting):
    if setting == "mlp":
        X, y, truth, signal, info, tr, ev, te = simulate_mlp(condition, seed)
    elif setting == "shallow":
        X, y, truth, signal, info, tr, ev, te = simulate_shallow(condition, seed)
    else:
        raise ValueError("setting must be mlp or shallow")
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=X.cpu().numpy(), y=y.cpu().numpy(), signal=signal.cpu().numpy(),
        feature_true=truth.cpu().numpy(),
        train_idx=np.asarray(tr), eval_idx=np.asarray(ev), test_idx=np.asarray(te),
        condition=np.asarray(condition), seed=np.asarray(int(seed)), setting=np.asarray(setting),
        n_true_units=np.asarray(int(info["n_true_units"])),
    )
    path.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path
