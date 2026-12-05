"""Paired-product trigonometric DGP copied from the 2026-09-24 experiment.

Only n, p, seed range, and the surrounding experiment harness are changed.
The signal construction itself is kept identical: five paired-product
trigonometric components plus two raw product terms, followed by sample
centering/rescaling of the full noiseless signal to SD 1.5.
"""
from __future__ import annotations
import numpy as np


def fixed_groups(s):
    if isinstance(s, bool) or int(s) != s or s < 1:
        raise ValueError("s must be a positive integer")
    return [tuple(range(j, min(j + 2, s))) for j in range(0, s, 2)]


def trig_raw(X_active):
    xa = np.asarray(X_active, dtype=np.float64)
    if xa.ndim != 2 or xa.shape[1] < 1 or not np.isfinite(xa).all():
        raise ValueError("X_active must be a finite n-by-s matrix with s >= 1")
    result = np.zeros(xa.shape[0], dtype=np.float64)
    for h, group in enumerate(fixed_groups(xa.shape[1])):
        u = xa[:, group[0]].copy()
        if len(group) == 2:
            u *= xa[:, group[1]]
        if h == 1:
            term = np.cos(u)
        elif h == 2:
            term = np.sin(u) ** 2
        elif h == 3:
            term = np.cos(u) ** 2
        else:
            term = np.sin(u)
        result += term
    return result


def raw_mean(X, active_idx, interaction_count=2, interaction_scale=1.0):
    x = np.asarray(X, dtype=np.float64)
    active = np.asarray(active_idx, dtype=np.int64)
    if x.ndim != 2 or active.ndim != 1 or len(set(active.tolist())) != len(active):
        raise ValueError("Invalid design/active indices")
    if len(active) < 1 or active.min() < 0 or active.max() >= x.shape[1]:
        raise ValueError("Active index out of range")
    if int(interaction_count) != interaction_count or not 0 <= interaction_count <= len(active) // 2:
        raise ValueError("interaction_count exceeds available complete pairs")
    xa = x[:, active]
    out = trig_raw(xa)
    for h in range(int(interaction_count)):
        out += float(interaction_scale) * xa[:, 2*h] * xa[:, 2*h + 1]
    return out


def signal_from_X(X, active_idx, target_signal_sd=1.5):
    raw = raw_mean(X, active_idx, interaction_count=2, interaction_scale=1.0)
    mean = float(raw.mean())
    sd = float(raw.std(ddof=0))
    if not np.isfinite(sd) or sd < 1e-12:
        raise ValueError("Degenerate paired-product raw signal")
    signal = ((raw - mean) * float(target_signal_sd) / sd).astype(np.float32)
    return signal, mean, sd
