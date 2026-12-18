"""Fixed training and scoring protocol for the paired variance experiment."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch

from Python.bnn.metrics import posterior, recovery, selection
from Python.bnn.model import Layout
from Python.bnn.train import initialize, train
from . import design


LAYOUT = Layout((200, 20, 20, 1), R=2, r=(1,)*200 + (2,)*40)
THRESHOLD = .5
CONSTANT_SD = 1e-4
ROOT = Path(__file__).resolve().parents[2]


def fingerprint(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def software(device):
    sources = ["Python/bnn/" + name + ".py" for name in ("flow", "model", "train", "metrics")]
    sources += ["experiments/bnn/" + name + ".py" for name in ("design", "fit")]
    return dict(head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                source_sha256={f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources},
                python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
                device=device, hardware=torch.cuda.get_device_name() if device == "cuda" else platform.processor(),
                cuda=torch.version.cuda, threads=torch.get_num_threads(), dtype="float32",
                deterministic=torch.are_deterministic_algorithms_enabled(),
                tf32=torch.backends.cuda.matmul.allow_tf32)


def config(seed, t, runtime, graphs):
    fit_seed = 100000 + seed + design.P
    return dict(
        runtime=runtime, seed=seed, t=t, fit_seed=fit_seed,
        dgp=dict(n=design.N, p=design.P, active=design.ACTIVE, uniform=[-2.5, 2.5],
                 name="sine interaction" if t == "sine" else "paired product",
                 noise_seed=seed if t == "sine" else seed+777777,
                 noise_stream="torch after X" if t == "sine" else "independent numpy PCG64",
                 split_seed=seed+123456, train_fraction=.8, signal_sd=1.5,
                 scaling="population" if t == "sine" else "sample ddof=0",
                 quadrature=design.ORDER, noise_sd=1.),
        layout=asdict(LAYOUT), roles="cyclic3, shuffled within role", prior="independent N(0,I)",
        gate="normalized-ReQU", slab="identity", init="auto fan_in", jitter_seed=fit_seed+99173,
        model=dict(family="gaussian", sigma2=1., init_sd=.5, K_flow=6, flow_hidden_units=128,
                   flow_hidden_layers=2, scale_clip=2., gate_scale=1., flow_seed=fit_seed+17,
                   slab_sd_ratio=.1, slab_bias_sd=.02, jitter=.05),
        optimizer="Adam, betas=(0.9,0.999), eps=1e-8, weight_decay=0, full batch",
        train=dict(epochs=2000, warmup=300, train_draws=32, final_draws=500, lr=.0003,
                   grad_clip=5., graphs=graphs),
        timing="synchronized training loop incl. graph capture, excludes init and readout",
        readout="last epoch", threshold=THRESHOLD, near_constant_sd=CONSTANT_SD,
        primary=["t=1 minus t=0 recall X5-10", "t=1 minus t=0 full signal R2"])


def key(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def fit(data, cfg):
    device = cfg["runtime"]["device"]
    X, y = (torch.as_tensor(data[k], device=device) for k in ("X", "y"))
    train_idx, test = data["train_idx"], data["test_idx"]
    model = initialize(X[train_idx], y[train_idx], Layout(**cfg["layout"]),
                       cfg["fit_seed"], **cfg["model"])
    rng = torch.cuda.get_rng_state() if X.is_cuda else torch.get_rng_state()
    pairing = dict(
        design_hash=fingerprint(data["X"], data["noise"], train_idx, test),
        init_hash=fingerprint(*(p.detach().cpu().numpy() for p in model.parameters())),
        order_hash=fingerprint(model.flow.orderings.cpu().numpy()),
        rng_hash=fingerprint(rng.numpy()))
    xi, seconds, trace = train(model, **cfg["train"])
    final_rng = torch.cuda.get_rng_state() if X.is_cuda else torch.get_rng_state()
    pairing["end_rng_hash"] = fingerprint(final_rng.numpy())
    if not np.isfinite(trace).all() or not torch.isfinite(xi).all():
        raise FloatingPointError(f"Nonfinite ELBO or draws, first bad epochs {np.flatnonzero(~np.isfinite(trace))[:3]+1}")
    stats, pred = posterior(model.decoder, xi, X[test],
                            dict(selected=lambda p: p > THRESHOLD, first4=lambda p: np.arange(len(p)) < 4),
                            [(i, i+1) for i in range(0, 10, 2)])
    if "oracle" in data:
        pred["oracle"] = data["oracle"][test]
    for name, values in pred.items():
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite predictions: " + name)
        stats["pred_" + name] = values
        for k, v in recovery(data["signal"][test], values).items():
            stats[name + "_" + k] = v
        if name in ("selected", "first4"):
            stats["pred_msd_" + name] = np.mean((pred["full"].astype(float) - values)**2)
    stats.update(selection(stats["pip"], data["feature_true"], THRESHOLD))
    sd = pred["full"].astype(float).std()
    return dict(**stats, **pairing, seconds=seconds, trace=trace, pred_sd=sd,
                near_constant=sd < CONSTANT_SD, nonfinite=False)
