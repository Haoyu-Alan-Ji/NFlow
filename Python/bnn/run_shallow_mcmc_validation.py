#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import experiment_config as cfg
from .simulator import save_dataset
from . import dss_runner as dr
from Python import model2 as md
from Python import bnn_metric as bm
from Python import bnn_mcmc as mcmc

SEEDS = list(range(561, 581))
DEFAULT_CONDITION = "relu"


def _atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _device(name: str):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = torch.device(name)
    if d.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return d


def _build_reference(d, hidden, selection):
    ti = torch.as_tensor(d["tr"], device=d["X"].device, dtype=torch.long)
    return md.GroupedBNNVI(
        X=d["X"][ti],
        y=d["y"][ti],
        input_dim=int(d["X"].shape[1]),
        hidden_dims=tuple(hidden),
        out_dim=1,
        selection_mode=selection,
        family="gaussian",
        sigma2=d["sigma2"],
        K_flow=0,
        flow_type="meanfield",
        gate_type=cfg.GATE_TYPE,
        gate_scale=cfg.GATE_SCALE,
    ).to(d["X"].device)


def run_one(args):
    index = int(args.index)
    if not 0 <= index < len(SEEDS):
        raise ValueError("index must be 0..19")
    seed = SEEDS[index]
    root = Path(args.root)
    outdir = root / "shallow_mcmc_validation"
    datadir = outdir / "datasets"
    seeddir = outdir / "seeds" / f"seed_{seed}"
    seeddir.mkdir(parents=True, exist_ok=True)

    data_path = datadir / f"{args.condition}_seed_{seed}.npz"
    if not data_path.exists():
        save_dataset(data_path, args.condition, seed, "shallow")

    dev = _device(args.device)
    d = dr.load_dataset(data_path, dev)
    fit_seed = 110000 + int(seed) + int(d["X"].shape[1])

    t0 = time.perf_counter()
    vi_model, vi_xi, vi_runtime, hidden, selection = dr._fit_vi(
        d,
        "predictor",
        fit_seed,
        R_final=int(args.vi_draws),
    )
    vi_model.eval()

    ref = _build_reference(d, hidden, selection)
    if vi_model.decoder.compatibility_signature() != ref.decoder.compatibility_signature():
        raise RuntimeError("VI and MCMC decoder signatures do not match")

    mcmc_seed = fit_seed + 900001
    mcmc_started = time.perf_counter()
    rr = mcmc.run_bnn_mcmc_chains(
        ref,
        n_chains=int(args.chains),
        initial_state="prior",
        N=int(args.mcmc_n),
        burnin=int(args.burnin),
        thin=int(args.thin),
        seed=int(mcmc_seed),
        print_every=int(args.print_every) if int(args.print_every) > 0 else None,
    )
    mcmc_runtime = time.perf_counter() - mcmc_started
    ref_xi = torch.as_tensor(rr["xi_draws"], device=dev, dtype=d["X"].dtype)

    truth = {
        "feature_true": d["truth"],
        "active_features": np.flatnonzero(d["truth"] > 0.5).tolist(),
        "n_true_units": int(d["n_true_units"]),
    }
    rec = bm.posterior_recovery(
        vi_model.decoder,
        vi_xi,
        ref.decoder,
        ref_xi,
        truth,
        min_active_draws=int(args.min_active_draws),
    )
    recovery = rec["recovery_table"].copy()
    recovery.to_csv(seeddir / "target_metrics.csv", index=False)

    vi_sel = bm.selection_draws(vi_model.decoder, vi_xi)
    ref_sel = bm.selection_draws(ref.decoder, ref_xi)
    active_idx = np.flatnonzero(d["truth"] > 0.5).astype(int)
    if active_idx.size < 2:
        raise RuntimeError("MCMC validation requires at least two true active predictors")

    vi_active = vi_sel["active"][:, active_idx].detach().cpu().numpy().astype(np.uint8)
    vi_strength = vi_sel["slab_strength"][:, active_idx].detach().cpu().numpy().astype(np.float32)
    ref_active = ref_sel["active"][:, active_idx].detach().cpu().numpy().astype(np.uint8)
    ref_strength = ref_sel["slab_strength"][:, active_idx].detach().cpu().numpy().astype(np.float32)

    # Save every truth-active target. Post-processing chooses the two with the
    # smallest marginal Active SKL within each seed; inactive-target JS is
    # computed and reported separately but is not used to choose the figure.
    np.savez_compressed(
        seeddir / "true_active_draws.npz",
        active_idx=active_idx,
        vi_active=vi_active,
        vi_strength=vi_strength,
        mcmc_active=ref_active,
        mcmc_strength=ref_strength,
    )
    summary = {
        "seed": int(seed),
        "condition": args.condition,
        "n": int(d["X"].shape[0]),
        "p": int(d["X"].shape[1]),
        "hidden_units": int(hidden[0]),
        "latent_dim": int(vi_model.decoder.dim),
        "active_features": active_idx.tolist(),
        "active_skl": float(rec["active_skl"]),
        "zero_js": float(rec["zero_js"]),
        "n_valid_active_skl": int(rec["n_valid_active_skl"]),
        "vi_draws": int(vi_xi.shape[0]),
        "mcmc_draws": int(ref_xi.shape[0]),
        "mcmc_chains": int(args.chains),
        "mcmc_n": int(args.mcmc_n),
        "mcmc_burnin": int(args.burnin),
        "mcmc_thin": int(args.thin),
        "vi_runtime_sec": float(vi_runtime),
        "mcmc_runtime_sec": float(mcmc_runtime),
        "wall_sec": float(time.perf_counter() - t0),
    }
    _atomic_json(seeddir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--condition", default=DEFAULT_CONDITION, choices=list(cfg.CONDITIONS))
    p.add_argument("--root", default="data/bnn")
    p.add_argument("--device", default="auto")
    p.add_argument("--vi-draws", type=int, default=5000)
    p.add_argument("--chains", type=int, default=cfg.MCMC_CHAINS)
    p.add_argument("--mcmc-n", type=int, default=cfg.MCMC_N)
    p.add_argument("--burnin", type=int, default=cfg.MCMC_BURNIN)
    p.add_argument("--thin", type=int, default=cfg.MCMC_THIN)
    p.add_argument("--min-active-draws", type=int, default=cfg.MCMC_MIN_ACTIVE_DRAWS)
    p.add_argument("--print-every", type=int, default=1000)
    return p.parse_args()


if __name__ == "__main__":
    run_one(parse_args())
