"""Paired odd interactions. The main command never launches follow-up conditions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import numpy as np

from ..fit import ROOT, config, fingerprint, key, software
from ..run import DATA, read, save
from . import design
from .training import (BRANCHES, STEPS, diagnostic_draws, fit, initialize_fit,
                       inspect_draws, restore, rng_hash)

BASE = DATA / "homogeneous"
RUNNER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SEEDS = range(561, 566)
HISTORY = ("elbo", "log_likelihood", "kl", "active_0", "active_1", "active_2",
           "all_closed_0", "all_closed_1", "all_closed_2", "no_path")
PAIRED = ("design_hash", "init_hash", "order_hash", "rng_hash", "end_rng_hash")


def runtime_info(device):
    runtime = software(device)
    for name in ("design", "training", "projection"):
        file = Path(__file__).with_name(name + ".py")
        runtime["source_sha256"][file.relative_to(ROOT).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
    return runtime


def settings(seed, condition, runtime):
    # Reuse the original model options and recorded optimizer budget verbatim.
    cfg = config(seed, 1., runtime, runtime["device"] == "cuda")
    del cfg["t"], cfg["primary"]
    cfg["dgp"].update(design.spec(condition))
    cfg.update(diagnostic_seed=cfg["fit_seed"]+900001, diagnostic_steps=STEPS,
               diagnostic_draws="500 common base normals, final uses original readout stream",
               history_columns=HISTORY, history_timing="pre-update training draws, effective gates",
               timing="wall seconds after initialization through scoring including checkpoint I/O",
               design="homogeneous, five disjoint pairs, independent training from identical starts")
    return cfg


def folder(cfg):
    return BASE / cfg["dgp"]["name"] / str(cfg["seed"]) / key(cfg)[:20]


def previous(seed):
    files = list((DATA / str(seed) / "t1.00").glob("*/fit.npz"))
    if len(files) != 1:
        raise ValueError(f"Need one variance-study reference for seed {seed}")
    old = read(files[0])
    cfg = json.loads(old["config"])
    if key(config(seed, 1., cfg["runtime"], cfg["train"]["graphs"])) != key(cfg):
        raise ValueError("Variance study training configuration changed")
    return {k: old[k] for k in PAIRED}, cfg


def verify(record, hashes):
    for k, expected in hashes.items():
        if record[k] != expected:
            raise ValueError(f"Pairing mismatch in {k}")


def check_data(data, expected):
    digest = fingerprint(*(data[k] for k in ("X", "noise", "train_idx", "test_idx")))
    if digest != expected["design_hash"]:
        raise ValueError("Unpaired data")
    alpha = data["alpha"]
    parts = np.sqrt(alpha)*data["L"] + np.sqrt(1-alpha)*data["D"]
    np.testing.assert_array_equal(data["signal"], (design.SCALE*parts.sum(axis=1)).astype(np.float32))
    np.testing.assert_array_equal(data["y"], (data["signal"]+data["noise"]).astype(np.float32))


def check_fork(cfg, data, path, normal):
    """Read the optimizer, replay the switch and apply both masks without updating."""
    model, opt, pair = initialize_fit(data, cfg)
    verify(normal, pair)
    trace, _ = restore(path, model, opt, cfg)
    np.testing.assert_array_equal(trace.numpy(), normal["history"][:300])
    device = model.X.device
    if rng_hash(device) != normal["warm_rng_hash"]:
        raise ValueError("RNG restoration failed")
    xi, q = diagnostic_draws(model, cfg)
    X = torch.as_tensor(data["X"][data["test_idx"]], device=device)
    for mode in BRANCHES:
        _, _, test = inspect_draws(model, data, X, xi, q, mode)
        if mode != "true_only":
            np.testing.assert_array_equal(test, normal["switch_pred"][int(mode == "normal")])
    if rng_hash(device) != normal["warm_rng_hash"]:
        raise ValueError("Checkpoint check consumed training RNG")


def execute(cfg, data, hashes, branch, *, cached_only=False):
    parent = folder(cfg)
    path = parent / "epoch300.pt"
    out = parent if branch == "normal" else parent / branch
    result = out / "fit.npz"
    spec = json.dumps(cfg, sort_keys=True)
    if result.exists():
        row = read(result)
        if row["config"] != spec or row["branch"] != branch or not path.exists():
            raise ValueError(f"Incomplete or incompatible cache at {out}")
        verify(row, hashes)
        return row
    if cached_only:
        raise FileNotFoundError(f"Run main first in the same environment: {result}")
    info = dict(name=data["name"], alpha=data["alpha"], seed=cfg["seed"], config=spec,
                branch=branch, started=time.time(), runner_sha256=RUNNER_SHA256)
    if branch == "normal":
        save(parent / "data.npz", config=spec, seed=cfg["seed"], **data)
    print(f"Fit {cfg['seed']} {data['name']} {branch} (resume={path.exists()})", flush=True)
    save(out / "state.npz", status="running", **info)
    try:
        stats = fit(data, cfg, path, branch)
        verify(stats, hashes)
        row = dict(**info, **stats, status="ok", finished=time.time())
        save(result, **row)
        save(out / "state.npz", **info, status="ok")
        print(f"  {row['seconds']:.1f}s  R2={row['test_r2']:.5f}  OLS={row['ols_r2']:.5f}  "
              f"switch={row['diag_r2'][:2]}  pairs={row.get('n_pairs','fixed')}", flush=True)
        return row
    except Exception as exc:
        failure = dict(**info, error=traceback.format_exc(), finished=time.time(), status="failed",
                       nonfinite=isinstance(exc, FloatingPointError))
        save(out / f"failure_{int(info['started'])}.npz", **failure)
        save(out / "state.npz", **failure)
        raise


def tasks(stage, condition):
    if stage == "branches":
        if condition not in design.MAIN:
            raise ValueError("Specify the target environment with --condition")
        return [(condition, b) for b in BRANCHES]
    levels = design.MAIN if stage == "main" else (*design.MAIN, *design.EXTRA)
    return [(level, "normal") for level in levels]


def run(args):
    torch.use_deterministic_algorithms(True)
    runtime = runtime_info(args.device)
    print(runtime["hardware"], runtime["torch"], "deterministic", flush=True)
    plan = tasks(args.stage, args.condition)
    records = []
    n_new = 0
    for seed in SEEDS:
        old, old_cfg = previous(seed)
        hashes = dict(old)
        if args.device != old_cfg["runtime"]["device"]:
            # The old stochastic streams are device-specific. Within-study
            # pairing remains mandatory even when porting the protocol.
            hashes = {"design_hash": old["design_hash"]}
        for level, branch in plan:
            cfg = settings(seed, level, runtime)
            data = design.generate(seed, level)
            check_data(data, old)
            base = folder(cfg)
            out = base if branch == "normal" else base / branch
            existing = (out/"fit.npz").exists()
            reusable = branch == "normal" and args.stage != "main" and level in design.MAIN
            if args.check:
                if reusable:
                    record = execute(cfg, data, hashes, branch, cached_only=True)
                    if args.stage == "branches":
                        check_fork(cfg, data, base/"epoch300.pt", record)
                n_new += int(not existing)
                continue
            row = execute(cfg, data, hashes, branch, cached_only=reusable or args.summary)
            n_new += int(not existing)
            hashes.update({k: row[k] for k in (*PAIRED, "warm_rng_hash")})
            records.append(row)
    print(f"{args.stage}: {len(plan)*len(SEEDS)} conditions x seeds including reuse, "
          f"{n_new} {'pending, no training' if args.check else 'new fits'}", flush=True)
    if not args.check:
        from .report import summarize
        summarize(records, ROOT, args.stage)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("main", "curve", "branches"))
    p.add_argument("--condition", choices=design.MAIN, help="Target of the checkpoint branches")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate inputs and forks, never train")
    mode.add_argument("--summary", action="store_true", help="Require cached fits and rebuild reporting only")
    args = p.parse_args()
    if (args.stage == "branches") != bool(args.condition):
        p.error("Use --condition only with branches and always specify its target")
    run(args)


if __name__ == "__main__":
    main()
