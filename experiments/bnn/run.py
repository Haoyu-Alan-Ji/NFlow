"""Run from the repository root with python -m experiments.bnn.run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import numpy as np

from .fit import ROOT, config, fit, key, software
from . import design


REFERENCES = {(561, "sine"): "baseline_561", (561, 1.): "paired_product_0924_561",
              (562, 1.): "paired_product_0924_562"}
PAIRED = ("design_hash", "init_hash", "order_hash", "rng_hash", "end_rng_hash")
DATA = ROOT / "data/bnn"


def save(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **values)
    tmp.replace(path)


def read(path, skip=()):
    with np.load(path, allow_pickle=False) as d:
        return {k: a.item() if a.ndim == 0 else a for k in d.files if k not in skip
                for a in (d[k],)}


def destination(cfg):
    t = cfg["t"]
    level = t if isinstance(t, str) else f"t{t:.2f}"
    return DATA / str(cfg["seed"]) / level / key(cfg)[:20]


def one(cfg, *, load_only=False, retry=False):
    folder = destination(cfg)
    result = folder / "fit.npz"
    state = folder / "state.npz"
    if result.exists():
        record = read(result, ("trace", "pred_selected", "pred_first4", "path_draws"))
        if record["config"] != json.dumps(cfg, sort_keys=True):
            raise ValueError(f"Incompatible fit {result}")
        return record
    if state.exists():
        last = read(state)
        if load_only or (last["status"] == "failed" and not retry):
            return last
    if load_only:
        return None
    seed, t = cfg["seed"], cfg["t"]
    d = design.generate(seed, t)
    meta = dict(config=json.dumps(cfg, sort_keys=True), seed=seed, t=t)
    save(folder / "data.npz", **meta, **d)
    save(state, **meta, status="generated")
    started = time.time()
    print(f"Training seed={seed} t={t}", flush=True)
    save(state, **meta, started=started, status="running")
    try:
        stats = fit(d, cfg)
        for k in ("shares", "component_var", "cov_term"):
            if k in d:
                stats[k] = d[k]
        record = dict(**meta, **stats, status="ok", started=started, finished=time.time())
        save(result, **record)
        save(state, **meta, status="ok")
        print(f"  {stats['seconds']:.1f}s  R2={stats['full_r2']:.5f}  "
              f"TPR={stats['tpr']:.2f}  FDP={stats['fdp']:.3g}  "
              f"selected={stats['selected'].tolist()}", flush=True)
        return record
    except Exception as error:
        traceback.print_exc()
        failure = dict(**meta, status="failed", started=started, finished=time.time(),
                       error=traceback.format_exc(), nonfinite=isinstance(error, FloatingPointError))
        save(state, **failure)
        save(folder / f"failure_{int(started)}.npz", **failure)
        return failure


def reference_fits(configs):
    """Keep numerical targets only. Never import the previous model into the study."""
    from test.bnn.reference import REVISION, fixed_source
    paths = {k: destination(configs[k]) / "reference.npz" for k in REFERENCES}
    if not all(p.exists() for p in paths.values()):
        with fixed_source() as source:
            root = source.parent
            subprocess.run([sys.executable, str(ROOT/"test/bnn/replay.py"), str(root),
                            configs[561, "sine"]["runtime"]["device"]], check=True)
            for k, name in REFERENCES.items():
                old = read(root / f"old_{name}.npz")
                with np.load(root / f"{name}.npz") as original:
                    generated = design.generate(*k)
                    for field in ("X", "signal", "feature_true", "train_idx", "test_idx", "y"):
                        np.testing.assert_array_equal(original[field], generated[field])
                save(paths[k], revision=REVISION, **old)
    return {k: read(p) for k, p in paths.items()}


def compare(name, old, new):
    if new["status"] != "ok":
        raise RuntimeError(f"Reference fit failed: {name}")
    errors = {}
    for x, y in (("prediction", "pred_full"), ("pip", "pip"), ("mse", "full_mse"),
                 ("r2", "full_r2"), ("tpr", "tpr"), ("fpr", "fpr"), ("path_density", "path_density")):
        errors[x] = float(np.max(np.abs(old[x]-new[y])))
        np.testing.assert_allclose(old[x], new[y], atol=1e-6, rtol=1e-6, err_msg=x)
    np.testing.assert_array_equal(old["selected"], new["selected"])
    print(name, "max absolute errors", errors, flush=True)


def check_pair(records, seed):
    for name in PAIRED:
        if len({d[name] for (s, t), d in records.items()
                if s == seed and t != "sine" and d["status"] == "ok"}) > 1:
            raise RuntimeError(f"Pairing mismatch in {name}, seed {seed}")


def saved_records():
    """Recreate the report on a machine without the original GPU."""
    records = {}
    for path in DATA.glob("*/*/*/state.npz"):
        cfg = json.loads(read(path)["config"])
        k = cfg["seed"], cfg["t"]
        if k in records or path.parent != destination(cfg):
            raise RuntimeError(f"Ambiguous saved run at {path}. Use the matching training environment.")
        # All saved configurations must agree except for the design and seeds.
        if not records:
            runtime, graphs = cfg["runtime"], cfg["train"]["graphs"]
        if key(config(*k, runtime, graphs)) != key(cfg):
            raise RuntimeError(f"Mixed model or runtime settings at {path}")
        records[k] = one(cfg, load_only=True)
    for seed, _ in records:
        check_pair(records, seed)
    if not records:
        raise FileNotFoundError(f"No experiment records at {DATA}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("reproduce", "pilot", "all", "summary"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eager", action="store_true", help="Disable CUDA graphs for the IAF")
    parser.add_argument("--retry", action="store_true", help="Retry failed fits, retaining failure records")
    args = parser.parse_args()
    if args.stage == "summary":
        from .summarize import summarize
        summarize(saved_records(), ROOT)
        return
    torch.use_deterministic_algorithms(True)
    runtime = software(args.device)
    print(runtime["hardware"], runtime["torch"], flush=True)
    tasks = [(s, t) for s in range(561, 581) for t in design.LEVELS]
    swaps = [(s, "swap") for s in range(561, 566)]
    configs = {k: config(*k, runtime, args.device == "cuda" and not args.eager)
               for k in [*REFERENCES, *tasks, *swaps]}
    records = {}
    for k, cfg in configs.items():
        d = one(cfg, load_only=True)
        if d:
            records[k] = d

    def execute(k):
        records[k] = one(configs[k], retry=args.retry)
        check_pair(records, k[0])

    refs = reference_fits(configs)
    for k, name in REFERENCES.items():
        execute(k)
        compare(name, refs[k], records[k])
    if args.stage == "reproduce":
        return
    for k in tasks[:25]:
        execute(k)
    from .summarize import summarize
    summarize(records, ROOT)
    if args.stage == "all":
        changed = False
        for k in tasks[25:] + swaps:
            if records.get(k, {}).get("status") == "ok":
                check_pair(records, k[0])
                continue
            execute(k)
            changed = True
            if k[1] == 1. or k[1] == "swap":
                summarize(records, ROOT)
                changed = False
        if changed:
            summarize(records, ROOT)
    for label, cohort in (("main", tasks), ("swap", swaps)):
        counts = {state: sum(records.get(k, {}).get("status") == state for k in cohort)
                  for state in ("generated", "running", "failed", "ok")}
        print(label, counts, "missing", len(cohort) - sum(counts.values()))


if __name__ == "__main__":
    main()
