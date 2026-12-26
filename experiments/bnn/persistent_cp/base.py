"""Frozen design shared by development, paired confirmation and transfer."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from .. import fit
from ..fit import ROOT, LAYOUT

DATA = ROOT / "data/bnn/persistent_cp"
RESULTS = ROOT / "results/bnn/persistent_cp"
FIGURES = ROOT / "figures/bnn/persistent_cp"
STAGES = ("screen", "review", "main", "transfer")
MODES = ("ordinary", "unit", "short", "full")
SCREEN = tuple(range(41001, 41005))
REVIEW = tuple(range(41101, 41109))
FORMAL = tuple(range(561, 581))
VERSION = "smooth-cp-1"
CLOCKS = (0, 40, 41, 119, 120, 121, 1000)


def setup():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")


def version():
    info = fit.software("cuda")
    info["working_tree"] = subprocess.check_output(
        ["git", "-c", "core.quotepath=false", "status", "--short", "-uall"], cwd=ROOT, text=True,
        encoding="utf8").splitlines()
    files = ["hidden_layers/engine.py", "recovery/conditional.py", "run.py"]
    files += ["persistent_cp/"+name+".py" for name in ("base", "training", "run", "selection", "scoring")]
    for f in files:
        p = ROOT/"experiments/bnn"/f
        if p.is_file():
            info["source_sha256"][p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return info


def config(seed, dgp, spec, runtime):
    assert dgp in ("sine", "product") and spec["mode"] in MODES
    cfg = fit.config(seed, "sine" if dgp == "sine" else 1., runtime, True)
    cfg["model"]["gate_type"] = "smooth_step"
    cfg["train"].update(epochs=1000, warmup=0, kl=1., forced_open=False)
    cfg.update(protocol=VERSION, spec=spec, gate="smooth_step width 1, outgoing, m>0",
               primary=["test signal R2", "TPR", "FP"], train_stream="CUDA default following initialize",
               diagnostic_seed=cfg["fit_seed"]+900001, diagnostic_draws=512,
               readout_seed=cfg["fit_seed"]+910001, readout="after update 1000, transformed once",
               clocks=CLOCKS, short="clip((step-40)/80,0,1)", full="t=0 including prediction",
               timing="train_s includes capture and updates, total_s through readout/scoring incl. checkpoint, "
                      "excl. data generation, final npz I/O. peak_mb is peak CUDA allocation in MiB")
    return cfg


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n",
                   encoding="utf8")
    tmp.replace(path)


def lock():
    return json.loads((DATA/"lock.json").read_text(encoding="utf8"))


def record(path):
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["row"]))


def records(stage):
    assert stage in STAGES
    return [record(p) for p in sorted((DATA/stage).glob("*/*/fit.npz"))]
