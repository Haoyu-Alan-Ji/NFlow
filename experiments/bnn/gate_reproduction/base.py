"""Fixed original-budget experiment, independent of the earlier initialization studies."""
import hashlib
import json
import os
import subprocess

import numpy as np
import torch

from .. import fit
from ..fit import ROOT, LAYOUT

DATA = ROOT/"data/bnn/gate_reproduction"
RESULTS = ROOT/"results/bnn/gate_reproduction"
FIGURES = ROOT/"figures/bnn/gate_reproduction"
DEV = tuple(range(42101, 42109))
FORMAL = tuple(range(561, 581))
WIDTHS = (.5, 1., 1.5, 2., 2.5, 3.)
REQU, SMOOTH = "normalized_requ", "smooth_step"
PROTOCOL = "paired-original-budget-v1"


def setup():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    assert torch.cuda.is_available()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)+"\n",
                   encoding="utf8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def runtime():
    actual = fit.software("cuda")
    for name in ("base", "training", "scoring"):
        p = ROOT/f"experiments/bnn/gate_reproduction/{name}.py"
        actual["source_sha256"][p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    p = DATA/"runtime.json"
    if not p.exists():
        status = subprocess.check_output(["git", "-c", "core.quotepath=false", "status", "-suall"],
                                         cwd=ROOT, text=True, encoding="utf8")
        write_json(p, dict(tree=status.splitlines(), **actual))
    env = load(p)
    for k in actual.keys()-{"head"}:
        if actual[k] != env[k]:
            raise RuntimeError(f"Changed paired runtime or source {k}")
    return env


def config(env, dgp, seed, gate_type, gate_scale):
    assert dgp in ("sine", "product")
    assert (gate_type == REQU and gate_scale == 1.) or (gate_type == SMOOTH and gate_scale in WIDTHS)
    cfg = fit.config(seed, "sine" if dgp == "sine" else 1., env, True)
    cfg["model"].update(gate_type=gate_type, gate_scale=float(gate_scale))
    cfg.update(gate=gate_type, protocol=PROTOCOL, primary=["signal R2", "TPR", "FP", "path density"],
               train_stream="default CUDA after initialize; 2000 x 32, then 500 fresh draws",
               phases="likelihood all on at updates 1..300, natural gate from 301; no optimizer reset",
               timing="training seconds including shared warmup and graph capture, excluding checkpoint and scoring")
    return cfg


def lock():
    return load(DATA/"lock.json")


def record(path):
    with np.load(path) as z:
        return json.loads(str(z["row"]))


def records(stage):
    assert stage in ("main", "development", "transfer")
    return [record(p) for p in sorted((DATA/stage).glob("*/*/fit.npz"))]
