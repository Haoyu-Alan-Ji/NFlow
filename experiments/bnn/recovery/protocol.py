"""Frozen matrix and provenance for the paired DSS-LVR recovery study."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..hidden_layers import engine as h, starts
from ..fit import ROOT, fingerprint

DATA = ROOT / "data/bnn/recovery"
RESULTS = ROOT / "results/bnn/recovery"
FIGURES = ROOT / "figures/bnn/recovery"
SHAPES, SEEDS, NS = h.SHAPES, h.SEEDS, (100, 2000)
BRANCHES = ("D", "M50", "P90", "M50_Global", "M50_Gate", "M50_Scale", "M50_Both",
            "M50_Gradual", "D_Gradual", "D_Unit", "D_CP", "M50_Unit", "M50_CP",
            "M50_Gradual_Unit", "M50_Gradual_CP")
STEPS = tuple(h.DENSE)
KEEP = (40, 80, 120, 1000)
PILOT = ("D", "M50_CP", "M50_Unit", "M50_Gradual")
PILOT_CASES = tuple((s, 812, n) for s in ("linear", "sin_product") for n in NS)
CASES = tuple((s, i, n) for s in SHAPES for i in SEEDS for n in NS)


def split(branch):
    assert branch in BRANCHES
    parts = branch.split("_")
    initial = parts[0]
    output = parts[-1] if parts[-1] in ("Unit", "CP") else "original"
    scheme = parts[1].lower() if len(parts) > 1 and parts[1] not in ("Unit", "CP") else "base"
    return initial, scheme, output


def folder(shape, seed, n):
    return DATA / shape / str(seed) / str(n)


def historical(n, branch):
    if n == 100 and branch in ("D", "M50", "P90"):
        return branch
    if n == 2000 and branch == "D":
        return "N2000"
    return None


def runtime():
    r = h.version()
    for name in ("protocol", "rates", "conditional", "diagnostics", "training", "run"):
        path = Path(__file__).with_name(name+".py")
        r["source_sha256"][path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return r


def load_case(shape, seed, n):
    base, ref, config = h.old_case(shape, seed)
    old = h.DATA/shape/str(seed)
    full = base if n == 100 else starts.extend(base, seed)
    raw = old if n == 100 else old/"N2000"
    if (raw/"data.npz").is_file():
        stored = h.read(raw/"data.npz")
        for key, arr in full.items():
            np.testing.assert_array_equal(arr, stored[key])
    assert len(full["train"]) == n and not set(full["train"]).intersection(full["test"])
    h.save_data(folder(shape, seed, n)/"data.npz", full)
    tr = full["train"]
    model = h.small.start_model(full["X"][tr], full["y"][tr], config)
    return full, ref, config, model


def model_hash(model):
    return fingerprint(*(h.as_array(p) for p in model.parameters()))


def cfg_for(branch, base, model, data, original, rt):
    n = len(data["train"])
    initial, scheme, output = split(branch)
    cfg = h.configuration(original, rt, "N2000" if n == 2000 else branch, data)
    for k in ("cap_seed", "cap_reference_size", "intervention_updates"):
        cfg.pop(k)
    cfg.update(branch=branch, n=n, layout=original["layout"], initial=initial, scheme=scheme,
               output=output, init_hash=model_hash(model), default_hash=model_hash(base),
               order_hash=fingerprint(h.as_array(model.flow.orderings)), history=historical(n, branch),
               readouts=STEPS, checkpoints=KEEP, diagnostic_rows=[100, n] if n>100 else [100],
               lr_window="1:120 x0.25; gradual restores linearly at 41:120",
               cp_window="t=0 at 0:40; (s-40)/80 at 41:119; 1 from 120",
               train_mode="32 paired joint draws; CUDA graph for forward/backward, ordinary Adam",
               eval_mode="500 shared base draws; CP counterfactual t=1 at every readout",
               source_head=original["runtime"]["head"], timing="CUDA synchronized seconds, fit archive IO excluded")
    return json.loads(json.dumps(cfg))
