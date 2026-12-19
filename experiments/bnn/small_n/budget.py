"""Secondary matched-time checks. Decisions use only observed costs."""
import hashlib
import json
from pathlib import Path

import torch
import numpy as np

from Python.bnn.model import BNN
from ..fit import fingerprint
from ..run import read, save
from . import engine as e
from .study import folder


def extra_steps(base, donor):
    cost = max(0., donor["donor_s"]+donor["transfer_s"]-base["transfer_s"])
    return round(cost/(base["updates_s"]/1000)), cost


def compare(shape, seed):
    dest = folder("B", shape, seed)
    data = read(dest/"data.npz")
    base = read(dest/"Default/fit.npz")
    state = dest/"Default/epoch1000.pt"
    cfg = json.loads(base["config"])
    device = cfg["runtime"]["device"]
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if e.runtime(device) != cfg["runtime"]:
        raise ValueError("Use the same code and runtime for matched-time comparisons")
    for method in e.METHODS[1:]:
        out = dest/"time"/(method+".npz")
        donor = read(dest/method/"fit.npz", skip=("xi",))
        steps, overhead = extra_steps(base, donor)
        if out.exists():
            prior = read(out, skip=("xi",))
            if (prior["extra"], prior["config"], prior["source"]) != (steps, base["config"], source):
                raise ValueError(f"Different previous time comparison {out}")
            continue
        start = e.clock(device)
        model = BNN.load(state, device)
        model.train()
        checkpoint = torch.load(state, map_location="cpu", weights_only=True)
        if (checkpoint["config"] != base["config"] or
                fingerprint(checkpoint["rng"].numpy()) != base["end_rng"]):
            raise ValueError("Mismatched Default continuation")
        opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
        opt.load_state_dict(checkpoint["opt"])
        if not all(st["step"].item() == 1000 for st in opt.state.values()):
            raise ValueError("Adam step mismatch")
        transform = e.flow_graph(model, cfg["train"])
        X_test = torch.as_tensor(data["X"][data["test"]], device=device)
        torch.cuda.set_rng_state(checkpoint["rng"])
        start_extra = e.clock(device)
        trace = e.updates(model, opt, cfg["train"], transform, steps)
        end_extra = e.clock(device)
        raw, xi = e.readout(model, X_test, cfg)
        end = e.clock(device)
        if not torch.isfinite(trace).all():
            raise FloatingPointError("Nonfinite continuation")
        result = e.assess(data, raw)
        save(out, **result, config=base["config"], source=source, extra=steps, overhead_s=overhead,
             load_and_capture_s=start_extra-start, extra_s=end_extra-start_extra,
             readout_s=end-end_extra, trace=trace.cpu().numpy(), xi=xi.cpu().numpy(),
             default_total_s=base["total_s"]-base["readout_s"]+end-start_extra,
             method_total_s=donor["total_s"], target_method=method)
        print(f"{shape} {seed} vs {method}: {steps} extra updates, "
              f"{overhead:.3f}s vs {end_extra-start_extra:.3f}s", flush=True)
