"""Continue the fitted seed-400 K=64 RAT model at three fixed temperatures."""
import copy
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from highdim import PREFLIGHT, ROOT, archive_source, digest, load_model, readout


PARENT = ROOT / "data/ratflow/initialization_transfer_seed400/p_gt_n/mfvb_to_rat"
OUT = ROOT / "data/ratflow/fine_tuning_seed400/p_gt_n"
TEMPERATURES = {"continue_T100": .1, "continue_T060": .06, "continue_T025": .025}


def continue_fit(build, data, variant, tau):
    dest = OUT / variant
    if (dest / "fit.json").exists():
        return
    torch.manual_seed(400)
    model = load_model(build, data, 64)
    model.load_state_dict(torch.load(PARENT / "weights.pt", map_location="cpu", weights_only=True))
    model.generative_model.set_tau(tau)
    # The hard readout of the common initial state must reproduce the saved parent.
    beta0, mask0 = readout(model, 5000, 130400)
    with np.load(PARENT / "posterior.npz") as parent:
        np.testing.assert_array_equal(mask0.numpy(), parent["A"])
        np.testing.assert_allclose(beta0.numpy(), parent["B"], rtol=1.e-5, atol=2.e-6)
    torch.manual_seed(240400)
    lr, epochs = 5e-6, 200
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x = torch.from_numpy(data["X"][data["val"]]).double()
    y = torch.from_numpy(data["y"][data["val"]]).double()
    var = float(data["sigma2"])
    best = None
    trace = []
    start = time.perf_counter()
    for step in range(epochs+1):
        if step:
            optimizer.zero_grad(set_to_none=True)
            loss = model.neg_elbo(64)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
        if step % 25:
            continue
        beta, _ = readout(model, 512, 150400)
        ll = -.5*(math.log(2*math.pi*var) + (y[:, None]-x@beta.double().T).square()/var)
        val = (math.log(len(beta)) - ll.logsumexp(dim=1)).mean().item()
        trace.append(dict(step=step, validation_nll=val))
        if best is None or val < best[0]:
            best = val, step, copy.deepcopy(model.state_dict())
    model.load_state_dict(best[2])
    beta, active = readout(model, 5000, 130400)
    with tempfile.TemporaryDirectory(dir=OUT) as staging:
        stage = Path(staging)
        np.savez_compressed(stage/"posterior.npz", B=beta.numpy(), A=active.numpy(), pip=active.numpy().mean(axis=0))
        torch.save(best[2], stage/"weights.pt")
        pd.DataFrame(trace).to_csv(stage/"trajectory.csv", index=False)
        source = PREFLIGHT/"config/data/p_gt_n.npz"
        pm = json.loads((PARENT/"fit.json").read_text())
        record = dict(setting="p_gt_n", variant=variant, method="rat", device="cpu", threads=torch.get_num_threads(),
                      seed=400, split_seed=12345, training_seed=240400, draws=5000, posterior_seed=130400,
                      dataset=source.relative_to(ROOT).as_posix(), dataset_sha256=digest(source),
                      source_revision=pm["source_revision"], initialization="Full K64 MFVB-to-RAT checkpoint",
                      parent=(PARENT/"fit.json").relative_to(ROOT).as_posix(), parent_weight_sha256=digest(PARENT/"weights.pt"),
                      parent_epoch=pm["selected_epoch"], K=64, tau=tau, family="gaussian", sigma2=var,
                      prior=pm["prior"], model_config=pm["config"]["model_config"], optimizer="fresh Adam",
                      learning_rate=lr, grad_clip=3., elbo_samples=64, epochs=epochs,
                      checkpoint_rule="lowest validation predictive NLL at steps 0,25,...,200; first if tied",
                      validation_draws=512, validation_draw_seed=150400, validation_nll=best[0],
                      selected_epoch=best[1], fit_seconds=time.perf_counter()-start)
        (stage/"fit.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
        stage.rename(dest)
    print(variant, best[:2], flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(PREFLIGHT/"config/data/p_gt_n.npz") as pack:
        data = dict(pack)
    with tempfile.TemporaryDirectory() as code:
        archive_source(code)
        from Python.model import build_flow_vi
        from rebuttal27.runner import set_threads
        set_threads(2)
        for variant, tau in TEMPERATURES.items():
            continue_fit(build_flow_vi, data, variant, tau)
