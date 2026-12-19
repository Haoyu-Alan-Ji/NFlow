"""Check the stored models, predictions, score arithmetic and paired streams without fitting."""
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import numpy as np

from Python.bnn.model import BNN
from ..run import read
from ..fit import fingerprint
from . import engine as e, design
from .study import folder, choices


@torch.no_grad()
def check_model(dest, data, method):
    rec = read(dest/"fit.npz")
    cfg = json.loads(rec["config"])
    model = BNN.load(dest/"epoch1000.pt", "cuda")
    assert (model.decoder.gate_type, model.decoder.gate_scale) == ("smooth_step", 1.)
    assert model.layout.widths == (data["X"].shape[1], 20, 20, 1)
    assert model.flow.K == 6 and cfg["train"]["warmup"] == 0
    assert rec["trace"].shape == (1000, 2) and np.isfinite(rec["trace"]).all()
    np.testing.assert_array_equal(rec["steps"], e.STEPS)
    np.testing.assert_array_equal(model.X.cpu(), data["X"][data["train"]])
    np.testing.assert_array_equal(model.y.cpu(), data["y"][data["train"]])
    xi, _ = e.diagnostic_draws(model, cfg)
    np.testing.assert_array_equal(xi.cpu(), rec["xi"])
    decoder = model.decoder
    test = data["test"]
    pred = decoder(torch.as_tensor(data["X"][test], device="cuda"), xi).mean(0).cpu().numpy()
    np.testing.assert_array_equal(rec["pred"][-1], pred)
    events = decoder.events(xi)
    np.testing.assert_array_equal(events["gate"].mean(0).cpu(), rec["group_gate"][-1])
    layers = decoder.by_layer(events["active"])
    np.testing.assert_array_equal(layers[0].float().mean(0).cpu(), rec["pip"][-1])
    paths = torch.stack([block.any(1) for block in layers]).all(0)
    np.testing.assert_allclose((~paths).float().mean().cpu(), rec["no_path"][-1])
    truth = data["signal"][test].astype(float)
    sse = np.sum((truth-rec["pred"])**2, axis=1)
    sst = np.sum((truth-truth.mean())**2)
    np.testing.assert_allclose(rec["sse"], sse)
    np.testing.assert_allclose(rec["sst"], sst)
    np.testing.assert_allclose(rec["r2"], 1-sse/sst, atol=1e-14)
    np.testing.assert_allclose(rec["mse"], sse/25)
    np.testing.assert_allclose(rec["y_mse"], ((data["y"][test].astype(float)-rec["pred"])**2).mean(1))
    np.testing.assert_array_equal(rec["n_selected"], (rec["pip"] > .5).sum(axis=1))
    assert rec["start_rng"] != rec["end_rng"]
    if method == "Default":
        assert rec["changed"] == 0 and rec["base_hash"] == rec["init_hash"]
    else:
        donor = read(dest/"score.npz")
        assert donor["train_hash"] == cfg["train_hash"]
        a = donor["score"]
        if method == "Nonparametric":
            np.testing.assert_array_equal(a, donor["s"])
            np.testing.assert_allclose(donor["D"], np.maximum(donor["G"],
                                       np.nanmax(donor["G_conditional"], axis=1)))
            u = (1+(donor["D_perm"] >= donor["D"][:, None]).sum(axis=1))/100
            np.testing.assert_array_equal(donor["u"], u)
            np.testing.assert_allclose(a, np.where(donor["D"] > 0, np.maximum(0, 1-u/.10), 0))
        else:
            np.testing.assert_array_equal(a, donor["rho"])
            assert donor["em_iterations"] == 30 and donor["restarts"] == 1
        expected = rec["p0"] if np.ptp(a) == 0 else np.clip(rec["p0"]+.8*(a-a.mean()), .1, .9)
        np.testing.assert_allclose(rec["pip"][0], expected, atol=5e-8, rtol=0)
        if np.ptp(a) == 0:
            assert rec["changed"] == 0 and rec["base_hash"] == rec["init_hash"]
    return rec["base_hash"], rec["start_rng"], rec["end_rng"], fingerprint(rec["p0"])


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    for stage in ("A1", "A2", "A3", "B"):
        start = e.clock("cuda")
        count = 0
        for shape in (choices() if stage == "B" else design.SHAPES[stage]):
            for seed in (e.SEEDS_B if stage == "B" else e.SEEDS_A):
                loc = folder(stage, shape, seed)
                data = read(loc/"data.npz")
                for k, v in design.generate(stage, shape, seed).items():
                    np.testing.assert_array_equal(data[k], v)
                methods = e.METHODS if stage == "B" else ("Default",)
                assert len({check_model(loc/m, data, m) for m in methods}) == 1
                count += len(methods)
        print(f"{stage}: verified {count} models and 25-point predictions in {e.clock('cuda')-start:.2f}s")


if __name__ == "__main__":
    main()
