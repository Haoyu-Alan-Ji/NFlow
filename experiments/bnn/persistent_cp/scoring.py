"""CPU readout of the same transformed draws for prediction and selection."""

import numpy as np
import torch

from Python.bnn.metrics import recovery, selection
from Python.bnn.model import Decoder
from ..fit import CONSTANT_SD, LAYOUT, THRESHOLD


PRODUCT_PAIRS = tuple((j, j + 1) for j in range(0, 10, 2))
SINE_PAIRS = PRODUCT_PAIRS + ((0, 2),)


@torch.no_grad()
def score(data, xi, chunk=64):
    """Score already transformed draws on the CPU. Never reapply the CP map."""
    draws = torch.as_tensor(xi, device="cpu")
    if draws.ndim != 2 or draws.shape[1] != LAYOUT.dim or not len(draws):
        raise ValueError("Expected one complete latent vector per posterior draw")
    if not torch.isfinite(draws).all():
        raise FloatingPointError("Non-finite final draw")
    decoder = Decoder(LAYOUT, gate_type="smooth_step", gate_scale=1.)
    idx = data["test_idx"]
    x = torch.as_tensor(data["X"][idx], device="cpu", dtype=draws.dtype)
    pred = torch.cat([decoder(batch, draws).mean(0, dtype=torch.float64)
                      for batch in x.split(chunk)]).numpy()
    if not np.isfinite(pred).all():
        raise FloatingPointError("Non-finite posterior mean prediction")
    fit = recovery(data["signal"][idx], pred)
    pred_sd = float(pred.std(ddof=0))

    inputs, h1, h2 = [a.numpy() for a in decoder.by_layer(decoder.events(draws)["active"])]
    pip = inputs.mean(0)
    truth = data["feature_true"].astype(bool)
    chosen = pip > THRESHOLD
    sel = selection(pip, truth, threshold=THRESHOLD)
    tp = int((chosen & truth).sum())
    fp = int((chosen & ~truth).sum())
    pairs = PRODUCT_PAIRS if "shares" in data else SINE_PAIRS
    joint = np.array([(inputs[:, i] & inputs[:, j]).mean() for i, j in pairs])
    both = np.array([chosen[i] and chosen[j] for i, j in pairs], dtype=bool)
    paths = decoder.paths(draws).numpy()
    n1, n2 = float(h1.sum(1).mean()), float(h2.sum(1).mean())
    return dict(
        r2=float(fit["r2"]), mse=float(fit["mse"]), test_pred=pred,
        test_y_mse=float(np.mean((pred - data["y"][idx])**2)), pred_sd=pred_sd,
        negative=int(fit["r2"] < 0), near_constant=int(pred_sd < CONSTANT_SD),
        tp=tp, fn=int(truth.sum()) - tp, fp=fp, tpr=float(sel["tpr"]), fpr=float(sel["fpr"]),
        fdp=float(sel["fdp"]), n_selected=int(sel["n_selected"]), selected=sel["selected"],
        exact=int(np.array_equal(chosen, truth)), all_selected=int(chosen.all()),
        empty=int(not chosen.any()), first4_recall=float(chosen[:4].mean()),
        last6_recall=float(chosen[4:10].mean()), first4_only=int(chosen[:4].all() and not chosen[4:].any()),
        pip=pip, hidden_pip=np.r_[h1.mean(0), h2.mean(0)], joint=joint, pair_selected=both,
        x_open=float(inputs.sum(1).mean()), h1=n1, h2=n2, hidden=n1+n2,
        h1_selected=int((h1.mean(0) > THRESHOLD).sum()), h2_selected=int((h2.mean(0) > THRESHOLD).sum()),
        h1_sparsity=1 - n1/h1.shape[1], h2_sparsity=1 - n2/h2.shape[1],
        sparsity=1 - (n1+n2)/(h1.shape[1] + h2.shape[1]),
        path_density=float(paths.mean(dtype=np.float64)), no_path=float((paths == 0).mean()))
