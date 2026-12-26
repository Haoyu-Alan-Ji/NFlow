"""Score one final set of joint draws, using the original MLP runner's definitions."""
import numpy as np
import torch

from Python.bnn.model import Decoder
from Python.bnn.metrics import selection
from ..fit import CONSTANT_SD, LAYOUT, THRESHOLD


def recovery(signal, pred):
    # Python/bnn/fit_metrics.py at 79070b35: numpy float64 after the original torch mean.
    f = np.asarray(signal, dtype=float).reshape(-1)
    square = (np.asarray(pred, dtype=float).reshape(-1) - f)**2
    total = ((f - f.mean())**2).sum()
    return float(1. - square.sum()/max(total, 1e-12)), float(square.mean())


def weights(x, h1, h2):
    """Induced weights only. Scalar output, no biases in either count."""
    return x*h1 + h1*h2 + h2


@torch.no_grad()
def score(data, xi, gate_type, gate_scale, device=None):
    """Only post-training evaluation. Keep the gate formula and width used by this fit."""
    draws = torch.as_tensor(xi, device=device)
    if draws.ndim != 2 or draws.shape[1] != LAYOUT.dim or not len(draws):
        raise ValueError("Expected one full latent vector per joint draw")
    if not torch.isfinite(draws).all():
        raise FloatingPointError("Non-finite posterior draw")
    decoder = Decoder(LAYOUT, gate_scale=gate_scale, gate_type=gate_type).to(draws.device)
    x = torch.as_tensor(data["X"], device=draws.device, dtype=draws.dtype)
    train, test = data["train_idx"], data["test_idx"]
    # As in dss_runner.run, process the entire test split and all final draws together.
    test_pred = decoder(x[test], draws).mean(0).cpu().numpy()
    train_pred = torch.cat([decoder(chunk, draws).mean(0) for chunk in x[train].split(256)]).cpu().numpy()
    if not (np.isfinite(train_pred).all() and np.isfinite(test_pred).all()):
        raise FloatingPointError("Non-finite prediction")
    r2, mse = recovery(data["signal"][test], test_pred)
    train_r2, train_mse = recovery(data["signal"][train], train_pred)
    sd = float(test_pred.astype(float).std())

    inputs, h1, h2 = decoder.by_layer(decoder.events(draws)["active"])
    pip = inputs.float().mean(0).cpu().numpy()
    hidden = torch.cat((h1, h2), 1).float().mean(0).cpu().numpy()
    truth = np.asarray(data["feature_true"], dtype=bool)
    chosen = pip > THRESHOLD
    sel = selection(pip, truth, THRESHOLD)
    tp, fp = int((chosen & truth).sum()), int((chosen & ~truth).sum())
    n1, n2 = [int((block > THRESHOLD).sum()) for block in np.split(hidden, [h1.shape[1]])]
    # dparam thresholds the node PIPs first. Network and path densities keep the
    # entire draw aligned, including within-draw dependence between layers.
    dparam = weights(int(chosen.sum()), n1, n2) / weights(*LAYOUT.widths[:-1])
    edges = torch.cat([a.flatten(1) for a in decoder.edges(draws)], 1)
    density = float(edges.float().mean())
    paths = decoder.paths(draws)
    return dict(r2=r2, mse=mse, train_r2=train_r2, train_mse=train_mse,
                tp=tp, fn=int(truth.sum()) - tp, fp=fp, tpr=float(sel["tpr"]), fpr=float(sel["fpr"]),
                accuracy=float((chosen == truth).mean()), fdp=float(sel["fdp"]), n_selected=int(chosen.sum()),
                exact=int(np.array_equal(chosen, truth)), all_selected=int(chosen.all()), empty=int(not chosen.any()),
                first4_recall=float(chosen[:4].mean()), last6_recall=float(chosen[4:10].mean()),
                first4_only=int(chosen[:4].all() and not chosen[4:].any()),
                x_open=float(inputs.sum(1).double().mean()), h1=float(h1.sum(1).double().mean()),
                h2=float(h2.sum(1).double().mean()), h1_selected=n1, h2_selected=n2,
                dparam=dparam, network_density=density, path_density=float(paths.mean()),
                no_path=float((paths == 0).double().mean()), pred_sd=sd,
                near_constant=int(sd < CONSTANT_SD), negative=int(r2 < 0),
                pip=pip, hidden_pip=hidden, selected=sel["selected"],
                test_pred=test_pred, train_pred=train_pred, path_draws=paths.cpu().numpy())
