"""Offline signal recovery and hidden gates, using frozen 500-draw checkpoints.

Reuse the component-transfer Sobol grid, projection basis, and cross-scramble
estimator. In the assisted network no draw may be dropped for lack of a
raw-input path. Compute both readouts on the same hidden activations.
"""
import json

import numpy as np
import torch

from ..component_transfer import base, evaluate as previous
from ..fit import fingerprint
from ..poly_transfer import design, evaluate as polynomial, geometry
from ..recovery import projection_math as pm, projection_predict as pp

FIELDS = ("population_r2", "test_y_mse", "hidden_r2", "g4_pair", "g6_pair", "mixed8",
          "polynomial_exact_r2", "h1", "h2", "h1_selected", "h2_selected",
          "second_off", "first_only_off", "both_on")


def row(d):
    return {name: float(d[name]) if name in d else np.nan for name in FIELDS}


def nodes(dec, xi):
    """Use V > tau, including positive margins inside the smooth transition."""
    _, first, second = dec.by_layer(dec.events(xi)["active"])
    counts = torch.stack((first.sum(1), second.sum(1)), 1).cpu().numpy()
    pip = torch.cat((first, second), 1).double().mean(0).cpu().numpy()
    selected = (pip.reshape(2, -1) > .5).sum(1)
    h1, h2 = counts.mean(0)
    on1, on2 = (counts > 0).T
    return dict(hidden_pip=pip, hidden_counts=counts, h1=h1, h2=h2,
                h1_selected=selected[0], h2_selected=selected[1],
                second_off=(~on2).mean(), first_only_off=(on2 & ~on1).mean(),
                both_on=(on2 & on1).mean())


def _complex(shape, groups, alpha, c, a):
    # Keep signed, per-scramble moments. Only the requested supports enter
    # the secondary scores, while population R2 uses all prediction errors.
    gains = pm.statistics(a, c)[1:]
    out = dict(groups=groups, alpha=alpha, c=c, a=a)
    if shape == "sin_product":
        pair = np.count_nonzero(alpha, 1) == 2
        for degree in (4, 6):
            mask = pair & (alpha.sum(1) == degree)
            out[f"g{degree}_pair"] = gains[mask].sum()
    elif shape == "mixed":
        target = np.zeros(20, dtype=bool)
        target[groups[7]] = True
        mask = ((alpha > 0) == target).all(1)
        out["mixed8"] = 8*gains[mask].sum()  # own variance = 2.25/8
    return out


def _metrics(loss, pred, y, formal):
    if loss.shape != (previous.R,) or pred.shape != y.shape:
        raise ValueError("Inconsistent integration or test set")
    if not all(np.isfinite(v).all() for v in (loss, pred, y)):
        raise FloatingPointError("Nonfinite integrated or test prediction")
    return dict(population_r2=1-loss.mean()/pm.VAR, test_y_mse=np.square(pred-y).mean(),
                loss=loss, test_pred=pred, test_y=y, points_each=previous.POINTS,
                sobol_seed=previous.FORMAL_SEED if formal else previous.DEV_SEED)


def _assisted_mean(comp, dec, draws, x, batch):
    """G is computed once per input block in double precision without intercept."""
    full, hidden = [], []
    for block in x.split(batch):
        g = comp.values(block).float()
        raw = block.float()
        total = block.new_zeros((2, len(block)), dtype=torch.float64)
        # Sum before dividing: the final draw chunk is shorter than 64.
        for chunk in draws.split(64):
            a, b = dec(raw, chunk, g, both=True)
            total[0].add_(a.sum(0, dtype=torch.float64))
            total[1].add_(b.sum(0, dtype=torch.float64))
        full.append(total[0]/len(draws))
        hidden.append(total[1]/len(draws))
    return torch.cat(full), torch.cat(hidden)


@torch.no_grad()
def score(data, teacher, xi, width, shape, assisted, device="cuda", formal=True):
    """Return scalar scores and supporting arrays, without advancing any RNG."""
    from . import model
    if str(data["shape"]) != shape:
        raise ValueError("Wrong shape for evaluation")
    device = torch.device(device)
    comp = model.components(teacher) if assisted else None
    k = len(comp.keys) if comp is not None else 0
    dec = model.decoder(width, k, device) if k else previous.decoder(width, device)
    draws = previous._draws(xi, dec, device)
    if not torch.isfinite(draws).all():
        raise FloatingPointError("Nonfinite joint draws")

    test = data["test"]
    xt = torch.as_tensor(data["X"][test], dtype=torch.float32, device=device)
    x, psi = previous._grid(formal, device)
    if k:
        # X is cast to float32 at network entry only. Preserve original
        # quadrature coordinates for the frozen Legendre expansion.
        x64 = torch.as_tensor(previous._inputs(formal), device=device)
        batch = 2048
        pred, _ = _assisted_mean(comp, dec, draws, xt, batch)
        origin = _assisted_mean(comp, dec, draws, x64.new_zeros(1, 20), batch)[0][0]
        mu, hidden = _assisted_mean(comp, dec, draws, x64, batch)
    else:
        pred = dec(xt, draws).double().mean(0)
        mu, origin = pp.mean_function(x, draws, dec)
        hidden = mu

    spec = design.components(data)
    f, _ = previous._truth(spec, formal)
    loss = np.square(mu.cpu().numpy().reshape(f.shape)-f).mean(1)
    hidden_loss = np.square(hidden.cpu().numpy().reshape(f.shape)-f).mean(1)
    if not np.isfinite(hidden_loss).all():
        raise FloatingPointError("Nonfinite hidden-only readout")
    result = _metrics(loss, pred.cpu().numpy(), data["y"][test], formal)
    result.update(nodes(dec, draws), hidden_loss=hidden_loss,
                  hidden_r2=1-hidden_loss.mean()/pm.VAR)
    if shape in ("sin_product", "mixed"):
        alpha, c = geometry.evaluation_basis(spec)
        a = polynomial._project(psi, mu, origin, spec)
        if not np.isfinite(a).all():
            raise FloatingPointError("Nonfinite Legendre moments")
        result.update(_complex(shape, data["groups"], alpha, c, a))
    return result


def reference(case, width, method):
    """Read an original teacher or 1,000-step network without fitting or resampling."""
    if method not in ("teacher", "component_hold", "plain"):
        raise ValueError(method)
    study, shape, _, _ = case
    folder = base.folder(case)
    root = folder/"scores"
    path = root/"teacher.npz" if method == "teacher" else root/f"w{width}"/(method+".npz")
    d = base.read(path)
    cfg, info = json.loads(d["config"]), json.loads(d["info"])
    result = _metrics(d["loss"], d["test_pred"], d["test_y"], study == "formal")
    if (tuple(cfg["case"]) != case or info["method"] != method
            or info["width"] != (0 if method == "teacher" else width)
            or result["points_each"] != d["points_each"] or result["sobol_seed"] != d["sobol_seed"]):
        raise ValueError(f"Inconsistent historical score {path}")
    if shape in ("sin_product", "mixed"):
        result.update(_complex(shape, d["groups"], d["alpha"], d["c"], d["a"]))
    if method == "teacher":
        result["polynomial_exact_r2"] = d["polynomial_exact_r2"]
    else:
        # The old score saved per-node PIPs but not the three joint states.
        key = "plain" if info["reused"] else method
        with np.load(folder/f"w{width}"/"bnn"/(key+".npz"), allow_pickle=False) as fit:
            xi = fit["xi"]
        if fingerprint(xi) != cfg["target"]:
            raise ValueError(f"Historical draws differ from {path}")
        dec = previous.decoder(width, "cpu")
        result.update(nodes(dec, previous._draws(xi, dec, "cpu")))
        np.testing.assert_allclose(result["hidden_pip"], d["hidden_pip"], atol=1e-15, rtol=0)
    return result
