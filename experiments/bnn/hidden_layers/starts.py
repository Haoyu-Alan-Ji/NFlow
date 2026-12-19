"""Paired hidden starts and nested sample extension for the archived A2 fits."""
from copy import deepcopy
from functools import lru_cache
import math

import torch
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, expit
from scipy.special import roots_legendre

from ..small_n import design, engine as e


TARGETS = {"P90": .90, "P99": .99, "P95A": .95, "P95B": .95}


def extend(data, seed):
    """Append independent training rows after the unchanged 125 archived rows."""
    if (data["X"].shape != (125, 20) or data["seed"] != seed or
            data["stage"] != "A2" or len(data["train"]) != 100 or len(data["test"]) != 25):
        raise ValueError("Expected the matching 100/25 A2 archive")
    shape, groups = str(data["shape"]), data["groups"]
    np.testing.assert_allclose(design.moments(shape), [data["raw_mean"], data["raw_var"]],
                               rtol=0, atol=1e-13)
    x_seed, noise_seed = seed+710000, seed+720000
    x = np.random.default_rng(x_seed).uniform(-2.5, 2.5, size=(1900, 20)).astype(np.float32)
    noise = np.random.default_rng(noise_seed).normal(size=len(x))
    parts = design.truth(shape, *(x[:, indices] for indices in groups.T)) / math.sqrt(len(groups))
    signal = parts.sum(axis=1).astype(np.float32)
    new = dict(X=x, noise=noise, parts=parts, signal=signal, y=(signal+noise).astype(np.float32))
    out = deepcopy(data)
    out.update({key: np.concatenate((data[key], values)) for key, values in new.items()})
    out.update(train=np.r_[data["train"], 125:2025], extra_x_seed=x_seed, extra_noise_seed=noise_seed,
               signal_var=out["signal"].var(dtype=float), component_var=out["parts"].var(axis=0))
    return out


def prior(branch):
    """Exact all-off probabilities under iid N(0,1), not the initialized q."""
    # Sharing with k switches means tau must be largest among k+1 iid draws.
    layer = 2.**-20 if branch == "Node" else 1/21
    both = layer**2 if branch in ("Layer", "Node") else 1/41
    either = 2*layer - both
    return dict(pip=.5, h1=layer, h2=layer, both=both, either=either,
                no_path=either+(1-either)/21)


def _base(model):
    loc = model.q0.loc.detach().double().cpu().numpy()
    sd = model.q0.raw_log_scale.detach().clamp(-5, 2).exp().double().cpu().numpy()
    return loc, sd


def _margins(model, loc, sd):
    layout = model.layout
    v = slice(layout.J+20, layout.J+60)
    t = layout.J + layout.G + np.array(layout.r[20:])-1
    return loc[v]-loc[t], np.hypot(sd[v], sd[t])


@lru_cache(None)
def _transition():
    x, w = roots_legendre(96)
    m = (x+1)/2
    return m, (w/2)*expit(1/(1-m)-1/m)


def initial(model):
    """Gaussian margin probabilities at the identity IAF, plus integrated gate means."""
    loc, sd = _base(model)
    a, d = _margins(model, loc, sd)
    off = ndtr(-a/d)
    on = ndtr((a-1)/d)
    grid, weights = _transition()
    density = np.exp(-.5*((grid-a[:, None])/d[:, None])**2)/(np.sqrt(2*np.pi)*d[:, None])
    gate = on+(weights*density).sum(axis=1)
    kl = .5*(loc**2 + sd**2 - 1 - 2*np.log(sd))
    t = model.layout.J + model.layout.G
    result = dict(kl=float(kl.sum()), hidden_kl=float(kl[t-40:t].sum()+kl[t+1:].sum()),
                  weight_sd=np.array([sd[w].mean() for w, _ in model.layout.blocks]))
    for name, values in dict(margin=a, sd=d, pip=ndtr(a/d), off=off, transition=1-off-on,
                             on=on, gate=gate).items():
        result[name] = values
        result[name+"_layers"] = values.reshape(2, 20).mean(axis=1)
        result[name+"_mean"] = float(values.mean())
    return result


def _scale(log_sd, factor):
    if not 0 < factor < math.inf:
        raise ValueError("Invalid initial scale multiplier")
    updated = log_sd.clamp(-5, 2) + math.log(factor)
    if not torch.equal(updated, updated.clamp(-5, 2)):
        raise ValueError("Requested scale would be clipped by q0")
    log_sd.copy_(updated)


@torch.no_grad()
def build(base, branch, cfg):
    """Start from D. Only the two resized IAFs require new conditioners."""
    layout = base.layout
    if (layout.widths != (20, 20, 20, 1) or layout.r != (1,)*20+(2,)*40 or
            layout.R != 2 or layout.nodes != layout.sources):
        raise ValueError("Expected the original dense A2 layout")
    t = layout.J + layout.G
    if branch in ("Layer", "Node"):
        r = (2,)*20 + (3,)*20 if branch == "Layer" else tuple(range(2, 42))
        new_cfg = dict(cfg, layout=dict(cfg["layout"], R=max(r), r=(1,)*20 + r))
        model = e.start_model(base.X, base.y, new_cfg)
        for name in ("loc", "raw_log_scale"):
            old, new = getattr(base.q0, name), getattr(model.q0, name)
            new[:t+1].copy_(old[:t+1])
            new[t+1:].copy_(old[t+1])
        return model
    model = deepcopy(base)
    if branch in ("D", "N2000"):
        return model
    q = model.q0
    if branch == "SmallW":
        for w, _ in layout.blocks:
            _scale(q.raw_log_scale[w], .5)
        return model
    a, d = _margins(model, *_base(model))
    if branch == "M50":
        shift = .5 - a.mean()
    elif branch in TARGETS:
        shift = brentq(lambda b: ndtr((a+b)/d).mean()-TARGETS[branch], -10, 10)
    else:
        raise ValueError(f"Unknown start {branch}")
    q.loc[t+1].sub_(float(shift))
    if branch == "P95B":
        # Up to here this is the identical float32 P95A state. The input
        # threshold t between the two scaled slices stays at its D value.
        a95, _ = _margins(model, *_base(model))
        factor = .5 / a95.mean()
        for coords in (slice(t-40, t), slice(t+1, t+2)):
            _scale(q.raw_log_scale[coords], factor)
            q.loc[coords].mul_(float(factor))
    return model
