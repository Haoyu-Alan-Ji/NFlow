"""Three readouts of the same transformed draws. Only X, noisy train and A responses enter."""
import math

import numpy as np
import torch

from ..depth_tuning import diagnostics as legacy
from ..depth_tuning.models import noise, transform
from .gates import FULL, NATURAL, schedule


READOUTS = ("full", "training", "natural")
ARCHIVE = ("probe_gates", "probe_amplitudes", "probe_training", "probe_b", "probe_loc")
LAYER_FIELDS = ("z_mean", "z_var", "z_q05", "z_q50", "z_q95",
                "h_mean", "h_var", "h_q05", "h_q50", "h_q95",
                "d_abs", "d_sq", "d_small", "relu_dead", "tanh_sat",
                "rank", "rank_rel", "rank_zero")


def indices(n):
    # Deterministic zero-based rows within the training split, identical for every fit.
    m = min(n, 128)
    return [i*n//m for i in range(m)]


def derivative(name, z, h):
    if name == "R":
        return (z > 0).to(z.dtype)
    if name == "T":
        return 1-h.square()
    if name == "S":
        p = z.sigmoid()
        return p*(1 + z*(1-p))
    if name == "G":
        return .5*(1 + torch.erf(z/math.sqrt(2.))) + z*torch.exp(-.5*z.square())/math.sqrt(2*math.pi)
    raise ValueError("Unknown activation")


def participation(h):
    """Average draw-wise participation ratios, excluding zero covariance draws."""
    x = h.double()
    x = x-x.mean(1, keepdim=True)
    # Both numerator and denominator scale quadratically in the covariance.
    gram = x.transpose(1, 2) @ x
    trace = gram.diagonal(dim1=1, dim2=2).sum(1)
    norm = gram.square().sum((1, 2))
    ok = norm > 0
    rank = (trace[ok].square()/norm[ok]).mean()
    return rank, rank/h.shape[-1], (norm == 0).double().mean()


def layer_stats(name, z, h):
    """Quantiles are pooled across draws, selected rows and units within one layer."""
    result = {}
    for prefix, values in (("z", z), ("h", h)):
        var, mean = torch.var_mean(values.double(), unbiased=False)
        result[prefix+"_mean"] = mean
        result[prefix+"_var"] = var
        quantiles = np.quantile(values.detach().cpu().numpy(), [.05, .5, .95])
        for q, value in zip(("05", "50", "95"), quantiles, strict=True):
            result[f"{prefix}_q{q}"] = float(value) if math.isfinite(value) else None
    d = derivative(name, z, h).double()
    result.update(d_abs=d.abs().mean(), d_sq=d.square().mean(), d_small=(d.abs() < .01).double().mean(),
                  relu_dead=(h == 0).all(1).double().mean() if name == "R" else None,
                  tanh_sat=(h.abs() > .99).double().mean() if name == "T" else None)
    result["rank"], result["rank_rel"], result["rank_zero"] = participation(h)
    return result


def _predict(net, xi, xa, ya, xb, amps, block):
    """Score on all rows. Only the hidden representation diagnostics use a fixed subsample."""
    rows = torch.tensor(indices(len(net.X)), device=net.X.device)
    captured = [([], []), ([], [])]

    def collect(i, z, h):
        captured[i][0].append(z.index_select(1, rows))
        captured[i][1].append(h.index_select(1, rows))

    train, a, b = [], [], []
    for part, gates in zip(xi.split(block), amps.split(block), strict=True):
        train.append(net.decoder.decode(net.X, part, gates, collect))
        a.append(net.decoder.decode(xa, part, gates))
        b.append(net.decoder.decode(xb, part, gates))
    out = {}
    for i, (z, h) in enumerate(captured, 1):
        stats = layer_stats(net.decoder.activation, torch.cat(z), torch.cat(h))
        out.update({f"h{i}_{k}": v for k, v in stats.items()})
    train, a = torch.cat(train), torch.cat(a)
    legacy._prediction(out, "train", train, net.y)
    legacy._prediction(out, "a", a, ya)
    out["gap"] = out["a_mse"]-out["train_mse"]
    out["ell_per_n"] = -.5*((train-net.y[None]).square().mean()+math.log(2*math.pi))
    return torch.cat(b).mean(0), out, train.mean(0), a.mean(0)


@torch.no_grad()
def inspect_draws(net, xa, ya, xb, xi, logq, policy, step, block, updates):
    """Deduplicate equal policies while keeping all three labels and their ordering."""
    out = dict(step=step, probe_draws=len(xi), force_x=policy.force_x, force_h=policy.force_h, **updates)
    event = net.decoder.events(xi)
    active, gate = event["active"], event["gate"]
    training = net.decoder.amplitudes(event, policy)
    legacy._gates(out, net, xi)
    for i, amps in enumerate(net.decoder.by_layer(training)):
        out[("x" if not i else f"h{i}")+"_training_amp"] = amps.mean()
    out["path_density"] = net.decoder.paths(xi).mean()
    out["hidden_density"] = out["hidden_paths"]/math.prod(net.layout.widths[1:-1])
    full = _predict(net, xi, xa, ya, xb, torch.ones_like(gate), block)
    natural = _predict(net, xi, xa, ya, xb, gate, block)
    current = full if policy.full else natural if policy == NATURAL else _predict(
        net, xi, xa, ya, xb, training, block)
    results = (full, current, natural)
    for prefix, (_, stats, _, _) in zip(("forced_", "training_", ""), results, strict=True):
        out.update({prefix+k: v for k, v in stats.items()})
    out["ell_per_n"] = out["training_ell_per_n"]
    out["kl_per_n"] = (logq-net.log_prior(xi)).mean()/len(net.X)
    out["elbo_per_n"] = out["ell_per_n"]-out["kl_per_n"]
    w = net.layout.blocks[0][0]
    loc = net.q0.loc[w]
    out["loc_rms"] = legacy._rms(loc)
    values = (active, gate, training, torch.stack([r[0] for r in results]), loc)
    return legacy._scalars(out), values, natural[2], natural[3], event["margin"]


@torch.no_grad()
def checkpoint(net, unit, cfg, xa, ya, xb, step, pilot, updates, save_xi):
    eps = noise(net, unit, "diagnostic", legacy.PROBE_DRAWS)
    xi, logq = transform(net, eps)
    out, values, *_ = inspect_draws(net, xa, ya, xb, xi, logq, schedule(cfg, step, pilot), step, len(xi), updates)
    raw = {k: v.cpu().numpy().copy() for k, v in zip(ARCHIVE, values, strict=True)}
    if save_xi:
        raw[f"xi_{step}"] = xi.cpu().numpy()
    return out, raw
