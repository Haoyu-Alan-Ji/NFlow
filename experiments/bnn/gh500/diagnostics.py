"""Same-draw probes on every hidden layer, with training and A losses only."""
import math

import torch

from ..activation600.diagnostics import ARCHIVE, LAYER_FIELDS, READOUTS, indices, layer_stats
from ..depth_tuning import diagnostics as legacy
from ..depth_tuning.models import noise, transform
from .gates import NATURAL, schedule


def _predict(net, xi, xa, ya, xb, amps, block):
    """Score on all rows. Only the hidden representation diagnostics use a fixed subsample."""
    rows = torch.tensor(indices(len(net.X)), device=net.X.device)
    captured = [([], []) for _ in net.layout.widths[1:-1]]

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
    # Legacy unprefixed ELBO fields denote the training objective.
    out["natural_ell_per_n"] = out["ell_per_n"]
    out["kl_per_n"] = (logq-net.log_prior(xi)).mean()/len(net.X)
    for prefix in ("forced_", "training_", "natural_"):
        out[prefix+"elbo_per_n"] = out[prefix+"ell_per_n"]-out["kl_per_n"]
    out["ell_per_n"] = out["training_ell_per_n"]
    out["elbo_per_n"] = out["training_elbo_per_n"]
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
