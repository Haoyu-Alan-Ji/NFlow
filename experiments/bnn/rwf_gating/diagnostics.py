"""Matched, read-only probes. B supplies inputs only. All variance estimates use ddof=0."""
import math

import torch

from ..depth_tuning import diagnostics as legacy
from ..depth_tuning.models import noise, transform
from .gates import FULL, NATURAL, schedule
from .rwf_model import coordinates


READOUTS = ("full", "training", "natural")
VARIANCE_FIELDS = ("draw", "signal", "total")
ROW_FIELDS = ("scale", "loc_norm", "loc_step", "loc_cos", "loc_initial_cos",
              "scale_step", "vector_step", "flow_norm", "flow_sd", "flow_loc_gap", "flow_loc_cos")
ARCHIVE = ("probe_gates", "probe_amplitudes", "probe_training", "probe_b",
           "probe_loc", "probe_flow_mean", "probe_flow_sd", "probe_rows", "probe_variance")


def _norm(x):
    return torch.linalg.vector_norm(x, dim=1)


def _cos(a, b):
    return legacy._ratio((a*b).sum(1), _norm(a)*_norm(b)).clamp(-1., 1.)


def _rows(net, old, initial, mean, sd):
    m, b, s = coordinates(net)
    if old is None:
        step = cosine = scale_part = vector_part = s.new_full(s.shape, math.nan)
    else:
        m0, b0, s0 = old
        shift = m - m0
        scale = torch.expm1(s-s0)[:, None] * m0
        vector = s.exp()[:, None] * (b-b0)
        if not torch.allclose(shift, scale + vector, atol=2.e-6, rtol=2.e-5):
            raise ValueError("Effective RWF increment is inconsistent with its coordinates")
        step, cosine = _norm(shift), _cos(m, m0)
        scale_part, vector_part = _norm(scale), _norm(vector)
    return torch.stack((s.exp(), _norm(m), step, cosine, _cos(m, initial),
                        scale_part, vector_part, _norm(mean), sd.mean(1), _norm(mean-m),
                        _cos(mean, m)), dim=1)


def variance(z):
    """Per neuron E_X Var_q, Var_X E_q, and an independently reduced joint variance."""
    z = z.double()
    draw, mean = torch.var_mean(z, dim=0, unbiased=False)
    within = draw.mean(0)
    between = mean.var(0, unbiased=False)
    total = z.var((0, 1), unbiased=False)
    if not torch.allclose(within+between, total, atol=1.e-9, rtol=1.e-7, equal_nan=True):
        raise ValueError("Preactivation variance identity failed")
    return torch.stack((within, between, total), dim=1)


def _intermediates(out, i, z, h):
    label = f"relu{i+1}"
    out[label+"_active"] = (h > 0).float().mean()
    out[label+"_dead"] = (h == 0).all(1).float().mean()
    if not i:
        out["variance"] = variance(z)


def _predict(net, xi, xa, ya, xb, amps):
    """Same first-layer preactivation as the decoder, including the row bias."""
    out = {}
    draws = net.decoder.decode(net.X, xi, amps, lambda *args: _intermediates(out, *args))
    legacy._prediction(out, "train", draws, net.y)
    legacy._prediction(out, "a", net.decoder.decode(xa, xi, amps), ya)
    out["gap"] = out["a_mse"] - out["train_mse"]
    out["ell_per_n"] = -.5 * ((draws-net.y[None]).square().mean() + math.log(2*math.pi))
    return net.decoder.decode(xb, xi, amps).mean(0), out.pop("variance"), out


@torch.no_grad()
def checkpoint(net, unit, cfg, xa, ya, xb, step, pilot, updates, old, initial, save_xi):
    eps = noise(net, unit, "diagnostic", legacy.PROBE_DRAWS)
    xi, logq = transform(net, eps)
    policy = schedule(cfg, step, pilot)
    out = dict(step=step, probe_draws=len(eps), force_x=policy.force_x, force_h=policy.force_h,
               beta_x=policy.beta_x, beta_h=policy.beta_h, **updates)
    event = net.decoder.events(xi)
    active, gate = event["active"], event["gate"]
    training = net.decoder.amplitudes(event, policy)
    legacy._gates(out, net, xi)
    for i, amps in enumerate(net.decoder.by_layer(training)):
        out[("x" if not i else f"h{i}")+"_training_amp"] = amps.mean()
    out["path_density"] = net.decoder.paths(xi).mean()
    out["hidden_density"] = out["hidden_paths"]/math.prod(net.layout.widths[1:-1])
    # The all-open and post-annealing phases each have only two distinct forwards.
    full = _predict(net, xi, xa, ya, xb, torch.ones_like(gate))
    natural = _predict(net, xi, xa, ya, xb, gate)
    current = full if policy.full else natural if policy == NATURAL else _predict(
        net, xi, xa, ya, xb, training)
    results = (full, current, natural)
    for prefix, (_, _, stats) in zip(("forced_", "training_", ""), results, strict=True):
        out.update({prefix+k: v for k, v in stats.items()})
    out["ell_per_n"] = out["training_ell_per_n"]
    out["kl_per_n"] = (logq-net.log_prior(xi)).mean()/len(net.X)
    out["elbo_per_n"] = out["ell_per_n"] - out["kl_per_n"]
    w, _ = net.layout.blocks[0]
    p, h = net.layout.widths[:2]
    weights = xi[:, w].reshape(len(xi), h, p)
    loc = net.q0.loc[w].reshape(h, p)
    sd, mean = torch.std_mean(weights, dim=0, unbiased=False)
    ungated = torch.matmul(net.X, weights.transpose(1, 2))
    var = ungated.var(0, unbiased=False).mean(0)
    out.update(w1_flow_draw_sd=sd.mean(), w1_mean_rms=legacy._rms(mean),
               w1_mean_minus_loc_rms=legacy._rms(mean-loc), xw1_var=var.mean(),
               natural_pre1_var=natural[1][:, 0].mean(), training_pre1_var=current[1][:, 0].mean())
    for j, v in enumerate(var, 1):
        out[f"xw1_var_{j}"] = v
    rows = _rows(net, old, initial, mean, sd)
    out.update({key: rows[:, i].nanmean() for i, key in enumerate(ROW_FIELDS)})
    for label, (_, parts, _) in zip(READOUTS, results, strict=True):
        for i, name in enumerate(VARIANCE_FIELDS):
            out[f"{label}_pre1_{name}"] = parts[:, i].mean()
    raw = (active, gate, training, torch.stack([r[0] for r in results]),
           loc, mean, sd, rows, torch.stack([r[1] for r in results], dim=1))
    arrays = {k: v.cpu().numpy().copy() for k, v in zip(ARCHIVE, raw, strict=True)}
    if save_xi:
        arrays[f"xi_{step}"] = xi.cpu().numpy()
    return legacy._scalars(out), arrays
