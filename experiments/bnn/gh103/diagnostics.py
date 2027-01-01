"""Keep GH500 measurements and retain separately the base, flow and interventions."""
import torch

from ..depth_tuning.models import noise, transform
from ..gh500 import diagnostics as old
from ..gh500.engine import _readout
from . import latent
from .gates import schedule


ARCHIVE = (*old.ARCHIVE, "probe_raw_margin", "probe_effective_margin", "probe_flow_tail")


@torch.no_grad()
def checkpoint(net, unit, cfg, xa, ya, xb, step, pilot, updates, save_xi, high_seed):
    eps = noise(net, unit, "diagnostic", 64)
    with latent.before_translation(net) as recorded:
        xi, logq = transform(net, eps)
    if not (xi.isfinite().all() and logq.isfinite().all()):
        raise FloatingPointError("nonfinite_probe")
    out, values, _, _, margin = old.inspect_draws(
        net, xa, ya, xb, xi, logq, schedule(cfg, step, pilot), step, len(xi), updates)
    tail = xi[:, net.layout.J:]
    raw = net.decoder.events(xi).get("raw_margin", margin)
    out["latent"] = latent.summarize(net, tail, recorded[0], *values[:2], unit["diagnostic_seed"])
    if step in ((0, 3, 5, 6) if pilot else (0, 225, 375, 400)):
        out["high"] = latent.high(net, high_seed)
    values = (*values, raw, margin, recorded[0])
    arrays = {k: v.cpu().numpy().copy() for k, v in zip(ARCHIVE, values, strict=True)}
    if save_xi:
        arrays[f"xi_{step}"] = xi.cpu().numpy()
    return out, arrays


@torch.no_grad()
def readout(net, unit, xa, ya, xb, step):
    with latent.before_translation(net) as recorded:
        reason, arrays, final = _readout(net, unit, xa, ya, xb, step)
    if not reason:
        flow = torch.cat(recorded)
        xi = torch.as_tensor(arrays[f"xi_{step}"])
        event = net.decoder.events(xi)
        arrays["flow_tail"] = flow.numpy()
        arrays["effective_margin"] = arrays["gate_margin"]
        arrays["raw_margin"] = event.get("raw_margin", event["margin"]).numpy()
        final["final_check"]["latent"] = latent.summarize(
            net, xi[:, net.layout.J:], flow, event["active"], event["gate"], unit["final_seed"])
    return reason, arrays, final
