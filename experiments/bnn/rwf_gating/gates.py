"""Independent X/H likelihood gates. Events always come from natural margins."""
from dataclasses import dataclass
import math

import torch

from Python.bnn.model import Decoder
from ..u_init.heads import PILOT_SWITCH, PILOT_W


@dataclass(frozen=True)
class Policy:
    force_x: bool = False
    force_h: bool = False
    beta_x: float = 1.
    beta_h: float = 1.

    @property
    def full(self):
        return self.force_x and self.force_h


NATURAL = Policy()
FULL = Policy(True, True)


def schedule(cfg, step, pilot=False):
    """Last open steps are inclusive. The pilot compresses W/L/end to 3/5/6."""
    if not 0 <= step <= 2000:
        raise ValueError("Invalid checkpoint")
    warm = cfg["warmup"]
    tx, th = cfg["t_x"], cfg["t_h"]
    duration = 275
    if pilot:
        edges = {warm: PILOT_W, warm+150: PILOT_W+2}
        tx, th = edges[tx], edges[th]
        warm = PILOT_W
        duration = PILOT_SWITCH - warm
    beta = .5**(1.-max(0., min(1., (step-warm)/duration)))
    return Policy(step <= tx, step <= th, beta if cfg["anneal_x"] else 1.,
                  beta if cfg["anneal_h"] else 1.)


def smooth(m, delta, beta):
    """Original safe endpoints, with a temperature on the interior logit only."""
    info = torch.finfo(m.dtype)
    edge = max(info.eps, math.sqrt(info.tiny))
    x = m.clamp(delta * edge, delta * (1 - edge))
    interior = torch.sigmoid(beta * (delta / (delta - x) - delta / x))
    return torch.where((m > 0) & (m < delta), interior, (m >= delta).to(m.dtype))


class LayerDecoder(Decoder):
    """Identity slabs and disjoint outgoing groups in the fixed Full model."""

    def __init__(self, layout, delta):
        super().__init__(layout, delta, gate_type="smooth_step")
        if not self.dense_nodes or layout.groups:
            raise ValueError("Layerwise gating requires one event for every source")

    def amplitudes(self, event, policy):
        if policy.full:
            return torch.ones_like(event["gate"])
        if policy == NATURAL:
            return event["gate"]
        p = self.layout.widths[0]

        def values(index, forced, beta):
            m = event["margin"][:, index]
            if forced:
                return torch.ones_like(m)
            if beta == 1.:
                return event["gate"][:, index]
            return smooth(m, self.gate_scale, beta)

        return torch.cat((values(slice(p), policy.force_x, policy.beta_x),
                          values(slice(p, None), policy.force_h, policy.beta_h)), dim=1)

    def decode(self, x, xi, amps, inspect=None):
        """Keep source multiplication and batched products in the reference order."""
        slabs = self._slabs(xi)
        h = x[None].expand(len(xi), -1, -1)
        for i, ((_, bias), gate) in enumerate(zip(self.layout.blocks, self.by_layer(amps), strict=True)):
            h = h * gate[:, None, :]
            z = torch.bmm(h, self._weights(slabs, i).transpose(1, 2)) + slabs[:, None, bias]
            if i == len(self.layout.blocks)-1:
                return z[..., 0]
            h = torch.relu(z)
            if inspect is not None:
                inspect(i, z, h)

    def forward(self, X, xi, force_all_on=False, *, policy=None):
        # Accept the original backward kernel's keyword while carrying a full
        # Policy instead of converting it to a bool at any call site.
        if policy is None:
            policy = (force_all_on if isinstance(force_all_on, Policy)
                      else FULL if force_all_on else NATURAL)
        if policy.full or policy == NATURAL:
            return super().forward(X, xi, force_all_on=policy.full)
        return self.decode(X, xi, self.amplitudes(self.events(xi), policy))
