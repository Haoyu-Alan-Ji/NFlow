"""The prediction network's two hidden activations and likelihood-only gate interventions."""
import torch
from torch.nn import functional as F

from ..rwf_gating.gates import Policy, FULL, NATURAL, LayerDecoder as SourceDecoder
from . import design


def schedule(cfg, step, pilot=False):
    if not 0 <= step <= (design.PILOT_STEPS if pilot else 2000):
        raise ValueError("Unexpected step")
    warm, delayed = design.PILOT_DIFF[:2] if pilot else (225, 375)
    if cfg["warmup"] != 225 or cfg["gate"] not in ("G0", "GX", "GH"):
        raise ValueError("Unknown gate schedule")
    if step <= warm:
        return FULL
    if step <= delayed:
        return Policy(force_x=cfg["gate"] == "GH", force_h=cfg["gate"] == "GX")
    return NATURAL


def activate(name, z):
    if name == "R":
        return F.relu(z)
    if name == "T":
        return torch.tanh(z)
    if name == "S":
        return F.silu(z)
    if name == "G":
        return F.gelu(z, approximate="none")
    raise ValueError("Unknown prediction activation")


class LayerDecoder(SourceDecoder):
    """Preserve identity slabs, source multiplication and the historical matmul order."""
    def __init__(self, layout, delta, activation):
        super().__init__(layout, delta)
        if len(layout.blocks) != 3 or activation not in ("R", "T", "S", "G"):
            raise ValueError("Expected two hidden layers with one shared activation")
        self.activation = activation

    def get_extra_state(self):
        return self.activation

    def set_extra_state(self, state):
        if state != self.activation:
            raise ValueError("Cannot restore a model with a different prediction activation")

    def decode(self, x, xi, amps, inspect=None):
        slabs = self._slabs(xi)
        h = x[None].expand(len(xi), -1, -1)
        for i, ((_, bias), gate) in enumerate(zip(self.layout.blocks, self.by_layer(amps), strict=True)):
            h = h * gate[:, None, :]
            z = torch.bmm(h, self._weights(slabs, i).transpose(1, 2)) + slabs[:, None, bias]
            if i == 2:
                return z[..., 0]
            h = activate(self.activation, z)
            if inspect is not None:
                inspect(i, z, h)

    def forward(self, X, xi, force_all_on=False, *, policy=None):
        # The original objective passes its likelihood policy as force_all_on.
        if policy is None:
            policy = (force_all_on if isinstance(force_all_on, Policy)
                      else FULL if force_all_on else NATURAL)
        return self.decode(X, xi, self.amplitudes(self.events(xi), policy))
