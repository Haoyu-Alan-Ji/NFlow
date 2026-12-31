"""GH likelihood schedule and one predictive decoder for training, probes and replay."""
import torch

from ..activation600.gates import activate
from ..rwf_gating.gates import FULL, NATURAL, Policy, LayerDecoder as SourceDecoder
from . import design


HIDDEN_NATURAL = Policy(force_x=True)


def schedule(cfg, step, pilot=False):
    """The step ending a phase still uses that phase, including its post-update probe."""
    warm, release, end = design.boundaries(cfg, pilot)
    if cfg["gate"] != "GH" or not 0 <= step <= end:
        raise ValueError("Invalid GH schedule")
    if step <= warm:
        return FULL
    return HIDDEN_NATURAL if step <= release else NATURAL


class LayerDecoder(SourceDecoder):
    """Keep source products and bias addition in the activation600 order at every depth."""

    def __init__(self, layout, delta, activation):
        super().__init__(layout, delta)
        if len(layout.blocks) not in (3, 4) or activation not in ("S", "G"):
            raise ValueError("Expected two or three hidden layers with SiLU or GELU")
        self.activation = activation

    def get_extra_state(self):
        return self.activation

    def set_extra_state(self, state):
        if state != self.activation:
            raise ValueError("Cannot restore a different prediction activation")

    def decode(self, x, xi, amps, inspect=None):
        slabs = self._slabs(xi)
        h = x[None].expand(len(xi), -1, -1)
        for i, ((_, bias), gate) in enumerate(zip(self.layout.blocks, self.by_layer(amps), strict=True)):
            h = h * gate[:, None, :]
            z = torch.bmm(h, self._weights(slabs, i).transpose(1, 2)) + slabs[:, None, bias]
            if i == len(self.layout.blocks)-1:
                return z[..., 0]
            h = activate(self.activation, z)
            if inspect is not None:
                inspect(i, z, h)

    def forward(self, X, xi, force_all_on=False, *, policy=None):
        # The historical ELBO kernel passes a Policy via its force_all_on argument.
        if policy is None:
            policy = (force_all_on if isinstance(force_all_on, Policy)
                      else FULL if force_all_on else NATURAL)
        return self.decode(X, xi, self.amplitudes(self.events(xi), policy))
