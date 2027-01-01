"""The 2B offset acts on each input margin, before both readouts."""
import torch

from ..gh500.gates import FULL, HIDDEN_NATURAL, NATURAL, LayerDecoder as Original, schedule
from ..rwf_gating.gates import smooth


def cutoff(group):
    return .05 if group == "2B" else 0.


class LayerDecoder(Original):
    def __init__(self, layout, delta, activation, offset=0.):
        super().__init__(layout, delta, activation)
        if offset not in (0., .05):
            raise ValueError("Unregistered margin offset")
        self.offset = offset

    def get_extra_state(self):
        return self.activation, self.offset

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Wrong decoder or input offset")

    def events(self, xi):
        if self.offset == 0.:
            return super().events(xi)
        p = self.layout.widths[0]
        raw = xi[:, self.layout.J:-2] - xi[:, -2:].index_select(1, self.thresholds)
        margin = torch.cat((raw[:, :p] - self.offset, raw[:, p:]), 1)
        return dict(raw_margin=raw, margin=margin, active=margin > 0,
                    gate=smooth(margin, self.gate_scale, 1.))


def install(net):
    old = net.decoder
    if hasattr(old, "offset") or hasattr(net.flow, "translation"):
        raise ValueError("Interventions are exclusive")
    net.decoder = LayerDecoder(net.layout, old.gate_scale, old.activation, .05).to(net.X.device)
