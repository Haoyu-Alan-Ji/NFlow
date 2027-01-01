"""Signed input offsets with the original GH likelihood policies and SmoothStep."""
from ..gh103.gates import LayerDecoder as OffsetDecoder
from ..gh500.gates import FULL, HIDDEN_NATURAL, NATURAL, schedule


class LayerDecoder(OffsetDecoder):
    """Reuse GH103's per-draw subtraction, including its exact L1 path at zero."""

    def __init__(self, layout, delta, activation, offset=0.):
        if offset not in (-.05, -.02, 0., .01, .02, .05, .10, .20):
            raise ValueError("Unregistered GH425 input cutoff")
        super().__init__(layout, delta, activation)
        self.offset = offset


def install(net, offset):
    old = net.decoder
    if hasattr(old, "offset") or hasattr(net.flow, "translation"):
        raise ValueError("Expected an unmodified L1 prefix")
    net.decoder = LayerDecoder(net.layout, old.gate_scale, old.activation, offset).to(net.X.device)
