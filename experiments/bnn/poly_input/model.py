"""One Gaussian likelihood. Frozen teacher columns enter all three affine maps."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from Python.bnn.model import BNN, Layout
from ..component_transfer import network, structure
from ..component_transfer.training import _Wide
from ..recovery.training import PairedDecoder, accelerate
from .packed import pack

components = structure.Components


def features(teacher, x):
    return components(teacher).values(x)


@dataclass(frozen=True)
class AssistedLayout(Layout):
    k: int = 0

    @property
    def J(self):
        return super().J + self.k * sum(self.widths[1:])

    @property
    def auxiliary(self):
        return slice(super().J, self.J)


def layout(width, k):
    base = network.layout(width)
    if k < 0:
        raise ValueError("Negative feature count")
    return AssistedLayout(base.widths, base.R, base.r, k=k)


class Decoder(_Wide):
    def events(self, xi):
        if self.layout.widths[1] == 20:
            return PairedDecoder.events(self, xi)
        return super().events(xi)

    def forward(self, x, xi, g=None, *, both=False):
        if not self.layout.k:
            if g is not None and g.shape[1]:
                raise ValueError("Unexpected features")
            pred = super().forward(x, xi)
            return (pred, pred) if both else pred
        if g is None or g.shape != (len(x), self.layout.k) or g.requires_grad:
            raise ValueError("Expected fixed, intercept-free components")
        # One GEMM, shared design for every draw and destination layer.
        a = xi[:, self.layout.auxiliary].reshape(-1, self.layout.k)
        added = F.linear(a, g).view(len(xi), -1, len(x)).transpose(1, 2)
        a1, a2, direct = added.split(self.layout.widths[1:], dim=2)
        gates = self.by_layer(self.events(xi)["gate"])
        h = x.unsqueeze(0)
        for i, add in enumerate((a1, a2, None)):
            _, bias = self.layout.blocks[i]
            h = torch.bmm(h*gates[i][:, None, :], self._weights(xi, i).transpose(1, 2))
            h = h + xi[:, None, bias]
            if i < 2:
                h = F.relu(h + add)
        hidden = h[..., 0]
        full = hidden + direct[..., 0]
        return (full, hidden) if both else full


def decoder(width, k, device="cuda"):
    return Decoder(layout(width, k), gate_type="smooth_step").to(device)


def scales(energy):
    # Orthogonality: energy = E ||G||^2. Cap the initial variance contributed
    # by the new block at 0.02 per hidden preactivation, 0.01 at readout.
    if not math.isfinite(energy) or energy < 0:
        raise ValueError("Invalid feature energy")
    return tuple(max(math.exp(-5), .1 * math.sqrt(gain / max(1., energy)))
                 for gain in (2., 1.))


class Assisted(BNN):
    def log_likelihood(self, xi, X=None, y=None, *, g=None):
        if X is None:
            g = self.g
        return super().log_likelihood(xi, X, y, g=g)


@torch.no_grad()
def initialize(x, y, seed, width, g=None, energy=0., device="cuda"):
    """Preserve every original M50 Gaussian coordinate. Only A has new draws."""
    original = network.m50(x, y, seed, width, device)
    k = 0 if g is None else g.shape[1]
    if k == 0:
        if original.X.is_cuda:
            if width == 20:
                accelerate(original)
            else:
                original.decoder = _Wide(original.layout, gate_type="smooth_step").to(device)
        return original
    if len(x) != len(g) or energy <= 0:
        raise ValueError("Expected a nonempty teacher design with positive energy")
    spec = layout(width, k)
    cfg = network.settings(seed, width, device)
    torch.manual_seed(cfg["fit_seed"])
    model = Assisted(original.X.cpu(), original.y.cpu(), spec, **original.options)
    model.decoder = decoder(width, k, "cpu")
    pack(model.flow)
    model.to(device)
    model.register_buffer("g", torch.as_tensor(g, dtype=model.X.dtype, device=device).detach())
    j = original.layout.J
    for a, b in zip(model.q0.parameters(), original.q0.parameters()):
        a[:j].copy_(b[:j])
        a[spec.J:].copy_(b[j:])
    gen = torch.Generator(device=device).manual_seed(8100000+seed)
    model.q0.loc[spec.auxiliary].normal_(0., cfg["model"]["jitter"], generator=gen)
    hidden, output = scales(energy)
    logs = model.q0.raw_log_scale[spec.auxiliary]
    logs[:-k].fill_(math.log(hidden))
    logs[-k:].fill_(math.log(output))
    return model


def dimensions(net):
    d = net.layout.dim
    masks = [m.mask for m in net.flow.modules() if hasattr(m, "mask")]
    count = sum(p.numel() for p in net.flow.parameters())
    dead = sum(m.numel()-int(m.count_nonzero()) for m in masks)
    dense = 6*(d*128+128+128*128+128+2*d*129)
    return dict(k=getattr(net.layout, "k", 0), extra_weights=net.layout.J-net.layout.blocks[-1][0].stop,
                latent_dim=d, iaf_params=count, iaf_dense_params=dense, iaf_active=count-dead,
                total_params=sum(p.numel() for p in net.parameters()))
