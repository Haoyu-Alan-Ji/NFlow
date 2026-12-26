"""Joint IAF A. The affine checkpoint format and the original BNN stay unchanged."""
from itertools import groupby

import torch
from torch import nn

from Python.bnn.flow import AffineIAFLayer, _Reorder
from Python.bnn.model import Decoder
from Python.bnn.train import initialize
from ..finetune.engine import FIXED, layout_for
from ..msi_bnn.conditioners import degrees


_MATRIX = [
    ("01", "三层普通循环", "UVT VTU TUV", []),
    ("02", "三层末层调整", "UVT VTU TUV", [3]),
    ("03", "四层同序普通对照", "UVT VTU TUV TUV", []),
    ("04", "四层末层调整", "UVT VTU TUV TUV", [4]),
    ("05", "六层原循环普通锚点", "UVT VTU TUV UVT VTU TUV", []),
    ("06", "六层原循环末层调整", "UVT VTU TUV UVT VTU TUV", [6]),
    ("07", "六层全排列交替顺序普通对照", "VUT UTV TVU UVT VTU TUV", []),
    ("08", "六层全排列交替顺序末层调整", "VUT UTV TVU UVT VTU TUV", [6]),
    ("09", "六层全排列交替调整", "VUT UTV TVU UVT VTU TUV", [2, 4, 6]),
    ("10", "六层全排列连续顺序普通对照", "VUT VTU TVU UVT UTV TUV", []),
    ("11", "六层全排列连续调整", "VUT VTU TVU UVT UTV TUV", [4, 5, 6]),
]
CONFIGS = {i: dict(id=i, name=n, orders=o.split(), structured=s) for i, n, o, s in _MATRIX}
_ROLES = {"U": "U", "V": "V", "T": "tau"}
LAYOUT = layout_for([20, 20])


def validate(cfg):
    orders, enabled = cfg["orders"], cfg["structured"]
    if not orders or any(sorted(order) != ["T", "U", "V"] for order in orders):
        raise ValueError("Each ordering needs exactly U, V and T")
    if (any(type(i) is not int or not 1 <= i <= len(orders) for i in enabled)
            or sorted(set(enabled)) != list(enabled)):
        raise ValueError("Invalid one-based layer list")
    layers = {i-1 for i in enabled}
    if any(orders[i] not in ("UVT", "UTV", "TUV") for i in layers):
        raise ValueError("A structured layer requires U before V")
    if cfg["id"] in ("05", "06", "07", "08", "09", "10", "11"):
        expected = 4 if cfg["id"] in ("05", "06") else 3
        if (len(orders) != 6 or (expected == 3 and len(set(orders)) != 6)
                or any(sum(o.index(a) < o.index(b) for o in orders) != expected
                       for a, b in ("UV", "VT", "TU"))):
            raise ValueError("Incorrect directional counts")
    return layers


def set_boundary(made, cuts):
    # Original one-channel algorithm protects both ends of the uniform grid.
    grid = degrees(made.dim, made.hidden_units, cuts, "boundary")
    if any(grid.count(c) != 1 for c in cuts):
        raise ValueError("Expected one channel per role boundary")
    d = torch.tensor(grid, dtype=torch.long)
    coord = torch.arange(1, made.dim+1)
    prev = coord
    for h in made.hidden:
        h.set_mask(prev[None, :] <= d[:, None])
        prev = d
    made.output.set_mask(d[None, :] < coord.repeat(2)[:, None])


class GroupLayer(AffineIAFLayer):
    """Reuse the actual initialized MADE, keeping its head order and original RNG."""
    def __init__(self, layer, decoder, number):
        nn.Module.__init__(self)
        self.dim, self.scale_clip = layer.dim, layer.scale_clip
        self.conditioner = layer.conditioner
        self.register_buffer("permutation", layer.permutation)
        self.register_buffer("inverse_permutation", layer.inverse_permutation)
        self.layout = layout = decoder.layout
        self.gate_type, self.gate_scale = decoder.gate_type, decoder.gate_scale
        self.register_buffer("thresholds", decoder.thresholds.clone())
        self.number = number
        self.lam = nn.Parameter(self.conditioner.output.bias.new_zeros(()))
        perm = self.permutation.tolist()
        if (self.gate_type != "smooth_step" or self.gate_scale != 2.25
                or layout.dim != self.dim or layout.groups or layout.nodes != layout.sources):
            raise ValueError("Need the original nonoverlapping source-node groups and SmoothStep")
        sequence = ["U" if i < layout.J else "V" if i < layout.J+layout.G else "T" for i in perm]
        if "".join(k for k, _ in groupby(sequence)) not in ("UVT", "UTV", "TUV"):
            raise ValueError("Invalid layer permutation for group adjustment")
        idx = [i for group in layout.members for i in group]
        weights = [i for w, _ in layout.blocks for i in range(w.start, w.stop)]
        biases = [i for _, b in layout.blocks for i in range(b.start, b.stop)]
        if sorted(idx) != weights or sorted(idx+biases) != list(range(layout.J)):
            raise ValueError("Group indices must cover exactly the nonbias weights once")
        owner = [k for k, group in enumerate(layout.members) for _ in group]
        self.owner_of = dict(zip(idx, owner))
        # Gather the interleaved columns in member order. Each segment consists of
        # whole equal-size groups, so the per-draw reduction needs no atomic adds.
        self.segments = [(width, len(list(gs))) for width, gs in groupby(map(len, layout.members))]
        self.nw = len(idx)
        def register(name, values):
            self.register_buffer(name, self.permutation.new_tensor(values))
        register("idx", idx)
        register("owner", owner)
        register("packed", idx+biases)
        self.register_buffer("unpack", torch.argsort(self.packed))

    def heads(self, x):
        p, q = self.permutation, self.inverse_permutation
        s, m = self._params(_Reorder.apply(x, p, q))
        return _Reorder.apply(s, q, p), _Reorder.apply(m, q, p)

    def pack(self, x):
        return _Reorder.apply(x[:, :self.layout.J], self.packed, self.unpack)

    def group_sum(self, values):
        parts, start = [], 0
        for width, n in self.segments:
            stop = start + width*n
            parts.append(values[:, start:stop].reshape(len(values), n, width).sum(-1))
            start = stop
        return torch.cat(parts, dim=1)

    def scores(self, mu, sw, ubar):
        B = self.group_sum((mu * torch.exp(-2 * sw)) * ubar)
        C = self.group_sum(torch.expm1(-2 * sw) * ubar.square())
        return B, C, B - 0.5 * C

    def gates(self, y):
        # Same layout, thresholds and safe small-gap branches as the decoder.
        return Decoder.events(self, y)["gate"]

    @staticmethod
    def denominator(a, sw):
        a2 = a.square()
        return a2 + (1-a2)*torch.exp(2*sw)

    def forward(self, x, return_logdet=False, diagnostics=None):
        s, m = self.heads(x)
        bar = m + s.exp()*x
        packed_bar = self.pack(bar)
        mu, sw = self.pack(m)[:, :self.nw], self.pack(s)[:, :self.nw]
        _, _, delta = self.scores(mu, sw, packed_bar[:, :self.nw])
        vshift = self.lam * delta
        if diagnostics is not None:
            def rms(values):
                return float(values.detach().double().square().mean().sqrt())
            diagnostics.append(dict(layer=self.number, lam=float(self.lam.detach()),
                                    delta_rms=rms(delta), shift_rms=rms(vshift)))
        ubar, vbar, tau = bar.split((self.layout.J, self.layout.G, self.layout.R), dim=1)
        v = vbar + vshift
        gates = self.gates(torch.cat((ubar, v, tau), dim=1))
        a = gates.index_select(1, self.owner)
        D = self.denominator(a, sw)
        u = self.pack(x)[:, :self.nw]
        updated = a * mu / D + sw.exp() * u / D.sqrt()
        updated = torch.where(a == 0, u, torch.where(a == 1, packed_bar[:, :self.nw], updated))
        values = torch.cat((updated, packed_bar[:, self.nw:]), dim=1)
        result = torch.cat((_Reorder.apply(values, self.unpack, self.packed), v, tau), dim=1)
        # Two triangular steps, first fixing U and then fixing V', tau'.
        ld = s.sum(dim=1) - 0.5 * D.log().sum(dim=1)
        return (result, ld) if return_logdet else result

    def inverse(self, y, return_logdet=False):
        # Gates depend only on the two given output blocks. Reconstruct all
        # other quantities from the recovered *input* prefix in MADE order.
        gate = self.gates(y)
        J, G = self.layout.J, self.layout.G
        x, delta = torch.zeros_like(y), None
        for j in self.permutation.tolist():
            s, m = self.heads(x)
            sj, mj = s[:, j], m[:, j]
            if j in self.owner_of:
                a = gate[:, self.owner_of[j]]
                D = self.denominator(a, sj)
                value = (y[:, j] - a*mj/D) * D.sqrt() * torch.exp(-sj)
                value = torch.where(a == 0, y[:, j], value)
            else:
                if J <= j < J+G:
                    if delta is None:
                        mu, sw = self.pack(m)[:, :self.nw], self.pack(s)[:, :self.nw]
                        ubar = mu + sw.exp() * self.pack(x)[:, :self.nw]
                        _, _, delta = self.scores(mu, sw, ubar)
                    mj = mj + self.lam*delta[:, j-J]
                value = (y[:, j]-mj) * torch.exp(-sj)
            x = x.clone()
            x[:, j] = value
        if not return_logdet:
            return x
        _, ld = self(x, return_logdet=True)
        return x, -ld


def configure(net, cfg):
    """Install the supplied full order list, without consuming any initialization RNG."""
    structured = validate(cfg)
    flow = net.flow
    if flow.K != len(cfg["orders"]) or any(isinstance(l, GroupLayer) for l in flow.layers):
        raise ValueError("Expected a freshly initialized stack of the specified length")
    flow.orders, flow.structured = tuple(cfg["orders"]), tuple(cfg["structured"])
    for i, (layer, order) in enumerate(zip(flow.layers, flow.orders)):
        by_role = {k:flow._role_block(role, i) for k, role in _ROLES.items()}
        perm = torch.cat([by_role[k] for k in order])
        flow.orderings[i].copy_(perm)
        layer.permutation.copy_(perm)
        layer.inverse_permutation.copy_(torch.argsort(perm))
        b1 = len(by_role[order[0]])
        cuts = (b1, b1+len(by_role[order[1]]))
        set_boundary(layer.conditioner, cuts)
        if i in structured:
            flow.layers[i] = GroupLayer(layer, net.decoder, i+1)
    return net


def prepare(cfg, unit, x, y):
    if cfg != CONFIGS.get(cfg["id"]):
        raise ValueError("Not a frozen specification")
    net = initialize(x, y, LAYOUT, int(unit["init_seed"]), jitter=.05, flow_hidden_units=64,
                     flow_seed=int(unit["flow_seed"]), **dict(FIXED, K_flow=len(cfg["orders"])))
    return configure(net, cfg)


def transform(net, eps, diagnostics=None):
    q = net.q0
    z = q.loc[None, :] + torch.exp(q.raw_log_scale.clamp(-5., 2.))[None, :] * eps
    logq = q.log_prob(z)
    if diagnostics is None:
        xi, ld = net.flow(z, return_logdet=True)
    else:
        xi, ld = z, z.new_zeros(len(z))
        for layer in net.flow.layers:
            kw = {"diagnostics": diagnostics} if isinstance(layer, GroupLayer) else {}
            xi, logdet = layer(xi, return_logdet=True, **kw)
            ld = ld + logdet
    return xi, logq-ld
