"""DSS-LVR for dense MLPs. All indices except the paper's r are zero-based."""
from dataclasses import asdict, dataclass
from functools import cached_property
import math
from numbers import Integral

import torch
from torch import nn
import torch.nn.functional as F

from .flow import NBase, StackedIAF


def _index(i, low, high, name):
    if isinstance(i, bool) or not isinstance(i, Integral) or not low <= i < high:
        raise ValueError(f"{name} must be an integer in [{low}, {high})")
    return int(i)


@dataclass(frozen=True)
class Layout:
    """Order groups by selected (layer, node), then additional scalar groups.

    Flatten U as output intercept, W1, b1, ..., Wout, in row-major order.
    nodes=None selects every source. Use nodes=() for scalar groups alone.
    """
    widths: tuple
    R: int
    r: tuple
    nodes: tuple | None = None
    groups: tuple = ()

    def __post_init__(self):
        def set_field(name, value):
            object.__setattr__(self, name, value)

        set_field("widths", tuple(_index(w, 1, math.inf, "width") for w in self.widths))
        if len(self.widths) < 2:
            raise ValueError("Need input and output dimensions")
        nodes = self.sources if self.nodes is None else self.nodes
        selected = []
        for layer, node in nodes:
            l = _index(layer, 0, len(self.widths)-1, "layer")
            selected.append((l, _index(node, 0, self.widths[l], "node")))
        if len(set(selected)) != len(selected):
            raise ValueError("Repeated node")
        set_field("nodes", tuple(selected))
        set_field("groups", tuple(tuple(sorted({_index(j, 0, self.J, "scalar") for j in g}))
                                  for g in self.groups))
        set_field("R", _index(self.R, 1, math.inf, "R"))
        set_field("r", tuple(_index(k, 1, self.R+1, "r") for k in self.r))
        if len(self.r) != self.G:
            raise ValueError("Need one r per group")

    @cached_property
    def sources(self):
        return tuple((l, i) for l, w in enumerate(self.widths[:-1]) for i in range(w))

    @cached_property
    def blocks(self):
        """Each linear map's weight and bias slices, in computation order."""
        offset = self.widths[-1]
        blocks = []
        for l, (a, b) in enumerate(zip(self.widths, self.widths[1:])):
            weights = slice(offset, offset+a*b)
            offset += a*b
            bias = slice(0, b) if l == len(self.widths)-2 else slice(offset, offset+b)
            blocks.append((weights, bias))
            if bias.start:
                offset += b
        return tuple(blocks)

    @property
    def J(self):
        return self.blocks[-1][0].stop

    @property
    def G(self):
        return len(self.nodes) + len(self.groups)

    @property
    def dim(self):
        return self.J + self.G + self.R

    @cached_property
    def members(self):
        outgoing = []
        for l, i in self.nodes:
            weight, _ = self.blocks[l]
            outgoing.append(tuple(range(weight.start+i, weight.stop, self.widths[l])))
        return tuple(outgoing) + self.groups

    def roles(self):
        return dict(U=range(self.J), V=range(self.J, self.J+self.G),
                    tau=range(self.J+self.G, self.dim))


class Decoder(nn.Module):
    """gate_scale is rho for normalized ReQU or the transition width for Smooth Step."""
    def __init__(self, layout, gate_scale=1., slab=None, *, gate_type="normalized_requ"):
        super().__init__()
        self.layout = layout
        self.dim = layout.dim
        self.slab = nn.Identity() if slab is None else slab
        if gate_type not in ("normalized_requ", "smooth_step"):
            raise ValueError(f"Unknown gate type {gate_type}")
        self.gate_type = gate_type
        self.gate_scale = float(gate_scale)
        if not math.isfinite(self.gate_scale) or self.gate_scale <= 0:
            raise ValueError("Need positive gate scale")
        self.register_buffer("thresholds", torch.tensor(layout.r, dtype=torch.long)-1)
        by_node = {node: k for k, node in enumerate(layout.nodes)}
        self.register_buffer("node_ids", torch.tensor([by_node.get(n, layout.G)
                                                      for n in layout.sources]))
        self.dense_nodes = layout.nodes == layout.sources
        # Column G is the multiplicative identity. A scalar occurs at most once
        # in each group, including if its index was repeated in the input.
        membership = [[] for _ in range(layout.J)]
        for k, members in enumerate(layout.members):
            for j in members:
                membership[j].append(k)
        depth = max(map(len, membership), default=0)
        self.register_buffer("membership", torch.tensor(
            [ids + [layout.G]*(depth-len(ids)) for ids in membership], dtype=torch.long
        ))

    def events(self, xi):
        _, v, tau = xi.split((self.layout.J, self.layout.G, self.layout.R), dim=1)
        m = v - tau.index_select(1, self.thresholds)
        active = m > 0
        if self.gate_type == "smooth_step":
            delta = self.gate_scale
            # Keep both reciprocals strictly inside the transition band, even
            # on masked branches. Below this distance sigmoid has saturated
            # and squaring a reciprocal in backward could give 0 * inf.
            info = torch.finfo(m.dtype)
            edge = max(info.eps, math.sqrt(info.tiny))
            x = m.clamp(delta * edge, delta * (1 - edge))
            transition = torch.sigmoid(delta / (delta - x) - delta / x)
            gate = torch.where(active & (m < delta), transition, (m >= delta).to(m.dtype))
        else:
            a = F.relu(m).square()
            gate = a / (self.gate_scale**2 + a)
        return dict(margin=m, active=active, gate=gate)

    @staticmethod
    def _pad(values):
        return torch.cat((values, values.new_ones((len(values), 1))), dim=1)

    def _products(self, gates):
        return self._pad(gates)[:, self.membership].prod(-1)

    def by_layer(self, gates):
        if not self.dense_nodes:
            gates = self._pad(gates).index_select(1, self.node_ids)
        return gates.split(self.layout.widths[:-1], dim=1)

    def _slabs(self, xi):
        u = xi[:, :self.layout.J]
        s = self.slab(u)
        if s.shape != u.shape:
            raise ValueError("Slab must map the complete U block to J values per draw")
        return s

    def effective(self, xi):
        return self._slabs(xi) * self._products(self.events(xi)["gate"])

    def _weights(self, values, layer):
        w, _ = self.layout.blocks[layer]
        a, b = self.layout.widths[layer:layer+2]
        return values[:, w].reshape(-1, b, a)

    def edges(self, xi):
        """Induced topology, irrespective of slab zeros or ReLU at a given X."""
        active = self.events(xi)["active"]
        layers = self.by_layer(active)
        support = self._products(active).bool()
        edges = []
        for l in range(len(layers)):
            edge = self._weights(support, l)
            if l+1 < len(layers):
                edge = edge & layers[l+1][:, :, None]
            edges.append(edge)
        return edges

    def paths(self, xi):
        if not self.layout.groups:
            counts = [a.float().sum(1) for a in self.by_layer(self.events(xi)["active"])]
            n = counts[0]
            for count in counts[1:]:
                n = n * count
            return n / math.prod(self.layout.widths[:-1])
        # General overlaps may remove selected edges. Propagate exact path counts.
        paths = xi.new_ones((len(xi), self.layout.widths[0]))
        for edges in self.edges(xi):
            paths = (edges * paths[:, None, :]).sum(-1)
        return paths.sum(1) / math.prod(self.layout.widths)

    def forward(self, X, xi, force_all_on=False, input_mask=None):
        s = self._slabs(xi)
        gates = self.events(xi)["gate"]
        if force_all_on:
            gates = torch.ones_like(gates)
        # For pure outgoing groups, factor each column multiplier onto its
        # source. This preserves the original float32 matmul and gradient order.
        layers = None
        if self.layout.groups:
            s = s * self._products(gates)
        else:
            layers = self.by_layer(gates)
        h = X[None].expand(len(xi), -1, -1)
        for l, (_, bias) in enumerate(self.layout.blocks):
            if layers is not None:
                h = h * layers[l][:, None, :]
            if not l and input_mask is not None:
                h = h * torch.as_tensor(input_mask, device=X.device, dtype=X.dtype).reshape(
                    1, 1, self.layout.widths[0])
            h = torch.bmm(h, self._weights(s, l).transpose(1, 2)) + s[:, None, bias]
            if l < len(self.layout.blocks)-1:
                h = F.relu(h)
        return h[..., 0] if self.layout.widths[-1] == 1 else h


class BNN(nn.Module):
    """Single IAF and independent standard-normal U, V and tau priors."""
    def __init__(self, X, y, layout, *, family="gaussian", sigma2=1., init_sd=.5,
                 K_flow=6, flow_hidden_units=128, flow_hidden_layers=2,
                 scale_clip=2., flow_seed=123, gate_scale=1., slab_sd_ratio=.1,
                 slab_bias_sd=.02, slab=None, gate_type="normalized_requ"):
        super().__init__()
        if X.size(1) != layout.widths[0] or len(X) != len(y) or sigma2 <= 0:
            raise ValueError("Invalid data dimensions or variance")
        self.layout, self.family = layout, family
        self.options = dict(family=family, sigma2=sigma2, init_sd=init_sd, K_flow=K_flow,
                            flow_hidden_units=flow_hidden_units, flow_hidden_layers=flow_hidden_layers,
                            scale_clip=scale_clip, flow_seed=flow_seed, gate_scale=gate_scale,
                            slab_sd_ratio=slab_sd_ratio, slab_bias_sd=slab_bias_sd,
                            gate_type=gate_type)
        self.register_buffer("X", X)
        self.register_buffer("y", y)
        self.register_buffer("sigma2", X.new_tensor(float(sigma2)))
        self.decoder = Decoder(layout, gate_scale, slab, gate_type=gate_type)
        self.q0 = NBase(layout.dim, init_sd)
        self.flow = StackedIAF(layout.dim, layout.roles(), K_flow, flow_hidden_units,
                               flow_hidden_layers, scale_clip, flow_seed)
        # auto: shallow networks use init_sd throughout, deeper ones use fan-in.
        if len(layout.blocks) > 2:
            with torch.no_grad():
                log_sd = self.q0.raw_log_scale
                for l, (w, bias) in enumerate(layout.blocks):
                    gain2 = 1. if l == len(layout.blocks)-1 else 2.
                    sd = slab_sd_ratio * math.sqrt(gain2 / layout.widths[l])
                    log_sd[w].fill_(math.log(sd))
                    log_sd[bias].fill_(math.log(slab_bias_sd))
                log_sd[:layout.J].clamp_(-5., 2.)
        self.to(device=X.device, dtype=X.dtype)

    def save(self, path):
        torch.save(dict(layout=asdict(self.layout), options=self.options, state=self.state_dict(),
                        custom_slab=not isinstance(self.decoder.slab, nn.Identity)), path)

    @classmethod
    def load(cls, path, device="cpu", slab=None):
        saved = torch.load(path, map_location=device, weights_only=True)
        if saved["custom_slab"] != (slab is not None):
            raise ValueError("Supply the original custom slab only for a custom-slab fit")
        state = saved["state"]
        model = cls(state["X"], state["y"], Layout(**saved["layout"]), slab=slab, **saved["options"])
        model.load_state_dict(state)
        return model

    def sample_posterior(self, R, transform=None):
        z0 = self.q0.sample(R)
        xi, logdet = self.flow(z0, return_logdet=True) if transform is None else transform(z0)
        return xi, self.q0.log_prob(z0) - logdet

    def log_likelihood(self, xi, X=None, y=None, **decoder_kwargs):
        X = self.X if X is None else X
        y = self.y if y is None else y
        pred = self.decoder(X, xi, **decoder_kwargs)
        if self.family == "gaussian":
            resid = y[None, :] - pred
            return -0.5 * (
                resid.square().sum(dim=1) / self.sigma2
                + y.numel() * torch.log(2.0 * torch.pi * self.sigma2)
            )
        if self.family in {"bernoulli", "binomial", "logistic"}:
            target = y[None, :].expand_as(pred)
            return -F.binary_cross_entropy_with_logits(
                pred, target, reduction="none"
            ).sum(dim=1)
        if self.family == "poisson":
            target = y[None, :].expand_as(pred)
            rate = torch.exp(pred)
            return (target * pred - rate - torch.lgamma(target + 1.0)).sum(dim=1)
        if self.family != "multiclass":
            raise ValueError(f"Unknown family {self.family}")
        logp = F.log_softmax(pred, dim=-1)
        idx = torch.arange(y.numel(), device=y.device)
        return logp[:, idx, y.long()].sum(dim=1)

    def log_prior(self, xi):
        return -0.5 * (
            xi.square() + math.log(2.0 * math.pi)
        ).sum(dim=1)

    def elbo_draws(self, R):
        xi, log_q = self.sample_posterior(R)
        log_likelihood = self.log_likelihood(xi)
        log_prior = self.log_prior(xi)
        return {
            "xi": xi,
            "log_likelihood": log_likelihood,
            "log_prior": log_prior,
            "log_q": log_q,
            "elbo": log_likelihood + log_prior - log_q,
        }

