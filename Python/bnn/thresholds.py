"""Sharing layouts and Beta priors on P(V <= tau | tau) for standard-normal V.

Work either in Z (the IAF and prior stay unchanged) or directly in tau
(only the prior density changes). There is only one threshold block.
"""
from collections import Counter
from itertools import combinations
import math
from types import MethodType

import numpy as np
import torch

from .model import BNN, Decoder, Layout


LAYOUTS = ("base", "global", "layer", "blocks", "input", "group")
BLOCK_SEED = 49731


def layout_for(name="base", widths=(200, 20, 20, 1), seed=BLOCK_SEED):
    """Keep every node group, changing only its one-based threshold index."""
    p, total = widths[0], sum(widths[:-1])
    if name == "global":
        r = [1] * total
    elif name == "layer":
        r = [i for i, n in enumerate(widths[:-1], 1) for _ in range(n)]
    elif name == "group":
        r = list(range(1, total + 1))
    elif name in ("base", "input", "blocks"):
        if name == "base":
            r = [1] * p
        elif name == "input":
            r = list(range(1, p + 1))
        else:
            order = np.random.default_rng(seed).permutation(p)
            r = [None] * p
            start = block = 0
            while start < p:
                stop = start + (2, 2, 3)[block % 3]
                block += 1
                for j in order[start:stop]:
                    r[j] = block
                start = stop
        r += [max(r) + 1] * (total - p)
    else:
        raise ValueError(f"Unknown layout {name}")
    return Layout(widths, max(r), tuple(r))


def shapes(layout, a_in=1., a_hid=1., b_in=1., b_hid=1.):
    """Assign one Beta(a,b) law per threshold, never one per occurrence."""
    if layout.groups:
        raise ValueError("Input/hidden roles require node groups only")
    laws = [None] * layout.R
    for (layer, _), k in zip(layout.nodes, layout.r):
        law = (a_in, b_in) if layer == 0 else (a_hid, b_hid)
        if not all(math.isfinite(x) and x > 0 for x in law):
            raise ValueError("Beta shapes must be finite and positive")
        if laws[k-1] is not None and laws[k-1] != law:
            raise ValueError("A shared threshold cannot have different Beta shapes")
        laws[k-1] = law
    if None in laws:
        raise ValueError("Every threshold needs an assigned role")
    return tuple(laws)


def closed_probability(layout, laws, layers):
    """Probability that *all* nodes in the specified layers close together."""
    if layout.nodes != layout.sources or layout.groups:
        raise ValueError("This calculation requires full node gating")
    counts = Counter(k for (l, _), k in zip(layout.nodes, layout.r) if l in layers)
    # E[p^m] = (a)_m / (a+b)_m, equal to a/(a+m) for b=1.
    prob = 1.
    for k, m in counts.items():
        a, b = laws[k-1]
        prob *= a / (a+m) if b == 1 else math.prod((a+i)/(a+b+i) for i in range(m))
    return prob


def no_path_probability(layout, **beta):
    """Inclusion-exclusion over layers, excluding biases and ReLU responses."""
    laws = shapes(layout, **beta)
    layers = range(len(layout.widths)-1)
    return math.fsum((-1)**(k+1) * closed_probability(layout, laws, subset)
                     for k in range(1, len(layers)+1) for subset in combinations(layers, k))


def _negative_quantile(log_p):
    """Invert log Phi on its lower half, including probabilities below minfloat."""
    direct = torch.special.ndtri(log_p.clamp_min(-500.).exp())
    # For log p < -500, start with the first Mills correction and refine
    # twice in log space. No exp(log p) or 1-Phi subtraction in that tail.
    target = log_p.clamp_max(-500.)
    w = -2 * target
    t = (w - w.log() - math.log(2 * math.pi)).sqrt()
    for _ in range(2):
        r = t.reciprocal()
        t = t + (torch.special.log_ndtr(-t) - target) / (t + r - 2 * r**3)
    return torch.where(log_p < -500., -t, direct)


def threshold(z, a):
    """tau = Phi^-1(Phi(Z)^(1/a)), positive fixed a, sigma_V=1.

    Use the smaller tail and double intermediates even for float32 models.
    For z>8, log(-log Phi(z)) equals log Phi(-z) to double precision.
    Likewise log(1-exp(-exp(s))) equals s below -36. Clamps only protect
    inactive branches of where from undefined values during backprop.
    """
    x = z.double()
    a = torch.as_tensor(a, dtype=x.dtype, device=x.device)
    log_cdf = torch.special.log_ndtr(x)
    s = torch.where(x > 8., torch.special.log_ndtr(-x),
                    (-log_cdf.clamp_max(-1e-300)).log()) - a.log()
    lp = -s.exp()
    lq = torch.where(s < -36., s, (-torch.expm1(-s.clamp_min(-36.).exp())).log())
    lower = lp <= -math.log(2)
    v = _negative_quantile(torch.where(lower, lp, lq))
    return torch.where(a == 1, x, torch.where(lower, v, -v)).to(z.dtype)


class ClosureDecoder(Decoder):
    """Convert only Z for decoding. Neither the IAF nor log q sees tau."""
    def __init__(self, decoder, a):
        super().__init__(decoder.layout, decoder.gate_scale, decoder.slab,
                         gate_type=decoder.gate_type)
        self.register_buffer("a", a, persistent=False)
        self.to(a.device)

    def events(self, xi):
        prefix, z = xi.split((self.dim-self.layout.R, self.layout.R), dim=1)
        return super().events(torch.cat((prefix, threshold(z, self.a)), dim=1))


def _physical_log_prior(self, xi):
    # Add the Beta log density of Phi(tau) to the existing Gaussian density.
    # The latter already includes the derivative d Phi(tau) / d tau.
    tau = xi[:, -self.layout.R:].double()
    correction = (self.beta_constant + (self.beta_a-1) * torch.special.log_ndtr(tau)
                  + (self.beta_b-1) * torch.special.log_ndtr(-tau))
    return BNN.log_prior(self, xi) + correction.sum(dim=1).to(xi.dtype)


def configure(model, a_in=1., a_hid=1., coordinate="z", b_in=1., b_hid=1.):
    """Configure a freshly initialized BNN in place, preserving state_dict keys.

    Store these settings in the experiment config and reapply them before
    load_state_dict. BNN.save/load alone records only the Gaussian baseline.
    """
    if coordinate not in ("z", "tau"):
        raise ValueError("Choose z or tau coordinates")
    if isinstance(model.decoder, ClosureDecoder) or hasattr(model, "beta_a"):
        raise ValueError("Configure the threshold prior only once on a fresh model")
    laws = shapes(model.layout, a_in, a_hid, b_in, b_hid)
    if all(a == b == 1 for a, b in laws):
        return model
    a, b = torch.tensor(laws, device=model.X.device, dtype=torch.float64).unbind(1)
    if coordinate == "z":
        if any(y != 1 for _, y in laws):
            raise ValueError("For Beta(a,b) with b != 1 use tau coordinates")
        model.decoder = ClosureDecoder(model.decoder, a)
    else:
        model.register_buffer("beta_a", a, persistent=False)
        model.register_buffer("beta_b", b, persistent=False)
        model.register_buffer("beta_constant", (a+b).lgamma()-a.lgamma()-b.lgamma(),
                              persistent=False)
        model.log_prior = MethodType(_physical_log_prior, model)
    return model
