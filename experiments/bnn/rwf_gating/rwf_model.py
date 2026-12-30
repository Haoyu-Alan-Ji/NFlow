"""A change of optimizer coordinates only. The latent dimension and density stay fixed."""
import numpy as np
import torch
from torch import nn

from Python.bnn.flow import NBase
from ..ablation4.engine import ADAM
from ..depth_tuning.models import describe, digest, noise, prepare, transform
from ..u_init import heads
from .gates import LayerDecoder


RWF_SEED = 3_600_000_000
INITIAL_ATOL = 2.e-5
INITIAL_RTOL = 2.e-6


class FactoredBase(NBase):
    """Use the original Gaussian sample and log_prob with one effective loc property."""
    def __init__(self, old, w, s, train_scale):
        # Calling NBase.__init__ would create a second location parameter.
        nn.Module.__init__(self)
        self.dim, self.init_sd = old.dim, old.init_sd
        self.w = w
        m = old.loc.detach()
        self.rest = nn.Parameter(torch.cat((m[:w.start], m[w.stop:])))
        self.vector = nn.Parameter(m[w].reshape(len(s), -1) / s.exp()[:, None])
        if train_scale:
            self.s = nn.Parameter(s)
        else:
            self.register_buffer("s", s)
        self.raw_log_scale = old.raw_log_scale

    @property
    def loc(self):
        matrix = self.s.exp()[:, None] * self.vector
        return torch.cat((self.rest[:self.w.start], matrix.flatten(), self.rest[self.w.start:]))


def optimizer(net, cfg):
    if not isinstance(net.q0, FactoredBase):
        # Includes the existing post-Adam half update on the first-weight shift rows.
        return heads.optimizer(net, cfg)
    if cfg["schedule"] != "L0":
        raise ValueError("The new coordinates may only use the L0 schedule")
    groups = [list(net.q0.parameters()), list(net.flow.parameters())]
    ids = [id(p) for group in groups for p in group]
    if len(set(ids)) != len(ids) or set(ids) != {id(p) for p in net.parameters() if p.requires_grad}:
        raise ValueError("Invalid optimization partition")
    return torch.optim.Adam([dict(params=params, lr=heads.BASE) for params in groups], **ADAM)


def initial_s(kind, seed, width):
    if kind in ("R0", "R1"):
        return np.zeros(width, dtype=np.float32)
    if kind not in ("R2", "R3"):
        raise ValueError("Unknown factorization")
    rng = np.random.default_rng(RWF_SEED + seed)
    return (1. + .1 * rng.standard_normal(width)).astype(np.float32)


def coordinates(net):
    p, h = net.layout.widths[:2]
    q = net.q0
    m = q.loc[net.layout.blocks[0][0]].view(h, p)
    if isinstance(q, FactoredBase):
        return m, q.vector, q.s
    return m, m, m.new_zeros(h)


@torch.no_grad()
def _quantities(net, eps):
    xi, logq = transform(net, eps)
    prior = net.log_prior(xi)
    pred = net.decoder(net.X, xi, force_all_on=True)
    ll = net.log_likelihood(xi, force_all_on=True)
    return dict(loc=net.q0.loc.detach(), xi=xi, logq=logq, prior=prior, full=pred,
                natural=net.decoder(net.X, xi), gates=net.decoder.events(xi)["gate"],
                elbo=ll+prior-logq)


@torch.no_grad()
def initialize(cfg, seed, unit, x, y):
    net = prepare(cfg, unit, x, y).train()
    audit = describe(net)
    w = net.layout.blocks[0][0]
    p, h = net.layout.widths[:2]
    if (w.start, w.stop) != (1, 1+h*p) or cfg["u"] != "U0" or cfg["alpha"]:
        raise ValueError("Expected the unmodified U0 template and row-major W1")
    kind = cfg["rwf"]
    if kind != "R0" and (h, p) != (20, 200):
        raise ValueError("RWF is defined only for the oscillatory network")
    initial = net.q0.loc[w].reshape(h, p).clone()
    eps = noise(net, unit, "diagnostic", 64)
    old = _quantities(net, eps)
    old_buffers = digest(net.buffers())
    net.decoder = LayerDecoder(net.layout, cfg["delta"]).to(x.device)
    if digest(net.buffers()) != old_buffers:
        raise ValueError("Decoder changed the reference buffers")
    s = x.new_tensor(initial_s(kind, seed, h))
    if kind != "R0":
        net.q0 = FactoredBase(net.q0, w, s.clone(), kind != "R2")
    new = _quantities(net, eps)
    residual = {}
    for name, value in new.items():
        # R0 is a bitwise control. In R2/R3 the division and multiplication can round.
        torch.testing.assert_close(value, old[name], atol=INITIAL_ATOL if kind != "R0" else 0.,
                                   rtol=INITIAL_RTOL if kind != "R0" else 0., msg=name)
        residual[name] = float((value - old[name]).abs().max())
    raw = net.q0.loc + net.q0.raw_log_scale.clamp(-5., 2.).exp()*eps
    if not torch.equal(raw, new["xi"]):
        raise ValueError("Expected the identity flow at initialization")
    audit.update(template_sha256=audit["init_sha256"], buffers_sha256=old_buffers,
                 identity=True, rwf_seed=RWF_SEED+seed if kind in ("R2", "R3") else None,
                 s0=s.tolist(), init_max_error=residual, atol=INITIAL_ATOL, rtol=INITIAL_RTOL,
                 effective_init_sha256=digest([net.q0.loc]))
    return net, audit, initial
