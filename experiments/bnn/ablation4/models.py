"""Four affine IAFs. A paired random interleaving gives rows 1 and 2 ordinary orders."""
import math

import torch
from torch import nn

from Python.bnn.flow import AffineIAFLayer, MADE, NBase, StackedIAF
from Python.bnn.model import BNN, Layout
from Python.bnn.train import initialize
from ..msi_bnn import conditioners


SPARSE = Layout((200, 20, 20, 1), R=2, r=(1,) * 200 + (2,) * 40)
U, JOINT = SPARSE.J, SPARSE.dim
OPTIONS = dict(family="gaussian", sigma2=1., init_sd=.5, K_flow=6, flow_hidden_layers=2,
               flow_hidden_units=64, scale_clip=3., slab_sd_ratio=.1, slab_bias_sd=.02,
               gate_type="smooth_step", gate_scale=2.25)


def streams(seed):
    """Fresh, disjoint per-dataset streams. Retain the anchor's step and block offsets."""
    seed = int(seed)
    # The anchor's U and V role codes differ by one. Allocate their offsets
    # in disjoint ranges to avoid reusing a seed on the next dataset.
    return dict(init_seed=18_000_000 + seed, flow_seed=28_000_000 + 1000 * seed,
                mix_seed=58_000_000 + 8 * seed, mc_seed=38_000_000 + 4096 * seed,
                final_seed=48_000_000 + seed)


def ordinary_order(unit, layer):
    # Independently shuffled coordinates of each kind, interleaved uniformly
    # over *all* assignments of their positions. This is a uniform permutation.
    # Restricting to U yields row 1. Within-block ranks match rows 3 and 4.
    gen = torch.Generator().manual_seed(unit["mix_seed"] + layer)
    order = torch.randperm(JOINT, generator=gen)
    for role, indices in SPARSE.roles().items():
        block_seed = unit["flow_seed"] + 100003 * (layer + 1) + StackedIAF._stable_role_code(role)
        perm = torch.randperm(len(indices), generator=gen.manual_seed(block_seed))
        pos = (order >= indices.start) & (order < indices.stop)
        order[pos] = indices.start + perm
    return order


class DenseLayout:
    """Only the slab coordinates. No threshold or local evidence is allocated."""
    widths = SPARSE.widths
    blocks = SPARSE.blocks
    dim = J = U


class DenseDecoder(nn.Module):
    def forward(self, x, u):
        if u.shape[1] != U:
            raise ValueError("Dense decoder requires only U")
        h = x[None].expand(len(u), -1, -1)
        for i, (w, bias) in enumerate(DenseLayout.blocks):
            src, dst = DenseLayout.widths[i:i+2]
            weight = u[:, w].reshape(len(u), dst, src)
            h = torch.bmm(h, weight.transpose(1, 2)) + u[:, None, bias]
            if i < len(DenseLayout.blocks) - 1:
                h = torch.relu(h)
        return h[..., 0]


class DenseFlow(nn.Module):
    forward = StackedIAF.forward
    inverse = StackedIAF.inverse

    def __init__(self, unit):
        super().__init__()
        self.dim, self.K = U, OPTIONS["K_flow"]
        orders = [ordinary_order(unit, i) for i in range(self.K)]
        self.register_buffer("orderings", torch.stack([order[order < U] for order in orders]))
        self.layers = nn.ModuleList(AffineIAFLayer(U, order, 64, 2, 3.) for order in self.orderings)
        # Pair the initial hidden weights too. Draw the same per-layer random
        # templates as initialize(), restrict the first layer's columns to U,
        # and rescale its uniform law to the actual fan-in. The two affine
        # output heads always start at zero. Templates are never model state.
        torch.random.default_generator.manual_seed(unit["init_seed"])
        with torch.no_grad():
            for order, layer in zip(orders, self.layers):
                template = MADE(JOINT, 64, 2)
                src, dst = template.hidden, layer.conditioner.hidden
                factor = math.sqrt(JOINT / U)
                dst[0].weight.copy_(src[0].weight[:, order < U] * factor)
                dst[0].bias.copy_(src[0].bias * factor)
                dst[1].weight.copy_(src[1].weight)
                dst[1].bias.copy_(src[1].bias)


class DenseBNN(nn.Module):
    """Native U-only Gaussian BNN using the same iid standard-normal prior and likelihood."""
    log_prior = BNN.log_prior
    log_likelihood = BNN.log_likelihood

    def __init__(self, x, y, unit):
        super().__init__()
        self.layout, self.family = DenseLayout(), "gaussian"
        self.register_buffer("X", x)
        self.register_buffer("y", y)
        self.register_buffer("sigma2", x.new_tensor(1.))
        self.decoder = DenseDecoder()
        self.q0 = NBase(U, .5)
        with torch.random.fork_rng(devices=[]):
            self.flow = DenseFlow(unit)
        with torch.no_grad():
            for i, (w, b) in enumerate(self.layout.blocks):
                gain2 = 1. if i == len(self.layout.blocks)-1 else 2.
                sd = .1 * math.sqrt(gain2 / self.layout.widths[i])
                self.q0.raw_log_scale[w].fill_(math.log(sd))
                self.q0.raw_log_scale[b].fill_(math.log(.02))
            self.q0.raw_log_scale.clamp_(-5., 2.)
        self.to(device=x.device, dtype=x.dtype)
        gen = torch.Generator(device=x.device).manual_seed(unit["init_seed"] + 99173)
        with torch.no_grad():
            self.q0.loc.copy_(.05 * torch.randn(JOINT, generator=gen, device=x.device, dtype=x.dtype)[:U])


def prepare(method, unit, x, y):
    if method == 1:
        return DenseBNN(x, y, unit)
    if method not in (2, 3, 4):
        raise ValueError("Unknown ablation row")
    net = initialize(x, y, SPARSE, unit["init_seed"], jitter=.05,
                     flow_seed=unit["flow_seed"], **OPTIONS)
    if method == 2:
        # Replace all three permutation buffers before *any* forward pass.
        for i, layer in enumerate(net.flow.layers):
            p = ordinary_order(unit, i)
            net.flow.orderings[i].copy_(p)
            layer.permutation.copy_(p)
            layer.inverse_permutation.copy_(p.argsort())
    elif method == 4:
        conditioners.configure(net.flow, "boundary")
    return net


def noise(net, unit, step, draws):
    """Use a common normal matrix, projecting onto U before any dense computation.

    Drawing a different matrix shape could change every row of a CUDA RNG stream.
    step=None is the independent post-training draw.
    """
    seed = unit["final_seed"] if step is None else unit["mc_seed"] + step
    gen = torch.Generator(device=net.X.device).manual_seed(seed)
    eps = torch.randn(draws, JOINT, device=net.X.device, dtype=net.X.dtype, generator=gen)
    return eps[:, :net.layout.dim].contiguous()


def transform(net, eps):
    q = net.q0
    z = q.loc[None, :] + q.raw_log_scale.clamp(-5., 2.).exp()[None, :] * eps
    xi, ld = net.flow(z, return_logdet=True)
    return xi, q.log_prob(z) - ld


def objective(net, eps, forced):
    xi, logq = transform(net, eps)
    kwargs = {} if isinstance(net, DenseBNN) else dict(force_all_on=forced)
    ll = net.log_likelihood(xi, **kwargs)
    return (ll + net.log_prior(xi) - logq).sum() / len(eps)
