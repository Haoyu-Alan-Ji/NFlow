"""CPU Full model with the historical noise coordinates and a fixed W1 shift midpoint."""
import math

import torch

from Python.bnn.model import Layout
from Python.bnn.train import initialize as initialize_base
from ..ablation4.models import OPTIONS
from ..depth_tuning import models as depth
from ..depth_tuning.models import describe, digest, noise, transform
from ..msi_bnn import conditioners
from ..u_init import heads
from . import design
from .gates import FULL, HIDDEN_NATURAL, NATURAL, LayerDecoder


def layout(p, hidden):
    if p == 200 and tuple(hidden) == (40, 20):
        # This shape is absent from depth_tuning's historical allowlist.
        return Layout((p, *hidden, 1), R=2, r=(1,)*p+(2,)*sum(hidden))
    return depth.layout(p, hidden)


@torch.no_grad()
def prepare(cfg, unit, x, y):
    """Extend the depth_tuning template to 40 x 20 without changing older entry points."""
    if tuple(cfg["hidden"]) != (40, 20):
        return depth.prepare(cfg, unit, x, y)
    spec = layout(cfg["p"], cfg["hidden"])
    width = cfg["made"]
    options = dict(OPTIONS, flow_hidden_units=width, gate_scale=cfg["delta"],
                   scale_clip=cfg["scale_clip"])
    net = initialize_base(x, y, spec, unit["init_seed"], jitter=0.,
                          flow_seed=unit["flow_seed"], **options)
    index, net.template_dim = depth._template(spec)
    net.register_buffer("template_index", index.to(x.device), persistent=False)
    net.jitter = cfg["jitter"]
    net.q0.loc.copy_(.05 * noise(net, unit, "jitter", 1)[0])
    # Same 128-row ambient MADE template, scaled by the actual fan-in.
    for i, layer in enumerate(net.flow.layers, 1):
        for j, hidden in enumerate(layer.conditioner.hidden, 1):
            gen = torch.Generator(device=x.device).manual_seed(unit[f"made{i}_h{j}_seed"])
            cols = net.template_dim if j == 1 else 128
            bound = 1 / math.sqrt(hidden.in_features)
            t = x.new_empty((128, cols+1)).uniform_(-bound, bound, generator=gen)
            hidden.weight.copy_(t[:width, :hidden.in_features])
            hidden.bias.copy_(t[:width, -1])
    conditioners.configure(net.flow, "boundary")
    return net


def rates(cfg):
    base, made = cfg["base_lr"], cfg["made_lr"]
    if (base != 3.e-4 or cfg["shift_adam_factor"] != .5
            or made not in (1.e-5, 2.e-5, 5.e-5, 3.e-4)):
        raise ValueError("Unexpected GH Adam rates")
    return base, made, made, .5*made


def optimizer(net, cfg):
    base, made, _, _ = rates(cfg)
    # In u_init only, 'H2' names the shift midpoint hook. Neither window
    # label is passed to that API, so H1 and H2 differ solely in gate timing.
    opt = heads.optimizer(net, dict(cfg, schedule="H2", policy="made", lr=made))
    if tuple(g["lr"] for g in opt.param_groups) != (base, made):
        raise ValueError("Incorrect optimizer partition")
    return opt


@torch.no_grad()
def initialize(cfg, unit, x, y):
    if cfg != design.config(cfg["activation"], cfg["recipe"]):
        raise ValueError("GH configuration differs from the frozen design")
    net = prepare(cfg, unit, x, y).train()
    audit = describe(net)
    buffers = digest(net.buffers())
    net.decoder = LayerDecoder(net.layout, cfg["delta"], cfg["activation"]).to(x.device)
    if digest(net.buffers()) != buffers or digest(net.parameters()) != audit["init_sha256"]:
        raise ValueError("Decoder changed the shared template")
    eps = noise(net, unit, "diagnostic", 64)
    expected = net.q0.loc + net.q0.raw_log_scale.clamp(-5., 2.).exp()*eps
    if not torch.equal(transform(net, eps)[0], expected):
        raise ValueError("Expected an identity flow at initialization")
    audit.update(template_sha256=audit["init_sha256"], buffers_sha256=buffers,
                 activation=cfg["activation"], identity=True,
                 effective_init_sha256=digest([net.q0.loc]))
    return net, audit


@torch.no_grad()
def check_reload(cfg, unit, net):
    clone = prepare(cfg, unit, net.X, net.y).eval()
    clone.decoder = LayerDecoder(clone.layout, cfg["delta"], cfg["activation"]).to(net.X.device)
    clone.load_state_dict(net.state_dict(), strict=True)
    eps = noise(net, unit, "diagnostic", 64)
    xi, logq = transform(net, eps)
    xi2, logq2 = transform(clone, eps)
    if not torch.equal(xi, xi2) or not torch.equal(logq, logq2):
        raise ValueError("Posterior changed on reload")
    for policy in (FULL, HIDDEN_NATURAL, NATURAL):
        if not torch.equal(net.decoder(net.X, xi, policy=policy),
                           clone.decoder(net.X, xi2, policy=policy)):
            raise ValueError("Prediction changed on reload")
