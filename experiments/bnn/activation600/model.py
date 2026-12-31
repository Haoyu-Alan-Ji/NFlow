"""Matched Full initialization and fixed-rate Adam with an optional W1 shift midpoint."""
import torch

from ..depth_tuning.models import describe, digest, noise, prepare, transform
from ..u_init import heads
from .gates import LayerDecoder


def rates(cfg):
    recipe = cfg["recipe"]
    if recipe not in ("A", "B", "C"):
        raise ValueError("Unknown recipe")
    base = 3.e-4
    made = 2.e-5 if recipe == "C" else base
    multiplier = 1. if recipe == "A" else .5
    if (cfg["base_lr"], cfg["made_lr"], cfg["shift_adam_factor"]) != (base, made, multiplier):
        raise ValueError("Unexpected Adam rates")
    return base, made, made, multiplier*made


def optimizer(net, cfg):
    # H2 selects only the row hook. The two optimizer group rates are supplied
    # independently, in particular B retains 3e-4 on the entire MADE group.
    base, made, _, _ = rates(cfg)
    opt = heads.optimizer(net, dict(cfg, policy="made", lr=made,
                                    schedule="H2" if cfg["recipe"] != "A" else "H0"))
    if tuple(g["lr"] for g in opt.param_groups) != (base, made):
        raise ValueError("Incorrect optimizer partition")
    return opt


@torch.no_grad()
def initialize(cfg, unit, x, y):
    if (cfg["p"] != 200 or cfg["delta"] != 2.25 or cfg["jitter"] != .05
            or cfg["clip"] != 40000 or cfg["made"] != 64 or cfg["scale_clip"] != 3
            or tuple(cfg["hidden"]) != (20, 40 if cfg["recipe"] == "C" else 20)
            or (cfg["recipe"] == "A") != (cfg["gate"] == "G0")):
        raise ValueError("Unexpected Smooth Full specification")
    net = prepare(cfg, unit, x, y).train()
    audit = describe(net)
    buffers = digest(net.buffers())
    net.decoder = LayerDecoder(net.layout, cfg["delta"], cfg["activation"]).to(x.device)
    if digest(net.buffers()) != buffers or digest(net.parameters()) != audit["init_sha256"]:
        raise ValueError("Prediction activation changed the shared template")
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
    clone = prepare(cfg, unit, net.X, net.y)
    clone.decoder = LayerDecoder(clone.layout, cfg["delta"], cfg["activation"]).to(net.X.device)
    clone.load_state_dict(net.state_dict(), strict=True)
    eps = noise(net, unit, "diagnostic", 64)
    xi, logq = transform(net, eps)
    xi2, logq2 = transform(clone, eps)
    if (clone.decoder.activation != cfg["activation"] or not torch.equal(xi, xi2)
            or not torch.equal(logq, logq2)
            or not torch.equal(net.decoder(net.X, xi), clone.decoder(net.X, xi2))):
        raise ValueError("Decoder, posterior or prediction changed on reload")
