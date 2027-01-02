"""One X6 model at either input dimension, with the original paired random template."""
import torch

from ..depth_tuning.models import describe, digest, noise, transform
from ..gh103 import templates
from ..gh175.model import optimizer
from ..gh425.gates import LayerDecoder, FULL, HIDDEN_NATURAL, NATURAL
from ..gh425.model import rates, set_initial_mean
from ..gh500.model import prepare
from . import design


def registered(t, pilot):
    if (t["name"] not in design.ALL or t != design.make(t["name"], t["data_seed"], t["r"], pilot=pilot)
            or t["updates"] != t["endpoint"]):
        raise ValueError("Expected a registered new X6 trajectory")


@torch.no_grad()
def initialize(cfg, unit, x, y):
    if (cfg != design.config(cfg["name"]) or cfg["jitter"] != .05 or cfg["cutoff"] != .05
            or cfg["init_rule"] != "abs_shift" or cfg["offset"] != .05
            or rates(cfg) != (2.e-4, 2.e-5, 2.e-5, 1.e-5)):
        raise ValueError("Unexpected X6 parameters")
    # The historical GH500 initializer only accepts p=200. Its prepare() already
    # supports both dimensions and creates the same role and normal templates.
    net = prepare(cfg, unit, x, y).train()
    audit = describe(net)
    buffers = digest(net.buffers())
    net.decoder = LayerDecoder(net.layout, cfg["delta"], cfg["activation"], cfg["cutoff"]).to(x.device)
    if digest(net.buffers()) != buffers or digest(net.parameters()) != audit["init_sha256"]:
        raise ValueError("Decoder changed the template")
    eps = noise(net, unit, "diagnostic", 64)
    expected = net.q0.loc + net.q0.raw_log_scale.clamp(-5., 2.).exp()*eps
    if not torch.equal(transform(net, eps)[0], expected):
        raise ValueError("Expected an identity flow at initialization")
    audit.update(template_sha256=audit["init_sha256"], buffers_sha256=buffers,
                 activation=cfg["activation"], identity=True, effective_init_sha256=digest([net.q0.loc]))
    audit.update(templates.describe(net, unit))
    set_initial_mean(net, cfg, audit)
    return net, audit


@torch.no_grad()
def check_reload(cfg, unit, net):
    clone = prepare(cfg, unit, net.X, net.y).eval()
    clone.decoder = LayerDecoder(clone.layout, cfg["delta"], cfg["activation"], cfg["cutoff"]).to(net.X.device)
    clone.load_state_dict(net.state_dict(), strict=True)
    eps = noise(net, unit, "diagnostic", 64)
    xi, logq = transform(net, eps)
    xi2, logq2 = transform(clone, eps)
    if not torch.equal(xi, xi2) or not torch.equal(logq, logq2):
        raise ValueError("X6 posterior changed on reload")
    for policy in (FULL, HIDDEN_NATURAL, NATURAL):
        if not torch.equal(net.decoder(net.X[:128], xi, policy=policy),
                           clone.decoder(net.X[:128], xi2, policy=policy)):
            raise ValueError("X6 prediction changed on reload")
