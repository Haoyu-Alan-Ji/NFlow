"""Paired L1 templates, fixed Adam groups and read-only GH103 prefix restores."""
import torch

from ..depth_tuning.models import digest, noise, streams, transform
from ..gh103 import design as previous, model as snapshot, templates
from ..gh500 import design as source, model as original
from ..gh500.engine import _fingerprint
from ..u_init import heads
from . import design, gates


@torch.no_grad()
def set_initial_mean(net, cfg, audit):
    """Only the shared input threshold's base mean changes. Keep the same jitter draw."""
    spec = net.layout
    p = spec.widths[0]
    if spec.R != 2 or tuple(spec.r) != (1,)*p + (2,)*(spec.G-p) or spec.J+spec.G != spec.dim-2:
        raise ValueError("Not the shared input threshold layout")
    loc = net.q0.loc
    others = [a for a in net.parameters() if a is not loc]
    before = digest([*others, *net.buffers()])
    m = loc[-2].clone()
    expected = loc.clone()
    rule = cfg["init_rule"]
    if rule not in ("raw", "shift", "abs", "abs_shift"):
        raise ValueError("Unknown input mean initialization")
    if rule in ("abs", "abs_shift"):
        expected[-2].abs_()
    if rule in ("shift", "abs_shift"):
        expected[-2].add_(cfg["offset"])
    if rule != "raw":
        loc[-2].copy_(expected[-2])
    if not torch.equal(expected, loc) or digest([*others, *net.buffers()]) != before:
        raise ValueError("Initialization changed outside the input threshold")
    audit.update(tau0_original=float(m), tau0=float(loc[-2]), tau_index=spec.dim-2,
                 init_rule=rule, offset=cfg["offset"], other_parameters_unchanged=True,
                 original_loc_sha256=audit["effective_init_sha256"],
                 effective_init_sha256=digest([loc]))


def initialize(cfg, unit, x, y):
    if cfg != design.config(cfg["name"]):
        raise ValueError("Unexpected GH425 configuration")
    net, audit = original.initialize(source.config("S", "L1"), unit, x, y)
    audit.update(templates.describe(net, unit))
    set_initial_mean(net, cfg, audit)
    return net, audit


def rates(cfg):
    base, made = cfg["base_lr"], cfg["made_lr"]
    if cfg["shift_adam_factor"] != .5 or cfg["lr"] != made or min(base, made) <= 0:
        raise ValueError("Invalid GH425 learning rates")
    return base, made, made, .5*made


def optimizer(net, cfg):
    base, made, _, _ = rates(cfg)
    # Keep the original moments and post-step half-displacement hook. The depth
    # optimizer initializes its first group to BASE_LR, so set BOTH actual groups.
    opt = heads.optimizer(net, dict(cfg, schedule="H2", policy="made", lr=made))
    for group, lr in zip(opt.param_groups, (base, made), strict=True):
        group["lr"] = lr
    return opt


def _check_snapshot(state, net, opt, unit, cfg, pilot):
    steps = (3, 4, 5) if pilot else (225, 300, 375)
    hashes = state["prefix_hashes"]
    if (state["shift"] or hasattr(net.flow, "translation")
            or set(hashes) != set(map(str, steps))
            or any(len(value) != 64 or not all(c in "0123456789abcdef" for c in value)
                   for value in hashes.values())
            or tuple(g["lr"] for g in opt.param_groups) != rates(cfg)[:2]
            or _fingerprint(net, opt, cfg, unit, steps[-1], pilot) != hashes[str(steps[-1])]):
        raise ValueError("Expected original L1 prefix, unchanged model, Adam and streams")


def load_prefix(path, task, net, opt, unit, pilot):
    if (task["group"] != "prefix" or
            task != previous.make("prefix", task["source_data_seed"], task["source_r"], pilot=pilot)):
        raise ValueError("Expected a registered unmodified GH103 prefix")
    # GH103 checks the task, step, training data, buffers, moments, counters and
    # next MC seed against the original configuration before any C intervention.
    state = snapshot.load(path, task, net, opt, unit, pilot)
    _check_snapshot(state, net, opt, unit, task["config"], pilot)
    return state


def verify_prefix(path, original_task, data, pilot=False):
    unit = streams(original_task["run_seed"], 200)
    x, y = [torch.as_tensor(data[k], dtype=torch.float32, device="cpu") for k in ("x", "y")]
    net, _ = original.initialize(source.config("S", "L1"), unit, x, y)
    opt = original.optimizer(net, original_task["config"])
    state = load_prefix(path, original_task, net, opt, unit, pilot)
    return {k: state[k] for k in ("prefix_hashes", "fingerprint", "step", "next_mc_seed", "streams")}


def restore(t, data, path, pilot=False):
    """Reload an independent signed branch at release. The next MC step is 376."""
    if t["group"] != "C":
        raise ValueError("Expected C snapshot")
    cfg = t["config"]
    unit = streams(t["run_seed"], cfg["p"])
    x, y = [torch.as_tensor(data[k], dtype=torch.float32, device="cpu") for k in ("x", "y")]
    net, _ = initialize(cfg, unit, x, y)
    opt = optimizer(net, cfg)
    gates.install(net, cfg["cutoff"])
    state = snapshot.load(path, t, net, opt, unit, pilot)
    _check_snapshot(state, net, opt, unit, cfg, pilot)
    return net, opt, unit, state


@torch.no_grad()
def save_branch(path, t, data, net, opt, unit, hashes, pilot):
    _check_snapshot(dict(prefix_hashes=hashes, shift={}), net, opt, unit, t["config"], pilot)
    snapshot.save(path, t, net, opt, unit, hashes, pilot, {})
    if pilot:
        rebuilt, _, _, state = restore(t, data, path, pilot)
        eps = noise(net, unit, "diagnostic", 64)
        xi, q = transform(net, eps)
        xx, qq = transform(rebuilt, eps)
        if (state["prefix_hashes"] != hashes or not torch.equal(xi, xx) or not torch.equal(q, qq)
                or not torch.equal(net.decoder(net.X[:16], xi), rebuilt.decoder(net.X[:16], xx))):
            raise ValueError("Branch restoration changed posterior or readout")
