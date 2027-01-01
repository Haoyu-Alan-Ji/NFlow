"""Crossed GH175 starts. Only the input cutoff may differ after a prefix."""
from pathlib import Path

import torch

from ..depth_tuning.models import noise, streams, transform
from ..gh103 import model as snapshot, templates
from ..gh425 import gates, model as paired
from ..gh425.model import rates
from ..gh500 import design as source, model as original
from . import design


def registered(t, pilot):
    if (t["name"] not in (*design.PREFIXES, *design.NEW)
            or t != design.make(t["name"], t["data_seed"], t["r"], pilot=pilot)):
        raise ValueError("Unregistered GH175 task")


def initialize(cfg, unit, x, y):
    if cfg != design.config(cfg["name"]):
        raise ValueError("Unregistered combination")
    net, audit = original.initialize(source.config("S", "L1"), unit, x, y)
    audit.update(templates.describe(net, unit))
    paired.set_initial_mean(net, cfg, audit)
    return net, audit


def optimizer(net, cfg):
    opt = paired.optimizer(net, cfg)
    check_groups(net, opt, cfg)
    return opt


def check_groups(net, opt, cfg):
    groups = tuple(tuple(map(id, g["params"])) for g in opt.param_groups)
    expected = ((id(net.q0.loc), id(net.q0.raw_log_scale)), tuple(map(id, net.flow.parameters())))
    all_params = groups[0] + groups[1]
    if (groups != expected or set(all_params) != set(map(id, net.parameters()))
            or len(all_params) != len(set(all_params))
            or tuple(g["lr"] for g in opt.param_groups) != rates(cfg)[:2]):
        raise ValueError("Incorrect Base/MADE parameter groups")


def load_prefix(path, t, net, opt, unit, pilot):
    """Authenticate the exact parent, not just its rates or release step."""
    registered(t, pilot)
    parent = design.prefix_for(t) if t["group"] == "X" else t
    cfg = parent["config"]
    if (parent["group"] != "prefix" or cfg["cutoff"] != 0. or hasattr(net.decoder, "offset")
            or any(cfg[k] != t["config"][k] for k in cfg if k not in ("name", "id", "cutoff"))):
        raise ValueError("Cannot share a prefix across different trainable settings")
    # GH103 checks the exact task, step, input data, masks, model, next MC seed,
    # Adam state and counters. GH425 additionally rejects any flow translation.
    state = snapshot.load(path, parent, net, opt, unit, pilot)
    paired._check_snapshot(state, net, opt, unit, cfg, pilot)
    check_groups(net, opt, cfg)
    return state


def restore(t, data, path, pilot=False):
    """Reload either a prefix or that exact branch before its first natural step."""
    registered(t, pilot)
    cfg = t["config"]
    unit = streams(t["run_seed"], cfg["p"])
    x, y = [torch.as_tensor(data[k], dtype=torch.float32, device="cpu") for k in ("x", "y")]
    net, _ = initialize(cfg, unit, x, y)
    opt = optimizer(net, cfg)
    if t["group"] == "prefix":
        state = load_prefix(path, t, net, opt, unit, pilot)
    else:
        gates.install(net, cfg["cutoff"])
        state = snapshot.load(path, t, net, opt, unit, pilot)
        paired._check_snapshot(state, net, opt, unit, cfg, pilot)
        check_groups(net, opt, cfg)
    return net, opt, unit, state


def verify_prefix(path, original_task, data, pilot=False):
    if original_task["group"] != "prefix":
        raise ValueError("Expected a GH175 prefix")
    _, _, _, state = restore(original_task, data, path, pilot)
    return {k: state[k] for k in ("prefix_hashes", "fingerprint", "step", "next_mc_seed", "streams")}


@torch.no_grad()
def save(path, t, data, net, opt, unit, hashes, pilot):
    if Path(path).exists() or Path(path).is_symlink():
        raise ValueError("Release snapshots must be written to a fresh location")
    paired._check_snapshot(dict(prefix_hashes=hashes, shift={}), net, opt, unit, t["config"], pilot)
    snapshot.save(path, t, net, opt, unit, hashes, pilot, {})
    if pilot:
        rebuilt, _, _, state = restore(t, data, path, pilot)
        eps = noise(net, unit, "diagnostic", 64)
        xi, q = transform(net, eps)
        xx, qq = transform(rebuilt, eps)
        if (state["prefix_hashes"] != hashes or not torch.equal(xi, xx) or not torch.equal(q, qq)
                or not torch.equal(net.decoder(net.X[:16], xi), rebuilt.decoder(net.X[:16], xx))):
            raise ValueError("Reload changed release draws or predictions")
