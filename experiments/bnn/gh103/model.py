"""Snapshot and rebuild the unique L1 prefix, including the Adam midpoint hooks."""
import torch

from ..depth_tuning.models import digest, noise, streams, transform
from ..gh500.engine import _fingerprint
from ..gh500.model import initialize, optimizer
from . import design, gates, shift


@torch.no_grad()
def flip(net, audit):
    spec = net.layout
    p = spec.widths[0]
    if spec.R != 2 or tuple(spec.r) != (1,)*p + (2,)*(spec.G-p) or spec.J+spec.G != spec.dim-2:
        raise ValueError("Not the expected shared input threshold layout")
    loc = net.q0.loc
    others = [a for a in net.parameters() if a is not loc]
    before = digest([*others, *net.buffers()])
    expected = loc.clone()
    expected[-2] = -expected[-2]
    loc[-2].neg_()
    if not torch.equal(expected, loc) or digest([*others, *net.buffers()]) != before:
        raise ValueError("Initialization changed outside the input threshold")
    audit.update(flipped_coordinate=spec.dim-2, flip_changed=bool(loc[-2] != 0),
                 effective_init_sha256=digest([loc]), flipped_sha256=digest(net.parameters()))


def save(path, task, net, opt, unit, hashes, pilot, intervention):
    step = design.boundaries(task["config"], pilot)[1]
    stamp = _fingerprint(net, opt, task["config"], unit, step, pilot)
    if task["group"] in ("prefix", "2B") and hashes[str(step)] != stamp:
        raise ValueError("Parameters, Adam or buffers diverged before the first branch update")
    snapshot = dict(task=task, step=step, streams=unit, next_mc_seed=unit["mc_seed"]+step+1,
                    model=net.state_dict(), buffers=dict(net.named_buffers()), optimizer=opt.state_dict(),
                    prefix_hashes=hashes, fingerprint=stamp, shift=intervention)
    torch.save(snapshot, path)


def load(path, task, net, opt, unit, pilot):
    state = torch.load(path, map_location="cpu", weights_only=True)
    step = design.boundaries(task["config"], pilot)[1]
    if (state["task"] != task or state["step"] != step or state["streams"] != unit
            or state["next_mc_seed"] != unit["mc_seed"]+step+1):
        raise ValueError("Checkpoint does not match the source, target or RNG position")
    if task["group"] == "2A":
        shift.install(net, state["shift"]["c_hat"])
    elif task["group"] == "2B":
        gates.install(net)
    current = dict(net.named_buffers())
    if (current.keys() != state["buffers"].keys()
            or any(not torch.equal(value, state["buffers"][k]) for k, value in current.items())):
        raise ValueError("Training data, masks, translation or template mismatch")
    net.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["optimizer"])
    stamp = _fingerprint(net, opt, task["config"], unit, step, pilot)
    if (stamp != state["fingerprint"] or any(int(opt.state[a]["step"]) != step for a in net.parameters())
            or (task["group"] != "2A" and stamp != state["prefix_hashes"][str(step)])):
        raise ValueError("Inconsistent optimizer or model on checkpoint reload")
    return state


def restore(t, data, path, pilot=False):
    """Reload prefix.pt or branch.pt. Next update runs at snapshot['step'] + 1."""
    if t["group"] not in ("prefix", *design.BRANCHES):
        raise ValueError("Expected a shared prefix or a branch")
    unit = streams(t["run_seed"], t["config"]["p"])
    x, y = [torch.as_tensor(data[k], dtype=torch.float32, device="cpu") for k in ("x", "y")]
    net, _ = initialize(t["config"], unit, x, y)
    opt = optimizer(net, t["config"])
    return net, opt, unit, load(path, t, net, opt, unit, pilot)


@torch.no_grad()
def verify_snapshot(t, data, path, original, expected, pilot):
    net, _, unit, state = restore(t, data, path, pilot)
    if state["prefix_hashes"] != expected:
        raise ValueError("Incorrect prefix lineage")
    eps = noise(net, unit, "diagnostic", 64)
    xi, q = transform(original, eps)
    xx, qq = transform(net, eps)
    if not (torch.equal(xi, xx) and torch.equal(q, qq)
            and torch.equal(original.decoder(net.X[:16], xi), net.decoder(net.X[:16], xx))):
        raise ValueError("Snapshot changed posterior or predictions")
