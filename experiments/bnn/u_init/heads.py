"""Time schedules and row-specific normalized Adam steps for the six affine heads."""
import math

import torch

from ..depth_tuning import engine as depth


BASE, LOW, MADE, HALF = 3e-4, 5e-5, 2e-5, 1e-5
PILOT_W, PILOT_SWITCH, PILOT_TOTAL = 3, 6, 12


def rates(schedule, step, pilot=False):
    """Return base, MADE, first-weight scale rows and first-weight shift rows."""
    warmup, end, ramp, total = (PILOT_W, PILOT_SWITCH, 2, PILOT_TOTAL) if pilot else (300, 575, 425, 2000)
    if not 1 <= step <= total:
        raise ValueError("Step outside scheduled interval")
    if schedule in ("H0", "H1", "H2"):
        return (BASE, MADE, HALF if schedule == "H1" else MADE, HALF if schedule == "H2" else MADE)
    if schedule not in ("L0", "L1", "L2", "L3", "L4"):
        raise ValueError("Unknown learning-rate schedule")
    if step <= warmup:
        eta = BASE
    elif step <= end or schedule == "L1":
        eta = LOW
    elif schedule == "L0":
        eta = BASE
    elif schedule == "L2":
        x = min(1., (step-end)/ramp)
        eta = LOW+(BASE-LOW)*(1-math.cos(math.pi*x))/2
    else:
        s = (step-end)/(total-end)
        omega = 2 if schedule == "L3" else 4
        eta = LOW+(BASE-LOW)*(1-math.cos(omega*math.pi*s))/2
    return (eta,)*4


def targets(net, schedule):
    """In layer order, raw_log_scale precedes shift. Exclude all MLP bias coordinates."""
    if schedule not in ("H1", "H2"):
        raise ValueError("Only H1/H2 have slowed rows")
    w, _ = net.layout.blocks[0]
    for layer in net.flow.layers:
        coord = layer.permutation
        keep = (coord >= w.start) & (coord < w.stop)
        if int(keep.sum()) != w.stop-w.start:
            raise ValueError("IAF first-layer coordinate mapping failed")
        off = torch.zeros_like(keep)
        mask = torch.cat((keep, off) if schedule == "H1" else (off, keep))
        head = layer.conditioner.output
        if head.bias is None or head.weight.shape[0] != len(mask):
            raise ValueError("Incorrect affine output layout")
        yield head.weight, mask[:, None]
        yield head.bias, mask


def optimizer(net, cfg):
    """Keep Adam, its partition, clipping and moment updates exactly as in H0.

    On selected rows only, take the midpoint between the old value and the
    standard Adam proposal. The shared hidden layers keep the original update.
    """
    opt = depth.optimizer(net, cfg)
    schedule = cfg["schedule"]
    if schedule not in ("H1", "H2"):
        return opt
    rows = tuple(targets(net, schedule))
    previous = []

    @torch.no_grad()
    def save(optimizer, args, kwargs):
        if previous:
            raise RuntimeError("Unfinished Adam step")
        previous.extend(parameter.clone() for parameter, _ in rows)

    @torch.no_grad()
    def reduce_step(optimizer, args, kwargs):
        for (parameter, mask), old in zip(rows, previous, strict=True):
            # torch.where preserves non-target rows exactly, including masked weights.
            parameter.copy_(torch.where(mask, torch.lerp(old, parameter, HALF/MADE), parameter))
        previous.clear()

    opt.register_step_pre_hook(save)
    opt.register_step_post_hook(reduce_step)
    return opt


@torch.no_grad()
def _record_changes(net, before, updates):
    """Observed weight and bias changes on the two U1 heads after the Adam hook."""
    w = net.layout.blocks[0][0]
    width = w.stop-w.start
    for suffix, old in zip(("weight", "bias"), zip(*before), strict=True):
        per_layer = []
        for layer, saved in zip(net.flow.layers, old, strict=True):
            delta = getattr(layer.conditioner.output, suffix) - saved
            heads = delta.view(2, net.layout.dim, -1)
            selected = heads.index_select(1, layer.inverse_permutation[w])
            per_layer.append(selected.square().sum((1, 2)))
        rms = (torch.stack(per_layer).sum(0)/(len(per_layer)*width*heads.shape[-1])).sqrt()
        for key, value in zip(("scale", "shift"), rms, strict=True):
            updates[f"w1_{key}_{suffix}_update_rms"] = value


def advance(net, opt, cfg, unit, step, block, probe, pilot=False):
    """Delegate the single clipped MC-256 step and the update probes to the original kernel."""
    base, made, scale, shift = rates(cfg["schedule"], step, pilot)
    warmup = PILOT_W if pilot else cfg["warmup"]
    physical = dict(cfg, policy="fixed", lr=base) if cfg["p"] == 200 else cfg
    if probe:
        start = depth._clock(net.X.device)
        before = [(layer.conditioner.output.weight.detach().clone(),
                   layer.conditioner.output.bias.detach().clone()) for layer in net.flow.layers]
        overhead = depth._clock(net.X.device)-start
    reason, elapsed, dt, clipped, updates = depth._advance(
        net, opt, physical, unit, step, warmup, block, probe)
    if tuple(g["lr"] for g in opt.param_groups) != (base, made):
        raise ValueError("Unexpected learning-rate partition")
    if probe:
        start = depth._clock(net.X.device)
        if not reason:
            _record_changes(net, before, updates)
            updates.update(lr_base=base, lr_made=made, lr_w1_scale=scale, lr_w1_shift=shift)
        dt += overhead+depth._clock(net.X.device)-start
    return reason, elapsed, dt, clipped, updates
