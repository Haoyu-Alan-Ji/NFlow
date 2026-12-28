"""Full-batch CUDA training, independent fixed probes and verified prefix replay."""
import hashlib
import json
import time

import numpy as np
import torch

from ..ablation4.engine import ADAM, DRAWS, MC, configure_cuda
from . import diagnostics as probes
from .design import BASE_LR, PILOT
from .models import backward, describe, digest, noise, prepare, streams, transform


PILOT_STEPS, PILOT_WARMUP = 12, 3
BLOCKS = {200: 256, 1000: 128, 4000: 32}
READ_BLOCK = 50
STEPS = (0, 10, 25, 50, 100, 150, 200, 225, 250, 300, 400, 500, 750, 1000,
         1500, 1750, 2000, 3000, 3500, 4000, 6000, 7000, 8000)


def checkpoints(cfg, endpoint, pilot=False):
    if pilot:
        return [0, PILOT_WARMUP, PILOT_WARMUP+1, PILOT_STEPS]
    points = set(STEPS) | {cfg["warmup"]+j for j in (0, 1, 25, 75, 275, 276)}
    if cfg["p"] == 4000 and endpoint == 300:
        points.update((1, 5, 15, 20, 35, 40))
    return sorted(i for i in points if i <= endpoint)


def rates(cfg, step, warmup):
    policy, eta = cfg["policy"], cfg["lr"]
    if policy == "made":
        return BASE_LR, eta
    if policy == "window":
        eta = eta if warmup < step <= warmup+275 else BASE_LR
    elif policy != "fixed":
        raise ValueError("Unknown learning-rate policy")
    return eta, eta


def optimizer(net, cfg):
    base = [net.q0.loc, net.q0.raw_log_scale]
    made = list(net.flow.parameters())
    ids = [id(p) for p in base+made]
    if len(set(ids)) != len(ids) or set(ids) != {id(p) for p in net.parameters() if p.requires_grad}:
        raise ValueError("Adam groups must partition all trainable parameters")
    initial = rates(cfg, 1, cfg["warmup"])
    return torch.optim.Adam([dict(params=p, lr=lr) for p, lr in zip((base, made), initial)], **ADAM)


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _advance(net, opt, cfg, unit, step, warmup, block, probe):
    """One 256-draw gradient, one global clip and one step of the same Adam."""
    device = net.X.device
    start = _clock(device)
    for group, lr in zip(opt.param_groups, rates(cfg, step, warmup), strict=True):
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    elbo = backward(net, noise(net, unit, step, MC), step <= warmup, block)
    dt = 0.
    if probe:
        then = _clock(device)
        before, norms = probes.before_step(net)
        dt = _clock(device)-then
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
    valid = torch.stack((elbo, norm)).isfinite().tolist()
    if not all(valid):
        reason = "nonfinite_gradient" if valid[0] else "nonfinite_elbo"
        return reason, _clock(device)-start-dt, dt, False, {}
    opt.step()
    with torch.no_grad():
        finite = torch.stack([p.abs().max() for p in net.parameters()]).isfinite().all()
    elapsed = _clock(device)-start-dt
    if not finite:
        return "nonfinite_adam_update", elapsed, dt, False, {}
    stats = {}
    if probe:
        then = _clock(device)
        if any(int(opt.state[p]["step"]) != step for p in net.parameters()):
            raise RuntimeError("Incomplete Adam update or step reset")
        stats = probes.after_step(net, before, norms)
        stats.update(pre_elbo_per_n=elbo/len(net.X))
        dt += _clock(device)-then
    return "", elapsed, dt, float(norm) > cfg["clip"], stats


@torch.no_grad()
def _readout(net, unit, xa, xb):
    """The same 500 natural-gate draws drive A, held-out predictions and events."""
    eps = noise(net, unit, None, DRAWS)
    a, b, gates = [], [], []
    for part in eps.split(READ_BLOCK):
        xi, logq = transform(net, part)
        if not (xi.isfinite().all() & logq.isfinite().all()):
            return "nonfinite_posterior", {}
        a.append(net.decoder(xa, xi))
        b.append(net.decoder(xb, xi))
        gates.append(net.decoder.events(xi)["active"])
    arrays = dict(pred_a=torch.cat(a).mean(0).cpu().numpy(),
                  pred_b=torch.cat(b).mean(0).cpu().numpy(),
                  gates=torch.cat(gates).cpu().numpy())
    return "", arrays


def _state(net, opt, cfg, unit, step, warmup):
    # Data and masks are deterministic and verified separately. No evolving RNG
    # is used. Every noise tensor is regenerated solely from this stream position.
    return dict(step=step, config=cfg, warmup=warmup, streams=unit,
                next_mc_seed=unit["mc_seed"]+step+1, optimizer=opt.state_dict(),
                model={k: p.detach() for k, p in net.named_parameters()})


def _fingerprint(state):
    """Bitwise model, Adam (both moments, counters, groups/LRs), RNG and step."""
    adam = state["optimizer"]
    head = {k: v for k, v in state.items() if k not in ("optimizer", "model")}
    head.update(groups=adam["param_groups"], parameters=list(state["model"]))
    if len(adam["state"]) != len(state["model"]):
        raise RuntimeError("Missing Adam state during prefix verification")
    head.update(model_hash=digest(state["model"].values()),
                adam_hash=digest(adam["state"][i][k].reshape(-1)
                                 for i in sorted(adam["state"])
                                 for k in ("step", "exp_avg", "exp_avg_sq")))
    return hashlib.sha256(json.dumps(head, sort_keys=True, allow_nan=False).encode()).hexdigest()


class _ByteCounter:
    """Measure an actual torch.save archive without retaining it in RAM or on disk."""
    size = 0

    def write(self, b):
        self.size += len(b)
        return len(b)

    def flush(self):
        pass


def _archive_size(state):
    sink = _ByteCounter()
    torch.save(state, sink)
    return sink.size


def _rebuild(cfg, unit, x, y, target, warmup, block, expected):
    """Reinitialize and replay the pilot prefix without any diagnostic calls."""
    net = prepare(cfg, unit, x, y).train()
    opt = optimizer(net, cfg)
    for i in range(1, target+1):
        failure, *_ = _advance(net, opt, cfg, unit, i, warmup, block, False)
        if failure:
            raise RuntimeError("Numerical divergence replaying a completed prefix")
    if _fingerprint(_state(net, opt, cfg, unit, target, warmup)) != expected:
        raise RuntimeError("Non-reproducible prefix")
    return net, opt


def fit(cfg, run_seed, data, progress=None, endpoint=2000, pilot=False, *, prefixes=None):
    """All timing for previously evaluated steps is charged to replay, not new work."""
    p = cfg["p"]
    shapes = dict(x=(4000, p), y=(4000,), xa=(1000, p), ya=(1000,), xb=(1000, p))
    if set(data) != set(shapes) or any(tuple(data[k].shape) != v for k, v in shapes.items()):
        raise ValueError("Expected train and noisy A data, and held-out inputs only")
    if bool(pilot) != (run_seed == PILOT):
        raise ValueError("Pilot and formal seeds must be disjoint")
    nsteps, warmup = (PILOT_STEPS, PILOT_WARMUP) if pilot else (endpoint, cfg["warmup"])
    if not pilot and nsteps not in ((300, 2000) if p == 4000 else (2000, 4000, 8000)):
        raise ValueError("Unknown formal endpoint")
    prior = {int(k): v for k, v in (prefixes or {}).items()}
    if any(k not in (2000, 4000) or k >= nsteps for k in prior):
        raise ValueError("Prefix must precede the requested endpoint")
    cursor = max(prior, default=0)
    configure_cuda()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")
    wall_start = _clock(device)
    x, y, xa, ya = [torch.as_tensor(data[k], dtype=torch.float32, device=device)
                    for k in ("x", "y", "xa", "ya")]
    if not all(t.isfinite().all() for t in (x, y, xa, ya)):
        raise ValueError("Nonfinite training or A data")
    unit = streams(run_seed, p)
    net = prepare(cfg, unit, x, y).train()
    audit = describe(net)
    opt = optimizer(net, cfg)
    points = checkpoints(cfg, nsteps, pilot)
    block = BLOCKS[p]
    train_s = diag_s = score_s = replay_s = 0.
    hashes, times, records = {}, [], []
    checkpoint_bytes = clipped = last_clip = last_probe = 0

    def finish(done, arrays, reason="", failure_step=None):
        if done < cursor:
            raise RuntimeError("Previously completed prefix failed during replay")
        meta = dict(steps=done, train_s=train_s, score_s=score_s, diag_s=diag_s,
                    replay_s=replay_s, replay_steps=cursor if not pilot else PILOT_WARMUP,
                    fit_wall_s=_clock(device)-wall_start, numeric_failure=reason,
                    failure_step=failure_step, gpu=torch.cuda.get_device_name(),
                    checkpoint_bytes=checkpoint_bytes, prefix_hashes=hashes,
                    peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,
                    steady_p90_s=float(np.quantile(times[2:], .9)) if len(times)>2 else None,
                    clip_count=clipped, mc=MC, draws=DRAWS if arrays else 0, warmup=warmup,
                    train_block=block, read_block=READ_BLOCK, dim=net.layout.dim,
                    streams=unit, diagnostics=records, audit=audit,
                    tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    a_invalid=not bool(np.isfinite(arrays.get("pred_a", np.nan)).all()),
                    b_invalid=not bool(np.isfinite(arrays.get("pred_b", np.nan)).all()))
        return meta, arrays

    for step in range(nsteps+1):
        probe = step in points
        elapsed = dt = 0.
        updates = {}
        if step:
            reason, elapsed, dt, hit, updates = _advance(
                net, opt, cfg, unit, step, warmup, block, probe)
            if reason:
                train_s += elapsed
                diag_s += dt
                return finish(step-1, {}, reason, step)
            clipped += int(hit)
            if step > cursor:
                times.append(elapsed)
        if probe:
            start = _clock(device)
            if step:
                updates.update(clip_rate=(clipped-last_clip)/(step-last_probe),
                               interval_steps=step-last_probe)
            last_clip, last_probe = clipped, step
            updates.update(lr_base=opt.param_groups[0]["lr"], lr_made=opt.param_groups[1]["lr"])
            records.append(probes.checkpoint(net, unit, audit, xa, ya, step, warmup, updates))
            if step in (2000, 4000, nsteps) or (pilot and step == warmup):
                state = _state(net, opt, cfg, unit, step, warmup)
                sig = hashes[str(step)] = _fingerprint(state)
                if step in prior and prior[step] != sig:
                    raise RuntimeError(f"Replay mismatch before extending prefix at {step}")
                if pilot and step == warmup:
                    checkpoint_bytes = _archive_size(state)
                del state
            dt += _clock(device)-start
            if pilot and step == warmup:
                start = _clock(device)
                del opt, net
                net, opt = _rebuild(cfg, unit, x, y, step, warmup, block, hashes[str(step)])
                replay_s += _clock(device)-start
        if cursor and step <= cursor:
            replay_s += elapsed+dt
        else:
            train_s += elapsed
            diag_s += dt
        if progress and (step == 1 or step % 25 == 0 or probe):
            progress(dict(step=step, elapsed_s=time.perf_counter()-wall_start,
                          peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20))
    start = _clock(device)
    xb = torch.as_tensor(data["xb"], device=device, dtype=torch.float32)
    reason, arrays = _readout(net.eval(), unit, xa, xb)
    score_s = _clock(device)-start
    return finish(nsteps, arrays, reason, nsteps if reason else None)
