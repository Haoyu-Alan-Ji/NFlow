"""Isolated full-batch CUDA fits. No truth, support or B scores enter training."""
import time

import numpy as np
import torch

from ..ablation4 import engine as ab4
from ..ablation4.engine import (ADAM, CLIP, DRAWS, MC, PILOT_STEPS, PILOT_WARMUP, STEPS,
                               WARMUP, configure_cuda)
from . import diagnostics as probes
from .models import backward, noise, objective, prepare, streams, transform


BLOCKS = {200: 256, 500: 256, 1000: 128, 4000: 64}
READ_BLOCK = 50


@torch.no_grad()
def _readout(net, method, unit, xa, xb):
    """Identical 500 joint draws for both predictions and all structure events."""
    net.eval()
    eps = noise(net, unit, None, DRAWS)
    a, b, gates = [], [], []
    for part in eps.split(READ_BLOCK):
        xi, logq = transform(net, part)
        if not (xi.isfinite().all() & logq.isfinite().all()):
            return "nonfinite_posterior", {}
        a.append(net.decoder(xa, xi))
        b.append(net.decoder(xb, xi))
        if method != 1:
            gates.append(net.decoder.events(xi)["active"])
    arrays = dict(pred_a=torch.cat(a).mean(0).cpu().numpy(),
                  pred_b=torch.cat(b).mean(0).cpu().numpy())
    if gates:
        arrays["gates"] = torch.cat(gates).cpu().numpy()
    return "", arrays


def _clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def fit(method, run_seed, data, progress=None, pilot=False):
    if set(data) != {"x", "y", "xa", "ya", "xb"}:
        raise ValueError("Expected only training, noisy A, and B inputs")
    p = data["x"].shape[1]
    if (p not in BLOCKS or data["x"].shape != (4000, p) or
            data["xa"].shape != (1000, p) or data["xb"].shape != (1000, p) or
            data["y"].shape != (4000,) or data["ya"].shape != (1000,)):
        raise ValueError("Invalid training or evaluation dimensions")
    configure_cuda()
    torch.cuda.reset_peak_memory_stats()
    wall_start = _clock()
    x, y, xa, ya = [torch.as_tensor(data[k], device="cuda", dtype=torch.float32)
                    for k in ("x", "y", "xa", "ya")]
    if not all(t.isfinite().all() for t in (x, y, xa, ya)):
        raise ValueError("Nonfinite inputs")
    unit = streams(run_seed, p)
    net = prepare(method, unit, x, y).train()
    audit = ab4._describe(net, method)
    opt = torch.optim.Adam(net.parameters(), **ADAM)
    nsteps, warmup = (PILOT_STEPS, PILOT_WARMUP) if pilot else (STEPS, WARMUP)
    if method == 1:
        warmup = 0
    checkpoints = (0, 8, 9, 16) if pilot else probes.CHECKPOINTS
    train_s = score_s = diag_s = 0.
    times, records = [], []
    clipped = last_clipped = last_step = 0

    def finish(n, arrays, reason="", failure_step=None):
        meta = dict(steps=n, train_s=train_s, score_s=score_s, diag_s=diag_s,
                    fit_wall_s=_clock()-wall_start, numeric_failure=reason,
                    failure_step=failure_step, gpu=torch.cuda.get_device_name(),
                    peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,
                    steady_p90_s=float(np.quantile(times[2:], .9)) if len(times)>2 else None,
                    clip_count=clipped, mc=MC, draws=DRAWS if arrays else 0, warmup=warmup,
                    train_block=BLOCKS[p], read_block=READ_BLOCK, dim=net.layout.dim,
                    streams=unit, diagnostics=records, audit=audit,
                    tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    a_invalid=not bool(np.isfinite(arrays.get("pred_a", np.nan)).all()),
                    b_invalid=not bool(np.isfinite(arrays.get("pred_b", np.nan)).all()))
        return meta, arrays

    start = _clock()
    records.append(probes.checkpoint(net, unit, audit, xa, ya, 0, warmup))
    diag_s += _clock()-start
    for step in range(1, nsteps+1):
        probe = step in checkpoints
        start = _clock()
        opt.zero_grad(set_to_none=True)
        elbo = backward(net, noise(net, unit, step, MC), step <= warmup, BLOCKS[p])
        elapsed = 0.
        if probe:
            now = _clock()
            elapsed += now-start
            before, norms = probes.before_step(net)
            start = _clock()
            diag_s += start-now
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        valid = torch.stack([elbo, norm]).isfinite().tolist()
        if not all(valid):
            train_s += elapsed+_clock()-start
            return finish(step-1, {}, "nonfinite_gradient" if valid[0] else "nonfinite_elbo", step)
        opt.step()
        with torch.no_grad():
            finite = torch.stack([p.abs().max() for p in net.parameters()]).isfinite().all()
        elapsed += _clock()-start
        train_s += elapsed
        if not finite:
            return finish(step-1, {}, "nonfinite_adam_update", step)
        times.append(elapsed)
        clipped += int(float(norm) > CLIP)
        if probe:
            start = _clock()
            if any(int(opt.state[t]["step"]) != step for t in net.parameters()):
                raise RuntimeError("Incomplete Adam step or optimizer state reset")
            updates = probes.after_step(net, before, norms)
            del before
            updates.update(clip_rate=(clipped-last_clipped)/(step-last_step),
                           interval_steps=step-last_step, pre_elbo_per_n=elbo/len(x))
            last_clipped, last_step = clipped, step
            records.append(probes.checkpoint(net, unit, audit, xa, ya, step, warmup, updates))
            diag_s += _clock()-start
        if progress is not None and (step == 1 or step % 25 == 0 or probe):
            progress(dict(step=step, elapsed_s=time.perf_counter()-wall_start,
                          peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20))

    start = _clock()
    xb = torch.as_tensor(data["xb"], device="cuda", dtype=torch.float32)
    reason, arrays = _readout(net, method, unit, xa, xb)
    score_s = _clock()-start
    return finish(nsteps, arrays, reason, nsteps if reason else None)


def reference(seed=7090):
    """Reproducible ablation4 parity before/after one Adam update on fixed CPU inputs."""
    gen = torch.Generator().manual_seed(251)
    x, y = torch.randn(24, 200, generator=gen), torch.randn(24, generator=gen)
    unit = streams(seed, 200)
    results = {}
    for method in range(1, 5):
        net = prepare(method, unit, x, y)
        old = ab4.prepare(method, unit, x, y)
        info = ab4._describe(net, method)
        if info != ab4._describe(old, method):
            raise ValueError("Initialization, permutation or connectivity changed")
        opts = [torch.optim.Adam(model.parameters(), **ADAM) for model in (net, old)]
        errors = {}

        def compare(k, a, b):
            errors[k] = float((a-b).detach().abs().max())
            torch.testing.assert_close(a, b, atol=0, rtol=0)

        for step in (1, 2):
            eps = noise(net, unit, step, 16)
            forced = step == 1 and method != 1
            with torch.no_grad():
                compare(f"noise_{step}", eps, ab4.noise(old, unit, step, len(eps)))
                xi, q = transform(net, eps)
                old_xi, old_q = ab4.transform(old, eps)
                compare(f"xi_{step}", xi, old_xi)
                compare(f"logq_{step}", q, old_q)
                compare(f"prediction_{step}", net.decoder(x, xi), old.decoder(x, old_xi))
                compare(f"elbo_{step}", objective(net, eps, forced), ab4.objective(old, eps, forced))
            if step == 1:
                elbo = backward(net, eps, forced, len(eps))
                ref = ab4.objective(old, eps, forced)
                (-ref).backward()
                compare("objective", elbo, ref)
                errors["gradient"] = max(float((a.grad-b.grad).abs().max())
                                         for a, b in zip(net.parameters(), old.parameters()))
                for opt, model in zip(opts, (net, old)):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                    opt.step()
                errors["adam"] = max(float((a-b).detach().abs().max())
                                     for a, b in zip(net.parameters(), old.parameters()))
                if max(errors.values()) != 0:
                    raise ValueError("Ablation4 first update mismatch")
        results[str(method)] = dict(max_abs_errors=errors, **info)
    return dict(seed=seed, methods=results, reference="ablation4", device="cpu", rows=len(x))
