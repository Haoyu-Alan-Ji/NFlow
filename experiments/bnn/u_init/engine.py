"""Full DSS-LVR, independent 2,000-step starts with matched diagnostic and readout streams."""
import math
import os
import platform
import sys
import time

import numpy as np
import torch

from ..ablation4.engine import DRAWS, MC, configure_cuda
from ..depth_tuning import engine as depth
from ..depth_tuning.models import describe, digest, noise, prepare, streams, transform
from . import CPU, design, diagnostics, heads


PILOT_STEPS, PILOT_WARMUP, PILOT_SWITCH = heads.PILOT_TOTAL, heads.PILOT_W, heads.PILOT_SWITCH
PILOT_SEED = design.PILOT
READ_BLOCK = depth.READ_BLOCK
BLOCKS = {200: depth.BLOCKS[200], 1000: depth.BLOCKS[1000]}


def checkpoints(cfg, endpoint=2000, pilot=False):
    if pilot:
        return [0, PILOT_WARMUP, PILOT_WARMUP+1, PILOT_SWITCH, PILOT_SWITCH+1, PILOT_STEPS]
    if endpoint != 2000:
        raise ValueError("This experiment fixes all formal endpoints at 2000")
    return depth.checkpoints(cfg, endpoint)


@torch.no_grad()
def _kl(net):
    logsd = net.q0.raw_log_scale.double().clamp(-5., 2.)
    return float(.5*(net.q0.loc.double().square()+(2*logsd).exp()-1-2*logsd).sum())


def _untouched(net, w):
    # The output intercept is coordinate zero, before W1.
    return digest([net.q0.loc[:w.start], net.q0.loc[w.stop:], net.q0.raw_log_scale,
                   *net.flow.parameters(), *net.buffers()])


@torch.no_grad()
def initialize(cfg, run_seed, unit, x, y, info):
    net = prepare(cfg, unit, x, y).train()
    audit = describe(net)
    block = net.layout.blocks[0][0]
    p, h = net.layout.widths[:2]
    if (block.start, block.stop) != (1, 1+h*p):
        raise ValueError("First-layer weight layout changed")
    before = _kl(net)
    template = audit["init_sha256"]
    fixed = _untouched(net, block)
    if p == 200:
        from .initialization import apply
        init = apply(net, info, run_seed, cfg["u"], cfg["alpha"])
    else:
        if info is not None or cfg["u"] != "U0" or cfg["alpha"] != 0:
            raise ValueError("H0/H1/H2 must use the unchanged random initialization")
        init = {}
    after = _kl(net)
    if not math.isclose(before, after, rel_tol=1.e-10, abs_tol=1.e-6):
        raise ValueError("Analytic initialization KL changed")
    if fixed != _untouched(net, block):
        raise ValueError("Initialization changed parameters outside the first weight block")
    fresh = digest(net.parameters())
    if cfg["u"] == "U0" and fresh != template:
        raise ValueError("Random initialization changed")
    # Check identity on the same diagnostic noise template as the training probes.
    eps = noise(net, unit, "diagnostic", depth.probes.PROBE_DRAWS)
    base = net.q0.loc + net.q0.raw_log_scale.clamp(-5., 2.).exp()*eps
    actual, logdet = net.flow(base, return_logdet=True)
    if not torch.equal(base, actual) or torch.count_nonzero(logdet):
        raise ValueError("Initial transformation must be the identity")
    audit.update(template_sha256=template, untouched_sha256=fixed, init_sha256=fresh,
                 initialization=init, baseline_kl=before, initial_kl=after, identity=True,
                 buffers_sha256=digest(net.buffers()))
    return net, audit, net.q0.loc[block].reshape(h, p).clone()


@torch.no_grad()
def _readout(net, unit, xa, xb):
    """One shared posterior draw set. No held-out labels enter the fit."""
    p = net.layout.widths[0]
    a, b, active, amplitude = [], [], [], []
    for part in noise(net, unit, None, DRAWS).split(READ_BLOCK):
        xi, logq = transform(net, part)
        if not (xi.isfinite().all() and logq.isfinite().all()):
            return "nonfinite_posterior", {}
        a.append(net.decoder(xa, xi))
        b.append(net.decoder(xb, xi))
        event = net.decoder.events(xi)
        active.append(event["active"])
        amplitude.append(event["gate"][:, :p])
    return "", dict(pred_a=torch.cat(a).mean(0).cpu().numpy(), pred_b=torch.cat(b).mean(0).cpu().numpy(),
                    gates=torch.cat(active).cpu().numpy(), amplitudes=torch.cat(amplitude).cpu().numpy())


def _state(net, opt, cfg, unit, step, warmup, audit):
    # Future schedule IDs differ, but have no effect before the end of the low-rate window.
    key = dict(base_id=cfg["base_id"], u=cfg["u"], alpha=cfg["alpha"],
               buffers=audit["buffers_sha256"])
    return depth._state(net, opt, key, unit, step, warmup)


def _compare_old(cfg, unit, x, y, step, block, audit, expected):
    """Pilot-only replay of the common prefix using the previous study's unmodified kernel."""
    net = prepare(cfg, unit, x, y).train()
    if digest(net.parameters()) != audit["template_sha256"] or digest(net.buffers()) != audit["buffers_sha256"]:
        raise ValueError("Template mismatch with original Full")
    opt = depth.optimizer(net, cfg)
    for s in range(1, step+1):
        reason, *_ = depth._advance(net, opt, cfg, unit, s, PILOT_WARMUP, block, False)
        if reason:
            raise ValueError("Prior Full pilot failed: "+reason)
    observed = depth._fingerprint(_state(net, opt, cfg, unit, step, PILOT_WARMUP, audit))
    if observed != expected:
        raise ValueError("Full: previous and current model or Adam state differ")
    return observed


def _check_shapes(p, data):
    shapes = dict(x=(4000, p), y=(4000,), xa=(1000, p), ya=(1000,), xb=(1000, p))
    if set(data) != set(shapes) or any(tuple(data[k].shape) != v for k, v in shapes.items()):
        raise ValueError("Expected training and noisy A data, and held-out inputs only")


def _configure_cpu():
    """One fit per task. The job script pins the math libraries before Python starts."""
    n = int(os.environ["SLURM_CPUS_PER_TASK"])
    if n < 1 or (hasattr(os, "sched_getaffinity") and n > len(os.sched_getaffinity(0))):
        raise RuntimeError("CPU thread request exceeds the allocation")
    torch.set_num_threads(n)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if torch.get_num_threads() != n:
        raise RuntimeError("Incorrect CPU thread count")


def _cpu_model():
    if sys.platform.startswith("linux"):
        with open("/proc/cpuinfo", encoding="utf8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def _peak_rss_mb():
    if sys.platform == "win32":
        # Local timing checks only. Linux jobs require no third-party RSS library.
        try:
            import psutil
        except ImportError:
            return None
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def fit(cfg, run_seed, data, progress, info, pilot=False):
    """Use the frozen batch's device for all starts, with no automatic fallback."""
    _check_shapes(cfg["p"], data)
    if CPU:
        _configure_cpu()
        device = torch.device("cpu")
    else:
        configure_cuda()
        torch.cuda.reset_peak_memory_stats()
        device = torch.device("cuda")
    return _run(cfg, run_seed, data, progress, info, pilot, device)


def _run(cfg, run_seed, data, progress, info, pilot, device):
    if bool(pilot) != (run_seed == PILOT_SEED):
        raise ValueError("Only the independent preflight seed can be used in tests")
    if not pilot:
        if device.type != ("cpu" if CPU else "cuda"):
            raise ValueError("Cannot mix training devices in this batch")
        _check_shapes(cfg["p"], data)
    p = cfg["p"]
    if p not in BLOCKS or cfg["schedule"][0] != ("L" if p == 200 else "H"):
        raise ValueError("Incompatible schedule and scene")
    nsteps, warmup, boundary = ((PILOT_STEPS, PILOT_WARMUP, PILOT_SWITCH) if pilot
                                else (2000, cfg["warmup"], 575))
    start = depth._clock(device)
    x, y, xa, ya = [torch.as_tensor(data[k], device=device, dtype=torch.float32)
                    for k in ("x", "y", "xa", "ya")]
    if not all(t.isfinite().all() for t in (x, y, xa, ya)):
        raise ValueError("Nonfinite training or validation data")
    unit = streams(run_seed, p)
    net, audit, initial = initialize(cfg, run_seed, unit, x, y, info)
    opt = heads.optimizer(net, cfg)
    points, block = checkpoints(cfg, pilot=pilot), BLOCKS[p]
    records, times, hashes, storage = [], [], {}, {k: [] for k in diagnostics.ARCHIVE}
    train_s = diag_s = score_s = replay_s = 0.
    replay_steps = checkpoint_bytes = clipped = last_clip = last_probe = 0

    def peak():
        return torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else 0.

    def finish(done, arrays, reason="", failure_step=None):
        meta = dict(steps=done, train_s=train_s, score_s=score_s, diag_s=diag_s,
                    replay_s=replay_s, replay_steps=replay_steps,
                    fit_wall_s=depth._clock(device)-start, numeric_failure=reason, failure_step=failure_step,
                    gpu=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
                    checkpoint_bytes=checkpoint_bytes, prefix_hashes=hashes,
                    prefix_sha=hashes.get(str(boundary), "") if p == 200 else "",
                    peak_gpu_mb=peak(), peak_reserved_mb=(torch.cuda.max_memory_reserved()/2**20
                                                        if device.type == "cuda" else 0.),
                    steady_p90_s=float(np.quantile(times[2:], .9)) if len(times)>2 else None,
                    clip_count=clipped, mc=MC, draws=DRAWS if arrays else 0, warmup=warmup,
                    train_block=block, read_block=READ_BLOCK, dim=net.layout.dim, streams=unit,
                    diagnostics=records, audit=audit, tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    a_invalid=not bool(np.isfinite(arrays.get("pred_a", np.nan)).all()),
                    b_invalid=not bool(np.isfinite(arrays.get("pred_b", np.nan)).all()))
        arrays.update({k: np.stack(v) for k, v in storage.items()})
        if device.type == "cpu":
            meta.update(device="cpu", cpu_threads=torch.get_num_threads(), cpu_model=_cpu_model(),
                        peak_rss_mb=_peak_rss_mb(), cpu_capability=torch.backends.cpu.get_cpu_capability(),
                        mkl_cbwr=os.getenv("MKL_CBWR", ""))
        return meta, arrays

    for step in range(nsteps+1):
        probe = step in points
        updates = {}
        if step:
            reason, elapsed, dt, hit, updates = heads.advance(net, opt, cfg, unit, step, block, probe, pilot)
            train_s += elapsed
            diag_s += dt
            if reason:
                return finish(step-1, {}, reason, step)
            clipped += int(hit)
            times.append(elapsed)
        if probe:
            ts = depth._clock(device)
            if step:
                updates.update(clip_rate=(clipped-last_clip)/(step-last_probe), interval_steps=step-last_probe)
            else:
                updates.update(zip(("lr_base", "lr_made", "lr_w1_scale", "lr_w1_shift"),
                                   heads.rates(cfg["schedule"], 1, pilot), strict=True))
            last_clip, last_probe = clipped, step
            record, arrays = diagnostics.checkpoint(net, unit, audit, xa, ya, step, warmup, updates, initial)
            records.append(record)
            for name, blobs in storage.items():
                blobs.append(arrays[name])
            if step == boundary and (p == 200 or pilot):
                state = _state(net, opt, cfg, unit, step, warmup, audit)
                hashes[str(step)] = depth._fingerprint(state)
                if pilot:
                    checkpoint_bytes = depth._archive_size(state)
                del state
            diag_s += depth._clock(device)-ts
            if pilot and step == boundary and cfg["u"] == "U0" and cfg["schedule"] in ("L0", "H0"):
                ts = depth._clock(device)
                audit["previous_prefix"] = _compare_old(cfg, unit, x, y, step, block, audit, hashes[str(step)])
                replay_s += depth._clock(device)-ts
                replay_steps = step
        if progress and (step == 1 or step % 25 == 0 or probe):
            beat = dict(step=step, elapsed_s=time.perf_counter()-start, peak_gpu_mb=peak())
            if device.type == "cpu":
                beat.update(peak_rss_mb=_peak_rss_mb(), cpu_threads=torch.get_num_threads())
            progress(beat)
    ts = depth._clock(device)
    xb = torch.as_tensor(data["xb"], dtype=torch.float32, device=device)
    reason, arrays = _readout(net.eval(), unit, xa, xb)
    score_s = depth._clock(device)-ts
    return finish(nsteps, arrays, reason, nsteps if reason else None)
