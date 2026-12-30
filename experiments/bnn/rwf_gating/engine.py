"""One original Full optimizer trajectory, with optional RWF coordinates and X/H gates."""
import os
import time

import numpy as np
import torch

from ..ablation4.engine import DRAWS, MC, configure_cuda
from ..depth_tuning import engine as depth
from ..depth_tuning.models import backward, digest, layout, noise, prepare, streams, transform
from ..u_init import engine as reference, heads
from . import CPU, design, diagnostics
from .gates import FULL, NATURAL, LayerDecoder, schedule
from .rwf_model import FactoredBase, coordinates, initialize, optimizer


READ_BLOCK = depth.READ_BLOCK
BLOCKS = reference.BLOCKS
PILOT_STEPS = design.PILOT_STEPS
READOUTS = diagnostics.READOUTS


def checkpoints(cfg, endpoint=None, pilot=False):
    if endpoint is not None and endpoint != (PILOT_STEPS if pilot else 2000):
        raise ValueError("Unexpected endpoint")
    if pilot:
        return list(range(PILOT_STEPS+1))
    return list(design.STEPS if cfg["p"] == 200 else design.HIGH_STEPS)


def _fingerprint(net, opt, cfg, unit, step, warmup):
    # No future gate settings are part of the prefix. R2's fixed s is a buffer.
    key = dict(base_id=cfg["base_id"], schedule=cfg["schedule"], rwf=cfg["rwf"],
               buffers=digest(net.buffers()))
    return depth._fingerprint(depth._state(net, opt, key, unit, step, warmup))


def advance(net, opt, cfg, unit, step, pilot=False, probe=False):
    """MC noise is drawn once. Backward accumulates a single complete joint ELBO."""
    device = net.X.device
    start = depth._clock(device)
    base, made, scale, shift = heads.rates(cfg["schedule"], step, pilot)
    for group, rate in zip(opt.param_groups, (base, made), strict=True):
        group["lr"] = rate
    opt.zero_grad(set_to_none=True)
    policy = schedule(cfg, step, pilot)
    elbo = backward(net, noise(net, unit, step, MC), policy, BLOCKS[cfg["p"]])
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
    valid = torch.stack((elbo, norm)).isfinite().tolist()
    if not all(valid):
        reason = "nonfinite_gradient" if valid[0] else "nonfinite_elbo"
        return reason, depth._clock(device)-start, None, {}
    opt.step()
    with torch.no_grad():
        finite = torch.stack([p.abs().max() for p in net.parameters()] +
                             [net.q0.loc.abs().max()]).isfinite().all()
    elapsed = depth._clock(device)-start
    if not finite:
        return "nonfinite_adam_update", elapsed, float(norm), {}
    updates = {}
    if probe:
        if any(int(opt.state[p]["step"]) != step for p in net.parameters()):
            raise RuntimeError("Missing or reset Adam moments")
        updates.update(lr_base=base, lr_made=made, lr_w1_scale=scale, lr_w1_shift=shift,
                       grad_pre=norm, pre_elbo_per_n=elbo/len(net.X))
    return "", elapsed, float(norm), updates


@torch.no_grad()
def _readout(net, unit, xa, ya, xb, step):
    """Independent 500-draw readout. Keep the original 50-draw transform and reduction order."""
    a, b, full, train, pre = [], [], [], [], []
    gates, amplitude, saved = [], [], []
    for eps in noise(net, unit, None, DRAWS).split(READ_BLOCK):
        xi, logq = transform(net, eps)
        if not (xi.isfinite().all() and logq.isfinite().all()):
            return "nonfinite_posterior", {}, {}
        event = net.decoder.events(xi)
        a.append(net.decoder(xa, xi))
        b.append(net.decoder(xb, xi))
        full.append(net.decoder(xb, xi, policy=FULL))
        train.append(net.decoder.decode(net.X, xi, event["gate"],
                       lambda i, z, _h: pre.append(z) if i == 0 else None))
        gates.append(event["active"])
        amplitude.append(event["gate"])
        if net.layout.widths[0] == 200:
            saved.append(xi)
    a, b, train = torch.cat(a), torch.cat(b), torch.cat(train)
    scalars = {}
    diagnostics.legacy._prediction(scalars, "final_train", train, net.y)
    diagnostics.legacy._prediction(scalars, "final_a", a, ya)
    pred_b = b.mean(0)
    arrays = dict(pred_a=a.mean(0), pred_b=pred_b, pred_train=train.mean(0),
                  gates=torch.cat(gates), amplitudes=torch.cat(amplitude),
                  final_b=torch.stack((torch.cat(full).mean(0), pred_b, pred_b)),
                  final_variance=diagnostics.variance(torch.cat(pre)))
    if saved:
        arrays[f"xi_{step}"] = torch.cat(saved)
    return "", {k: v.cpu().numpy() for k, v in arrays.items()}, diagnostics.legacy._scalars(scalars)


def _reference(cfg, unit, x, y, xa, xb, states, arrays):
    """MSI pilot only. Replay without probes on the former U0-L0/H2 implementation."""
    net = prepare(cfg, unit, x, y).train()
    opt = heads.optimizer(net, cfg)
    verified = {}
    for step in range(1, PILOT_STEPS+1):
        check = step in states
        reason, _, _, _, stats = heads.advance(net, opt, cfg, unit, step, BLOCKS[cfg["p"]], check, True)
        if reason:
            raise ValueError("Original U0 replay failed: "+reason)
        if check:
            value = float(stats["pre_elbo_per_n"])
            observed = (_fingerprint(net, opt, cfg, unit, step, heads.PILOT_W),
                        digest(p.grad for p in net.parameters()), value)
            if observed != states[step]:
                raise ValueError(f"Reference model, gradients, Adam or ELBO mismatch at step {step}")
            if step == heads.PILOT_W and cfg["p"] == 200:
                verified["fixed_zero_error"] = _fixed_zero(net, cfg, unit)
    reason, result = reference._readout(net.eval(), unit, xa, xb)
    if reason:
        raise ValueError(reason)
    for key, expected in result.items():
        actual = arrays[key]
        if key == "amplitudes":
            actual = actual[:, :cfg["p"]]
        np.testing.assert_array_equal(actual, expected)
    return dict(verified_steps=list(states), final_reference=True, **verified)


def _fixed_zero(original, cfg, unit):
    """An extra pilot-only equivalence check, never a formal arm or an A candidate."""
    net = prepare(cfg, unit, original.X, original.y).train()
    net.decoder = LayerDecoder(net.layout, cfg["delta"]).to(net.X.device)
    net.q0 = FactoredBase(net.q0, net.layout.blocks[0][0],
                          net.X.new_zeros(net.layout.widths[1]), False)
    opt = optimizer(net, cfg)
    for step in range(1, heads.PILOT_W+1):
        reason, *_ = advance(net, opt, cfg, unit, step, pilot=True)
        if reason:
            raise ValueError(reason)
    with torch.no_grad():
        eps = noise(net, unit, "diagnostic", 64)
        xi, logq = transform(net, eps)
        ref, refq = transform(original, eps)
        values = ((net.q0.loc, original.q0.loc), (xi, ref), (logq, refq))
        for a, b in values:
            torch.testing.assert_close(a, b, atol=2.e-5, rtol=2.e-5)
        return [float((a-b).abs().max()) for a, b in values]


def _reload(cfg, unit, net, x, y, initial):
    """Restore a factored base into a fresh model, including the fixed R2 buffer."""
    copy = prepare(cfg, unit, x, y)
    copy.decoder = LayerDecoder(net.layout, cfg["delta"]).to(x.device)
    w = net.layout.blocks[0][0]
    copy.q0 = FactoredBase(copy.q0, w, x.new_zeros(len(initial)), cfg["learn_scale"])
    copy.load_state_dict(net.state_dict(), strict=True)
    with torch.no_grad():
        eps = noise(net, unit, "diagnostic", 64)
        for before, after in zip(transform(net, eps), transform(copy, eps), strict=True):
            if not torch.equal(before, after):
                raise ValueError("RWF state does not reproduce its posterior")


def _device():
    """Use the same math libraries and thread allocation in training and corner replay."""
    if CPU:
        reference._configure_cpu()
        return torch.device("cpu")
    configure_cuda()
    torch.cuda.reset_peak_memory_stats()
    return torch.device("cuda")


def cpu_observation():
    return dict(device="cpu", cpu_threads=torch.get_num_threads(), cpu_model=reference._cpu_model(),
                peak_rss_mb=reference._peak_rss_mb(), cpu_capability=torch.backends.cpu.get_cpu_capability(),
                mkl_cbwr=os.getenv("MKL_CBWR", ""))


def fit(cfg, run_seed, data, progress=None, pilot=False):
    reference._check_shapes(cfg["p"], data)
    return _run(cfg, run_seed, data, progress, pilot, _device())


def _run(cfg, run_seed, data, progress, pilot, device):
    if bool(pilot) != (run_seed == design.PILOT):
        raise ValueError("Pilot and formal seeds must be disjoint")
    if not pilot:
        if device.type != ("cpu" if CPU else "cuda"):
            raise ValueError("Cannot mix training devices in this batch")
        reference._check_shapes(cfg["p"], data)
    if set(data) != {"x", "y", "xa", "ya", "xb"}:
        raise ValueError("Unexpected validation or truth fields")
    start = depth._clock(device)
    x, y, xa, ya, xb = [torch.as_tensor(data[k], dtype=torch.float32, device=device)
                        for k in ("x", "y", "xa", "ya", "xb")]
    if not all(t.isfinite().all() for t in (x, y, xa, ya, xb)):
        raise ValueError("Nonfinite input")
    unit = streams(run_seed, cfg["p"])
    net, audit, initial = initialize(cfg, run_seed, unit, x, y)
    opt = optimizer(net, cfg)
    warm = heads.PILOT_W if pilot else cfg["warmup"]
    points = checkpoints(cfg, pilot=pilot)
    diff = design.PILOT_DIFF if pilot else design.DIFF
    nsteps = points[-1]
    common = pilot and cfg["gate"] == "G0" and cfg["rwf"] == "R0"
    times, norms, records, states, arrays = [], [], [], {}, {}
    storage = {k: [] for k in diagnostics.ARCHIVE}
    train_s = diag_s = score_s = pilot_check_s = 0.
    clipped = last_clip = last_probe = 0
    prefix = ""
    final = {}

    def peak():
        return torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else 0.

    def finish(done, reason="", failure_step=None):
        arrays.update({k: np.stack(v) for k, v in storage.items() if v})
        arrays["grad_norm"] = np.asarray(norms, dtype=np.float32)
        meta = dict(steps=done, train_s=train_s, score_s=score_s, diag_s=diag_s, pilot_check_s=pilot_check_s,
                    fit_wall_s=depth._clock(device)-start, numeric_failure=reason, failure_step=failure_step,
                    gpu=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
                    prefix_sha=prefix, peak_gpu_mb=peak(), probe_count=len(records),
                    peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20 if device.type == "cuda" else 0.,
                    steady_p90_s=float(np.quantile(times[2:], .9)) if len(times)>2 else None,
                    clip_count=clipped, mc=MC, draws=DRAWS if "pred_a" in arrays else 0, warmup=warm,
                    train_block=BLOCKS[cfg["p"]], read_block=READ_BLOCK, dim=net.layout.dim,
                    streams=unit, diagnostics=records, audit=audit, tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32, deterministic=torch.are_deterministic_algorithms_enabled(),
                    a_invalid=not bool(np.isfinite(arrays.get("pred_a", np.nan)).all()),
                    b_invalid=not bool(np.isfinite(arrays.get("pred_b", np.nan)).all()), **final)
        if device.type == "cpu":
            meta.update(cpu_observation())
        return meta, arrays

    for step in range(nsteps+1):
        probe = step in points
        old = None
        if step:
            if probe:
                with torch.no_grad():
                    old = tuple(v.clone() for v in coordinates(net))
            reason, elapsed, norm, updates = advance(net, opt, cfg, unit, step, pilot, probe)
            train_s += elapsed
            if reason:
                return finish(step-1, reason, step)
            norms.append(norm)
            clipped += int(norm > cfg["clip"])
            times.append(elapsed)
        else:
            updates = dict(zip(("lr_base","lr_made","lr_w1_scale","lr_w1_shift"),
                               heads.rates(cfg["schedule"], 1, pilot), strict=True))
        if probe:
            ts = depth._clock(device)
            if step:
                updates.update(clip_rate=(clipped-last_clip)/(step-last_probe), interval_steps=step-last_probe)
                if pilot and isinstance(net.q0, FactoredBase):
                    if cfg["rwf"] == "R2" and net.q0.s.tolist() != audit["s0"]:
                        raise ValueError("R2 log-scale changed")
                    if step == 1 and cfg["learn_scale"] and not torch.count_nonzero(net.q0.s.grad):
                        raise ValueError("No gradient to the RWF log-scale")
            last_clip, last_probe = clipped, step
            record, raw = diagnostics.checkpoint(net, unit, cfg, xa, ya, xb, step, pilot, updates,
                                                 old, initial, cfg["p"] == 200 and step in diff[:-1])
            records.append(record)
            for key in storage:
                storage[key].append(raw.pop(key))
            arrays.update(raw)
            if step == warm:
                prefix = _fingerprint(net, opt, cfg, unit, step, warm)
            diag_s += depth._clock(device)-ts
            if common and step in (warm, warm+1, heads.PILOT_SWITCH, heads.PILOT_SWITCH+1, nsteps):
                ts = depth._clock(device)
                states[step] = (prefix if step == warm else _fingerprint(net, opt, cfg, unit, step, warm),
                                digest(p.grad for p in net.parameters()), float(updates["pre_elbo_per_n"]))
                pilot_check_s += depth._clock(device)-ts
        if progress and (probe or step == 1 or step % 25 == 0):
            beat = dict(step=step, elapsed_s=time.perf_counter()-start, peak_gpu_mb=peak())
            if device.type == "cpu":
                beat.update(peak_rss_mb=reference._peak_rss_mb(), train_s=train_s, diag_s=diag_s)
            progress(beat)
    ts = depth._clock(device)
    if schedule(cfg, nsteps, pilot) != NATURAL:
        raise ValueError("Endpoint has not recovered the natural gates")
    reason, readout, final = _readout(net.eval(), unit, xa, ya, xb, nsteps)
    score_s = depth._clock(device)-ts
    if reason:
        return finish(nsteps, reason, nsteps)
    arrays.update(readout)
    if pilot:
        ts = depth._clock(device)
        if common:
            audit.update(_reference(cfg, unit, x, y, xa, xb, states, arrays))
        if isinstance(net.q0, FactoredBase):
            _reload(cfg, unit, net, x, y, initial)
            audit["verified_reload"] = True
        pilot_check_s += depth._clock(device)-ts
    return finish(nsteps)


@torch.no_grad()
def interactions(cfg, arrays, xb, xprime, pilot=False, device=None):
    """After the A lock, replay four corners with identical transformed joint draws."""
    if cfg["p"] != 200:
        raise ValueError("Two-variable differences belong to the oscillatory cohort")
    if device is None:
        device = _device()
    else:
        # Small numerical tests may run on a local machine without Slurm.
        device = torch.device(device)
        if not pilot and device.type != ("cpu" if CPU else "cuda"):
            raise ValueError("Cannot mix replay devices in this batch")
        if device.type == "cuda":
            configure_cuda()
    x = torch.as_tensor(xb, dtype=torch.float32, device=device)
    repl = torch.as_tensor(xprime, dtype=torch.float32, device=device)
    if repl.shape != (len(x), 6) or x.shape[1] != cfg["p"]:
        raise ValueError("Expected the six common replacement columns")
    corners = [x]
    for j in (0, 2, 4):
        for cols in ([j], [j+1], [j, j+1]):
            y = x.clone()
            y[:, [4+c for c in cols]] = repl[:, cols]
            corners.append(y)
    dec = LayerDecoder(layout(cfg["p"], cfg["hidden"]), cfg["delta"]).to(device)
    steps = design.PILOT_DIFF if pilot else design.DIFF
    result = {}
    for step in steps:
        key = f"xi_{step}"
        if key not in arrays:
            continue
        xi = torch.as_tensor(arrays[key], dtype=x.dtype, device=device)
        final = step == steps[-1]
        if xi.shape != (DRAWS if final else 64, dec.layout.dim):
            raise ValueError("Incorrect archived draw shape")
        controls = schedule(cfg, step, pilot)
        training = FULL if controls.full else controls
        forecasts = {}
        for policy in (FULL, training, NATURAL):
            if policy in forecasts:
                continue
            blocks = xi.split(READ_BLOCK) if final else (xi,)
            amps = [dec.amplitudes(dec.events(block), policy) for block in blocks]
            means = [torch.cat([dec.decode(y, block, gate) for block, gate in zip(blocks, amps)]).mean(0)
                     for y in corners]
            forecasts[policy] = torch.stack([torch.stack([means[0], *means[j:j+3]]) for j in (1,4,7)])
        pred = torch.stack([forecasts[k] for k in (FULL, training, NATURAL)]).cpu().numpy()
        original = arrays["final_b"] if final else arrays["probe_b"][checkpoints(cfg, pilot=pilot).index(step)]
        np.testing.assert_allclose(pred[:, 0, 0], original, atol=2.e-5, rtol=2.e-5)
        result[step] = pred
    return result
