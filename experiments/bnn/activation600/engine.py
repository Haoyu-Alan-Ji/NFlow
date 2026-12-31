"""Paired CPU training, independent readouts and post-lock four-corner replay."""
import os
import time

import numpy as np
import torch

from ..ablation4.engine import ADAM, DRAWS, MC
from ..depth_tuning import engine as depth
from ..depth_tuning.models import backward, digest, layout, noise, prepare, streams, transform
from ..multistart550 import models as smooth
from ..u_init import engine as reference, heads
from . import design, diagnostics
from .gates import FULL, NATURAL, LayerDecoder, schedule
from .model import check_reload, initialize, optimizer, rates

READ_BLOCK = depth.READ_BLOCK
BLOCK = depth.BLOCKS[200]
PILOT_STEPS = design.PILOT_STEPS
READOUTS = diagnostics.READOUTS


def checkpoints(cfg, endpoint=None, pilot=False):
    if endpoint is not None and endpoint != (PILOT_STEPS if pilot else 2000):
        raise ValueError("Unexpected endpoint")
    return list(range(PILOT_STEPS+1) if pilot else design.STEPS)


def _fingerprint(net, opt, cfg, unit, step):
    # Gate order does not affect the initial all-open prefix.
    key = {k: cfg[k] for k in ("base_id", "recipe", "activation")}
    key["buffers"] = digest(net.buffers())
    return depth._fingerprint(depth._state(net, opt, key, unit, step, step))


def advance(net, opt, cfg, unit, step, pilot=False, probe=False):
    """One full-batch MC gradient, one global clip, one Adam step and optional midpoint."""
    base, made, scale, shift = rates(cfg)
    if tuple(g["lr"] for g in opt.param_groups) != (base, made):
        raise ValueError("Learning-rate schedule changed")
    if probe:
        start = time.perf_counter()
        before = [(layer.conditioner.output.weight.detach().clone(),
                   layer.conditioner.output.bias.detach().clone()) for layer in net.flow.layers]
        w = net.layout.blocks[0][0]
        old = net.q0.loc[w].detach().clone()
        overhead = time.perf_counter()-start
    else:
        overhead = 0.
    start = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    elbo = backward(net, noise(net, unit, step, MC), schedule(cfg, step, pilot), BLOCK)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
    if not (elbo.isfinite() and norm.isfinite()):
        reason = "nonfinite_gradient" if elbo.isfinite() else "nonfinite_elbo"
        return reason, time.perf_counter()-start, overhead, None, {}
    opt.step()
    with torch.no_grad():
        finite = torch.stack([p.abs().max() for p in net.parameters()]).isfinite().all()
    elapsed = time.perf_counter()-start
    if not finite:
        return "nonfinite_adam_update", elapsed, overhead, float(norm), {}
    updates = {}
    if probe:
        start = time.perf_counter()
        if any(int(opt.state[p]["step"]) != step for p in net.parameters()):
            raise RuntimeError("Missing or reset Adam moments")
        heads._record_changes(net, before, updates)
        updates.update(lr_base=base, lr_made=made, lr_w1_scale=scale, lr_w1_shift=shift,
                       loc_step_rms=(net.q0.loc[w].detach()-old).square().mean().sqrt(),
                       grad_pre=norm, pre_elbo_per_n=elbo/len(net.X))
        overhead += time.perf_counter()-start
    return "", elapsed, overhead, float(norm), updates


@torch.no_grad()
def _readout(net, unit, xa, ya, xb, step):
    # Preserve the legacy 50-draw block order for both transformation and prediction.
    blocks = [transform(net, part) for part in noise(net, unit, None, DRAWS).split(READ_BLOCK)]
    xi, logq = map(torch.cat, zip(*blocks))
    if not (xi.isfinite().all() and logq.isfinite().all()):
        return "nonfinite_posterior", {}, {}
    check, values, train, a, margin = diagnostics.inspect_draws(
        net, xa, ya, xb, xi, logq, NATURAL, step, READ_BLOCK, {})
    gates, amplitudes, _, b, _ = values
    arrays = dict(pred_a=a, pred_b=b[2], pred_train=train, gates=gates, amplitudes=amplitudes,
                  gate_margin=margin, final_b=b, **{f"xi_{step}":xi})
    final = {"final_"+k: check[k] for k in ("train_mse", "train_r2", "train_pred_sd",
                                              "a_mse", "a_r2", "a_pred_sd")}
    return "", {k: v.cpu().numpy() for k, v in arrays.items()}, dict(final, final_check=check)


def _stamp(net, opt, objective):
    """Compare Adam moments by parameter, independent of the optimizer group layout."""
    return (float(objective), digest(net.parameters()), digest(p.grad for p in net.parameters()),
            digest(opt.state[p][k].reshape(-1) for p in net.parameters()
                   for k in ("step", "exp_avg", "exp_avg_sq")))


def _reference(cfg, unit, x, y, xa, xb, states, arrays):
    """Inject the matched template and noise into the original Smooth Full model."""
    template = prepare(cfg, unit, x, y)
    original = smooth.prepare(4, unit, x, y).train()
    original.load_state_dict(template.state_dict(), strict=True)
    original.template_index, original.template_dim = template.template_index, template.template_dim
    opt = torch.optim.Adam(original.parameters(), **ADAM)
    for step in range(1, PILOT_STEPS+1):
        opt.zero_grad(set_to_none=True)
        eps = noise(original, unit, step, MC)
        elbo = smooth.backward(original, eps, step <= design.PILOT_DIFF[0], BLOCK)
        torch.nn.utils.clip_grad_norm_(original.parameters(), cfg["clip"])
        opt.step()
        if step in states and _stamp(original, opt, elbo/len(x)) != states[step]:
            raise ValueError(f"Reference parameters, gradients, Adam or ELBO changed at {step}")
    reason, result = reference._readout(original.eval(), unit, xa, xb)
    if reason:
        raise ValueError(reason)
    for key, expected in result.items():
        actual = arrays[key][:, :cfg["p"]] if key == "amplitudes" else arrays[key]
        np.testing.assert_array_equal(actual, expected)
    return dict(verified_steps=list(states), final_reference=True)


def cpu_observation():
    return dict(device="cpu", cpu_threads=torch.get_num_threads(), cpu_model=reference._cpu_model(),
                peak_rss_mb=reference._peak_rss_mb(), cpu_capability=torch.backends.cpu.get_cpu_capability(),
                mkl_cbwr=os.getenv("MKL_CBWR", ""))


def fit(cfg, run_seed, data, progress=None, pilot=False):
    reference._check_shapes(cfg["p"], data)
    reference._configure_cpu()
    return _run(cfg, run_seed, data, progress, pilot)


def _run(cfg, run_seed, data, progress, pilot):
    if bool(pilot) != (run_seed == design.PILOT):
        raise ValueError("Pilot and formal seeds must be disjoint")
    if not pilot:
        reference._check_shapes(cfg["p"], data)
    if set(data) != {"x", "y", "xa", "ya", "xb"}:
        raise ValueError("Expected only train, noisy A and held-out inputs")
    start = time.perf_counter()
    x, y, xa, ya, xb = [torch.as_tensor(data[k], dtype=torch.float32, device="cpu")
                        for k in ("x", "y", "xa", "ya", "xb")]
    if not all(t.isfinite().all() for t in (x, y, xa, ya, xb)):
        raise ValueError("Nonfinite input")
    unit = streams(run_seed, cfg["p"])
    net, audit = initialize(cfg, unit, x, y)
    audit["activation_probe_indices"] = diagnostics.indices(len(x))
    opt = optimizer(net, cfg)
    points = checkpoints(cfg, pilot=pilot)
    diff = design.PILOT_DIFF if pilot else design.DIFF
    warm, delayed, nsteps = diff
    common = pilot and cfg["activation"] == "R" and cfg["recipe"] == "A"
    times, norms, records, states = [], [], [], {}
    arrays = dict(activation_id=np.asarray(cfg["activation"]))
    storage = {k: [] for k in diagnostics.ARCHIVE}
    train_s = diag_s = score_s = pilot_check_s = 0.
    clipped = last_clip = last_probe = 0
    prefix = ""
    final = {}

    def finish(done, reason="", failure_step=None):
        arrays.update({k: np.stack(v) for k, v in storage.items() if v})
        arrays["grad_norm"] = np.asarray(norms, dtype=np.float32)
        meta = dict(steps=done, train_s=train_s, score_s=score_s, diag_s=diag_s, pilot_check_s=pilot_check_s,
                    fit_wall_s=time.perf_counter()-start, numeric_failure=reason, failure_step=failure_step,
                    gpu="CPU", prefix_sha=prefix, peak_gpu_mb=0., peak_reserved_mb=0., probe_count=len(records),
                    steady_p90_s=float(np.quantile(times[2:], .9)) if len(times)>2 else None,
                    clip_count=clipped, mc=MC, draws=DRAWS if "pred_a" in arrays else 0, warmup=warm,
                    train_block=BLOCK, read_block=READ_BLOCK, dim=net.layout.dim,
                    streams=unit, diagnostics=records, audit=audit, tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32, deterministic=torch.are_deterministic_algorithms_enabled(),
                    a_invalid=not bool(np.isfinite(arrays.get("pred_a", np.nan)).all()),
                    b_invalid=not bool(np.isfinite(arrays.get("pred_b", np.nan)).all()),
                    **cpu_observation(), **final)
        return meta, arrays

    for step in range(nsteps+1):
        probe = step in points
        if step:
            reason, elapsed, dt, norm, updates = advance(net, opt, cfg, unit, step, pilot, probe)
            train_s += elapsed
            diag_s += dt
            if reason:
                return finish(step-1, reason, step)
            norms.append(norm)
            clipped += int(norm > cfg["clip"])
            times.append(elapsed)
        else:
            updates = dict(zip(("lr_base","lr_made","lr_w1_scale","lr_w1_shift"), rates(cfg), strict=True))
        if probe:
            ts = time.perf_counter()
            if step:
                updates.update(clip_rate=(clipped-last_clip)/(step-last_probe), interval_steps=step-last_probe)
            last_clip, last_probe = clipped, step
            record, raw = diagnostics.checkpoint(net, unit, cfg, xa, ya, xb, step, pilot, updates, step in diff[:-1])
            records.append(record)
            for key in storage:
                storage[key].append(raw.pop(key))
            arrays.update(raw)
            if step == warm:
                prefix = _fingerprint(net, opt, cfg, unit, step)
            diag_s += time.perf_counter()-ts
            if common and step in (warm, warm+1, delayed, delayed+1, nsteps):
                ts = time.perf_counter()
                states[step] = _stamp(net, opt, updates["pre_elbo_per_n"])
                pilot_check_s += time.perf_counter()-ts
        if progress and (probe or step == 1 or step % 25 == 0):
            progress(dict(step=step, elapsed_s=time.perf_counter()-start, peak_gpu_mb=0.,
                          peak_rss_mb=reference._peak_rss_mb(), train_s=train_s, diag_s=diag_s))
    ts = time.perf_counter()
    if schedule(cfg, nsteps, pilot) != NATURAL:
        raise ValueError("Endpoint did not use natural gates")
    reason, readout, final = _readout(net.eval(), unit, xa, ya, xb, nsteps)
    score_s = time.perf_counter()-ts
    if reason:
        return finish(nsteps, reason, nsteps)
    arrays.update(readout)
    if pilot:
        ts = time.perf_counter()
        if common:
            audit.update(_reference(cfg, unit, x, y, xa, xb, states, arrays))
        check_reload(cfg, unit, net)
        audit["verified_reload"] = True
        pilot_check_s += time.perf_counter()-ts
    return finish(nsteps)


@torch.no_grad()
def interactions(cfg, arrays, xb, xprime, pilot=False, device=None):
    """Directly decode archived transformed samples. No labels enter this replay."""
    if device is None:
        reference._configure_cpu()
    elif torch.device(device).type != "cpu":
        raise ValueError("CPU replay only")
    if str(np.asarray(arrays["activation_id"]).item()) != cfg["activation"]:
        raise ValueError("Wrong archived activation")
    x = torch.as_tensor(xb, dtype=torch.float32, device="cpu")
    repl = torch.as_tensor(xprime, dtype=torch.float32, device="cpu")
    if repl.shape != (len(x), 6) or x.shape[1] != cfg["p"]:
        raise ValueError("Expected the six common replacement columns")
    corners = [x]
    for j in (0, 2, 4):
        for cols in ([j], [j+1], [j, j+1]):
            y = x.clone()
            y[:, [4+c for c in cols]] = repl[:, cols]
            corners.append(y)
    dec = LayerDecoder(layout(cfg["p"], cfg["hidden"]), cfg["delta"], cfg["activation"])
    steps = design.PILOT_DIFF if pilot else design.DIFF
    result = {}
    for step in steps:
        key = f"xi_{step}"
        if key not in arrays:
            continue
        xi = torch.as_tensor(arrays[key], dtype=x.dtype, device="cpu")
        final = step == steps[-1]
        if xi.shape != (DRAWS if final else 64, dec.layout.dim):
            raise ValueError("Incorrect archived draw shape")
        controls = schedule(cfg, step, pilot)
        forecasts = {}
        for policy in (FULL, controls, NATURAL):
            if policy in forecasts:
                continue
            blocks = xi.split(READ_BLOCK) if final else (xi,)
            amps = [dec.amplitudes(dec.events(block), policy) for block in blocks]
            means = [torch.cat([dec.decode(y, block, gate) for block, gate in zip(blocks, amps)]).mean(0)
                     for y in corners]
            forecasts[policy] = torch.stack([torch.stack([means[0], *means[j:j+3]]) for j in (1,4,7)])
        pred = torch.stack([forecasts[k] for k in (FULL, controls, NATURAL)]).cpu().numpy()
        original = arrays["final_b"] if final else arrays["probe_b"][checkpoints(cfg, pilot=pilot).index(step)]
        np.testing.assert_allclose(pred[:, 0, 0], original, atol=2.e-5, rtol=2.e-5)
        result[step] = pred
    return result
