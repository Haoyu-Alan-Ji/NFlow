"""GH103 CPU fits. The prefix is an independent task, shared by two read-only restores."""
from pathlib import Path
import time

import numpy as np
import torch

from ..depth_tuning.models import streams
from ..gh500.engine import (BLOCK, DRAWS, MC, READ_BLOCK, _fingerprint, advance,
                            cpu_observation, reference)
from ..gh500.model import check_reload, initialize, layout, optimizer, rates
from . import design, diagnostics, gates, latent, model, shift, templates
from .gates import FULL, NATURAL, LayerDecoder, schedule
from .model import restore


def fit(t, data, progress=None, pilot=False, checkpoint=None, branch_path=None):
    reference._check_shapes(t["config"]["p"], data)
    reference._configure_cpu()
    return _run(t, data, progress, pilot, checkpoint, branch_path)


def _run(t, data, progress=None, pilot=False, checkpoint=None, branch_path=None):
    cfg, run_seed, group = t["config"], t["run_seed"], t["group"]
    if t != design.make(group, t["source_data_seed"], t["source_r"], t["target_data_seed"], pilot):
        raise ValueError("Unregistered GH103 trajectory")
    if not pilot:
        reference._check_shapes(cfg["p"], data)
    if set(data) != {"x", "y", "xa", "ya", "xb"}:
        raise ValueError("Expected only train, noisy A and held-out inputs")
    branch, prefix = group in design.BRANCHES, group == "prefix"
    if (branch or prefix) and checkpoint is None:
        raise ValueError("Missing prefix path")
    if branch and (branch_path is None or Path(checkpoint).resolve() == Path(branch_path).resolve()):
        raise ValueError("Branches must have separate writable snapshots")
    start = time.perf_counter()
    x, y, xa, ya, xb = [torch.as_tensor(data[k], dtype=torch.float32, device="cpu")
                        for k in ("x", "y", "xa", "ya", "xb")]
    if not all(z.isfinite().all() for z in (x, y, xa, ya, xb)):
        raise ValueError("Nonfinite input")
    unit = streams(run_seed, cfg["p"])
    extra = latent.extra_seeds(run_seed)
    net, audit = initialize(cfg, unit, x, y)
    audit.update(templates.describe(net, unit), activation_probe_indices=diagnostics.old.indices(len(x)))
    if group == "1":
        model.flip(net, audit)
    tau0 = float(net.q0.loc[-2].detach())
    opt = optimizer(net, cfg)
    points = design.checkpoints(cfg, pilot)
    diff = design.diff(cfg, pilot)
    warm, delayed, nsteps = design.boundaries(cfg, pilot)
    prefixes = (3, 4, 5) if pilot else (225, 300, 375)
    origin = delayed if branch else 0
    times, norms, records = [], [], []
    arrays = dict(activation_id=np.asarray(cfg["activation"]), config_id=np.asarray(t["config_id"]),
                  group=np.asarray(group), cutoff=np.asarray(gates.cutoff(group)),
                  shifted=np.asarray(group == "2A"), shift_vector=np.zeros(net.layout.dim, np.float32))
    storage = {k: [] for k in diagnostics.ARCHIVE}
    train_s = diag_s = score_s = pilot_check_s = intervention_s = snapshot_s = 0.
    clipped = last_clip = 0
    last_probe = origin
    hashes, final, intervention = {}, {}, {}

    def finish(done, reason="", failure_step=None):
        arrays.update({k: np.stack(v) for k, v in storage.items() if v})
        arrays["grad_norm"] = np.asarray(norms, dtype=np.float32)
        steps = [r["step"] for r in records]
        arrays["probe_steps"] = np.asarray(steps, dtype=np.int32)
        meta = dict(steps=done, updates=done-origin, start_step=origin, train_s=train_s, score_s=score_s,
                    diag_s=diag_s, pilot_check_s=pilot_check_s, intervention_s=intervention_s,
                    snapshot_s=snapshot_s, shift=intervention, tau0=tau0, extra_seeds=extra,
                    cutoff=gates.cutoff(group), fit_wall_s=time.perf_counter()-start,
                    numeric_failure=reason, failure_step=failure_step, gpu="CPU",
                    prefix_sha=hashes.get(str(prefixes[1]), ""), prefix_hashes=hashes,
                    peak_gpu_mb=0., peak_reserved_mb=0., probe_count=len(records), gh_last_step=delayed,
                    probe_steps=steps, replay_steps=[s for s in diff if f"xi_{s}" in arrays],
                    steady_p90_s=float(np.quantile(times[2:], .9)) if len(times)>2 else None,
                    clip_count=clipped, mc=MC, draws=DRAWS if "pred_a" in arrays else 0, warmup=warm,
                    train_block=BLOCK, read_block=READ_BLOCK, dim=net.layout.dim,
                    streams=unit, diagnostics=records, audit=audit, tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32, deterministic=torch.are_deterministic_algorithms_enabled(),
                    a_invalid=not prefix and not bool(np.isfinite(arrays.get("pred_a", np.nan)).all()),
                    b_invalid=not prefix and not bool(np.isfinite(arrays.get("pred_b", np.nan)).all()),
                    **cpu_observation(), **final)
        return meta, arrays

    def snapshot(path):
        nonlocal snapshot_s, pilot_check_s
        ts = time.perf_counter()
        model.save(path, t, net, opt, unit, hashes, pilot, intervention)
        snapshot_s += time.perf_counter()-ts
        if pilot:
            ts = time.perf_counter()
            model.verify_snapshot(t, data, path, net, hashes, pilot)
            audit["verified_reload"] = True
            pilot_check_s += time.perf_counter()-ts

    if branch:
        ts = time.perf_counter()
        hashes = model.load(checkpoint, design.prefix_for(t), net, opt, unit, pilot)["prefix_hashes"]
        snapshot_s += time.perf_counter()-ts
        ts = time.perf_counter()
        if group == "2A":
            try:
                intervention = shift.intervene(net, run_seed)
            except FloatingPointError as exc:
                return finish(origin, str(exc), origin)
            arrays["shift_vector"] = net.flow.translation.cpu().numpy().copy()
        else:
            gates.install(net)
        intervention_s = time.perf_counter()-ts
        snapshot(branch_path)

    for step in range(origin, t["endpoint"]+1):
        probe = step in points
        if step > origin:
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
            if step > origin:
                updates.update(clip_rate=(clipped-last_clip)/(step-last_probe), interval_steps=step-last_probe)
            last_clip, last_probe = clipped, step
            try:
                record, raw = diagnostics.checkpoint(net, unit, cfg, xa, ya, xb, step, pilot, updates,
                                                     step in (*diff[:-1], *prefixes), extra["high"])
            except FloatingPointError as exc:
                return finish(step, str(exc), step)
            records.append(record)
            for key in storage:
                storage[key].append(raw.pop(key))
            arrays.update(raw)
            if step in prefixes and not branch:
                hashes[str(step)] = _fingerprint(net, opt, cfg, unit, step, pilot)
            diag_s += time.perf_counter()-ts
        if progress and (probe or step == origin+1 or step % 25 == 0):
            progress(dict(step=step, elapsed_s=time.perf_counter()-start, peak_gpu_mb=0.,
                          peak_rss_mb=reference._peak_rss_mb(), train_s=train_s, diag_s=diag_s))
    if prefix:
        snapshot(checkpoint)
        return finish(delayed)
    if schedule(cfg, nsteps, pilot) != NATURAL:
        raise ValueError("Endpoint did not use natural gates")
    ts = time.perf_counter()
    reason, readout, final = diagnostics.readout(net.eval(), unit, xa, ya, xb, nsteps)
    score_s = time.perf_counter()-ts
    if reason:
        return finish(nsteps, reason, nsteps)
    arrays.update(readout)
    if pilot and not branch:
        ts = time.perf_counter()
        check_reload(cfg, unit, net)
        audit["verified_reload"] = True
        pilot_check_s += time.perf_counter()-ts
    return finish(nsteps)


def _decoder(t, arrays, device):
    if device is None:
        reference._configure_cpu()
    elif torch.device(device).type != "cpu":
        raise ValueError("CPU replay only")
    cfg = t["config"]
    group = t["group"]
    tags = dict(activation_id=cfg["activation"], config_id=t["config_id"],
                group=group, cutoff=gates.cutoff(group), shifted=group == "2A")
    if (cfg != design.config(group)
            or any(np.asarray(arrays[k]).item() != v for k, v in tags.items())):
        raise ValueError("Wrong archived GH103 configuration or intervention")
    spec = layout(cfg["p"], cfg["hidden"])
    d = np.asarray(arrays["shift_vector"])
    if d.shape != (spec.dim,) or (group != "2A" and d.any()):
        raise ValueError("Inconsistent translation")
    if group == "2A":
        j, p = spec.J, cfg["p"]
        if (d[:j].any() or d[j+p:-2].any() or d[-1] or not np.all(d[j:j+p] == d[j])
                or not np.isclose(-d[j]*p, d[-2], rtol=2.e-7, atol=0)):
            raise ValueError("Incorrect common direction")
    return LayerDecoder(spec, cfg["delta"], cfg["activation"], tags["cutoff"])


def _archived(dec, arrays, step, final):
    # The stored draws already include any fixed translation. Verify using
    # the independent pre-translation record, never feed that record to decode.
    xi = torch.as_tensor(arrays[f"xi_{step}"], device="cpu")
    if xi.dtype != torch.float32 or xi.shape != (DRAWS if final else 64, dec.layout.dim):
        raise ValueError("Incorrect archived draw shape")
    row = None if final else list(arrays["probe_steps"]).index(step)
    def column(k):
        return arrays[k] if final else arrays["probe_"+k][row]
    j = dec.layout.J
    np.testing.assert_array_equal(xi[:, j:].numpy(), column("flow_tail")+arrays["shift_vector"][j:])
    event = dec.events(xi)
    np.testing.assert_array_equal(event.get("raw_margin", event["margin"]).numpy(), column("raw_margin"))
    np.testing.assert_array_equal(event["margin"].numpy(), column("effective_margin"))
    np.testing.assert_array_equal(event["active"].numpy(), column("gates"))
    np.testing.assert_allclose(event["gate"].numpy(), column("amplitudes"), atol=2.e-7, rtol=1.e-6)
    return xi, event


def _mean(dec, x, blocks, amps):
    return torch.cat([dec.decode(x, b, a) for b, a in zip(blocks, amps, strict=True)]).mean(0)


@torch.no_grad()
def replay(t, arrays, data, pilot=False, device=None):
    """Recompute all natural endpoint forecasts from the archived 500 joint draws."""
    dec = _decoder(t, arrays, device)
    step = design.boundaries(t["config"], pilot)[-1]
    xi, event = _archived(dec, arrays, step, True)
    result = dict(gates=event["active"].numpy(), amplitudes=event["gate"].numpy(),
                  gate_margin=event["margin"].numpy())
    for k, name in (("x", "pred_train"), ("xa", "pred_a"), ("xb", "pred_b")):
        x = torch.as_tensor(data[k], dtype=xi.dtype, device="cpu")
        result[name] = _mean(dec, x, xi.split(READ_BLOCK), event["gate"].split(READ_BLOCK)).numpy()
    for key, value in result.items():
        np.testing.assert_allclose(value, arrays[key], atol=2.e-5, rtol=2.e-5)
    return result


@torch.no_grad()
def interactions(t, arrays, xb, xprime, pilot=False, device=None):
    """Directly decode archived transformed samples at the four corners after A lock."""
    dec = _decoder(t, arrays, device)
    cfg = t["config"]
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
    steps = design.diff(cfg, pilot)
    result = {}
    for step in steps:
        if f"xi_{step}" not in arrays:
            continue
        final = step == steps[-1]
        xi, event = _archived(dec, arrays, step, final)
        controls = schedule(cfg, step, pilot)
        forecasts = {}
        for policy in (FULL, controls, NATURAL):
            if policy in forecasts:
                continue
            block = READ_BLOCK if final else len(xi)
            amps = dec.amplitudes(event, policy).split(block)
            means = [_mean(dec, y, xi.split(block), amps) for y in corners]
            forecasts[policy] = torch.stack([torch.stack([means[0], *means[j:j+3]]) for j in (1,4,7)])
        pred = torch.stack([forecasts[k] for k in (FULL, controls, NATURAL)]).cpu().numpy()
        original = arrays["final_b"] if final else arrays["probe_b"][list(arrays["probe_steps"]).index(step)]
        np.testing.assert_allclose(pred[:, 0, 0], original, atol=2.e-5, rtol=2.e-5)
        result[step] = pred
    return result
