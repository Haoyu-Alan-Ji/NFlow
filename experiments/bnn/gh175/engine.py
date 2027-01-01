"""GH175 matched prefixes, independent continuations and post-lock readouts."""
from pathlib import Path
import time

import numpy as np
import torch

from ..depth_tuning.models import streams
from ..gh103 import latent
from ..gh103.engine import _archived, _mean
from ..gh500.engine import BLOCK, DRAWS, MC, READ_BLOCK, _fingerprint, cpu_observation, reference
from ..gh500.model import layout
from ..gh425 import diagnostics, gates
from ..gh425.engine import advance
from . import design, model
from ..gh425.gates import FULL, NATURAL, LayerDecoder, schedule
from .model import initialize, optimizer, rates, restore, verify_prefix


def _continuous_pilot(cfg, unit, x, y, hashes, expected):
    """No save, restore, probes or optimizer reset in the independent pilot path."""
    net, _ = initialize(cfg, unit, x, y)
    opt = optimizer(net, cfg)
    anchor = design.boundaries(cfg, True)[1]
    for step in range(1, anchor+2):
        if step == anchor+1:
            gates.install(net, cfg["cutoff"])
        if advance(net, opt, cfg, unit, step, pilot=True, probe=False)[0]:
            raise ValueError("Pilot continuous reference failed")
        if str(step) in hashes and _fingerprint(net, opt, cfg, unit, step, True) != hashes[str(step)]:
            raise ValueError("Shared segment differs from an uninterrupted fit")
    if _fingerprint(net, opt, cfg, unit, anchor+1, True) != expected:
        raise ValueError("Restored and continuous first natural updates differ")
    return anchor+1


def fit(t, data, progress=None, pilot=False, checkpoint=None, branch_path=None, failed_prefix=None):
    reference._check_shapes(t["config"]["p"], data)
    reference._configure_cpu()
    return _run(t, data, progress, pilot, checkpoint, branch_path, failed_prefix)


def _run(t, data, progress=None, pilot=False, checkpoint=None, branch_path=None, failed_prefix=None):
    cfg, run_seed, group = t["config"], t["run_seed"], t["group"]
    model.registered(t, pilot)
    if not pilot:
        reference._check_shapes(cfg["p"], data)
    if set(data) != {"x", "y", "xa", "ya", "xb"}:
        raise ValueError("Expected only train, noisy A and held-out inputs")
    branch = group == "X"
    if checkpoint is None:
        raise ValueError("Missing prefix path")
    if not branch and (branch_path is not None or Path(checkpoint).exists() or Path(checkpoint).is_symlink()):
        raise ValueError("A prefix must have a fresh output path and no branch")
    if branch and (branch_path is None or Path(checkpoint).resolve() == Path(branch_path).resolve()
                   or Path(branch_path).exists() or Path(branch_path).is_symlink()):
        raise ValueError("Branches must have separate writable snapshots")
    start = time.perf_counter()
    x, y, xa, ya, xb = [torch.as_tensor(data[k], dtype=torch.float32, device="cpu")
                        for k in ("x", "y", "xa", "ya", "xb")]
    if not all(z.isfinite().all() for z in (x, y, xa, ya, xb)):
        raise ValueError("Nonfinite input")
    unit = streams(run_seed, cfg["p"])
    extra = latent.extra_seeds(run_seed)
    net, audit = initialize(cfg, unit, x, y)
    audit["activation_probe_indices"] = diagnostics.indices(len(x))
    tau0 = float(net.q0.loc[-2].detach())
    opt = optimizer(net, cfg)
    points = design.checkpoints(cfg, pilot)
    diff = design.diff(cfg, pilot)
    warm, delayed, nsteps = design.boundaries(cfg, pilot)
    prefixes = (3, 4, 5) if pilot else (225, 300, 375)
    origin = delayed if branch else 0
    times, norms, records = [], [], []
    arrays = dict(activation_id=np.asarray(cfg["activation"]), config_id=np.asarray(t["config_id"]),
                  group=np.asarray(group), cutoff=np.asarray(cfg["cutoff"]),
                  shifted=np.asarray(False), shift_vector=np.zeros(net.layout.dim, np.float32))
    storage = {k: [] for k in diagnostics.ARCHIVE}
    train_s = diag_s = score_s = pilot_check_s = intervention_s = snapshot_s = 0.
    clipped = last_clip = 0
    last_probe = origin
    hashes, final = {}, {}
    continuity_updates = 0

    def finish(done, reason="", failure_step=None):
        arrays.update({k: np.stack(v) for k, v in storage.items() if v})
        arrays["grad_norm"] = np.asarray(norms, dtype=np.float32)
        steps = [r["step"] for r in records]
        arrays["probe_steps"] = np.asarray(steps, dtype=np.int32)
        meta = dict(steps=done, updates=done-origin, start_step=origin, train_s=train_s, score_s=score_s,
                    diag_s=diag_s, pilot_check_s=pilot_check_s, intervention_s=intervention_s,
                    continuity_updates=continuity_updates,
                    snapshot_s=snapshot_s, shift={}, tau0=tau0, extra_seeds=extra,
                    cutoff=cfg["cutoff"], fit_wall_s=time.perf_counter()-start,
                    numeric_failure=reason, failure_step=failure_step, gpu="CPU",
                    prefix_sha=hashes.get(str(prefixes[1]), ""), prefix_hashes=hashes,
                    peak_gpu_mb=0., peak_reserved_mb=0., probe_count=len(records), gh_last_step=delayed,
                    probe_steps=steps, replay_steps=[s for s in diff if f"xi_{s}" in arrays],
                    steady_p90_s=float(np.quantile(times[2:], .9)) if len(times)>2 else None,
                    clip_count=clipped, mc=MC, draws=DRAWS if "pred_a" in arrays else 0, warmup=warm,
                    train_block=BLOCK, read_block=READ_BLOCK, dim=net.layout.dim,
                    streams=unit, diagnostics=records, audit=audit, tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32, deterministic=torch.are_deterministic_algorithms_enabled(),
                    a_invalid=branch and not bool(np.isfinite(arrays.get("pred_a", np.nan)).all()),
                    b_invalid=branch and not bool(np.isfinite(arrays.get("pred_b", np.nan)).all()),
                    **cpu_observation(), **final)
        return meta, arrays

    if failed_prefix is not None:
        # A failed shared start disqualifies its branches without consuming new updates.
        if (not branch or not failed_prefix["numeric_failure"] or
                failed_prefix["task"] != design.prefix_for(t)):
            raise ValueError("Invalid numerical failure provenance")
        hashes = failed_prefix["prefix_hashes"]
        origin = failed_prefix["steps"]
        return finish(origin, "prefix:"+failed_prefix["numeric_failure"], failed_prefix["failure_step"])

    if branch:
        ts = time.perf_counter()
        state = model.load_prefix(checkpoint, t, net, opt, unit, pilot)
        hashes = state["prefix_hashes"]
        del state
        snapshot_s += time.perf_counter()-ts
        ts = time.perf_counter()
        gates.install(net, cfg["cutoff"])
        intervention_s = time.perf_counter()-ts
        ts = time.perf_counter()
        model.save(branch_path, t, data, net, opt, unit, hashes, pilot)
        snapshot_s += time.perf_counter()-ts
        if pilot:
            audit["verified_reload"] = True

    for step in range(origin, t["endpoint"]+1):
        probe = step in points
        if step > origin:
            reason, elapsed, dt, norm, updates = advance(net, opt, cfg, unit, step, pilot, probe)
            train_s += elapsed
            diag_s += dt
            if reason:
                return finish(step-1, reason, step)
            if pilot and branch and step == origin+1:
                ts = time.perf_counter()
                stamp = _fingerprint(net, opt, cfg, unit, step, True)
                continuity_updates = _continuous_pilot(cfg, unit, x, y, hashes, stamp)
                audit["verified_continuation"] = True
                pilot_check_s += time.perf_counter()-ts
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
            if step == origin and branch:
                xi = torch.from_numpy(raw[f"xi_{origin}"])
                details, original = diagnostics.original_readout(net.decoder, xi, xb)
                record["original_cutoff_zero"] = details
                arrays.update(original)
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
    if not branch:
        ts = time.perf_counter()
        model.save(checkpoint, t, data, net, opt, unit, hashes, pilot)
        snapshot_s += time.perf_counter()-ts
        if pilot:
            audit["verified_reload"] = True
        return finish(delayed)
    if schedule(cfg, nsteps, pilot) != NATURAL:
        raise ValueError("Endpoint did not use natural gates")
    ts = time.perf_counter()
    reason, readout, final = diagnostics.readout(net.eval(), unit, xa, ya, xb, nsteps)
    score_s = time.perf_counter()-ts
    if reason:
        return finish(nsteps, reason, nsteps)
    arrays.update(readout)
    return finish(nsteps)


def _decoder(t, arrays, device):
    if device is None:
        reference._configure_cpu()
    elif torch.device(device).type != "cpu":
        raise ValueError("CPU replay only")
    model.registered(t, t["cohort"] == "pilot")
    cfg = t["config"]
    group = t["group"]
    tags = dict(activation_id=cfg["activation"], config_id=t["config_id"],
                group=group, cutoff=cfg["cutoff"], shifted=False)
    if (cfg != design.config(t["name"]) or t["name"] not in design.NEW
            or any(np.asarray(arrays[k]).item() != v for k, v in tags.items())):
        raise ValueError("Wrong archived GH175 configuration or intervention")
    spec = layout(cfg["p"], cfg["hidden"])
    d = np.asarray(arrays["shift_vector"])
    if d.shape != (spec.dim,) or d.any():
        raise ValueError("GH175 does not use posterior translation")
    return LayerDecoder(spec, cfg["delta"], cfg["activation"], tags["cutoff"])


@torch.no_grad()
def replay(t, arrays, data, pilot=False, device=None):
    """Recompute all natural endpoint forecasts from the archived 500 joint draws."""
    dec = _decoder(t, arrays, device)
    step = design.boundaries(t["config"], pilot)[-1]
    xi, event = _archived(dec, arrays, step, True)
    origin = design.boundaries(t["config"], pilot)[1]
    branch_xi, _ = _archived(dec, arrays, origin, False)
    xb = torch.as_tensor(data["xb"], dtype=torch.float32, device="cpu")
    _, raw = diagnostics.original_readout(dec, branch_xi, xb)
    for key, value in raw.items():
        np.testing.assert_allclose(value, arrays[key], atol=2.e-5, rtol=2.e-5)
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
