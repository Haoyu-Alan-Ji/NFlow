"""GH425 fits. Reuse GH103 probes and replay format with fixed per-fit Adam rates."""
from pathlib import Path
import time

import numpy as np
import torch

from ..depth_tuning.models import backward, noise, streams
from ..gh103 import latent
from ..gh103.engine import _archived, _mean
from ..gh500.engine import BLOCK, DRAWS, MC, READ_BLOCK, _fingerprint, cpu_observation, reference
from ..gh500.model import check_reload, layout
from . import design, diagnostics, gates, model
from .gates import FULL, NATURAL, LayerDecoder, schedule
from .model import initialize, optimizer, rates, restore, verify_prefix


def advance(net, opt, cfg, unit, step, pilot=False, probe=False):
    """One GH500 update. No learning rate scheduler runs during the warmup or release."""
    base, made, scale, shift = rates(cfg)
    if tuple(g["lr"] for g in opt.param_groups) != (base, made):
        raise ValueError("Learning-rate schedule changed")
    start = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    elbo = backward(net, noise(net, unit, step, MC), schedule(cfg, step, pilot), BLOCK)
    updates, overhead = {}, 0.
    if probe:
        ts = time.perf_counter()
        before, updates = diagnostics.before_clip(opt)
        overhead = time.perf_counter()-ts
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
    if not (elbo.isfinite() and norm.isfinite()):
        reason = "nonfinite_gradient" if elbo.isfinite() else "nonfinite_elbo"
        return reason, time.perf_counter()-start-overhead, overhead, None, {}
    opt.step()
    with torch.no_grad():
        finite = torch.stack([p.abs().max() for p in net.parameters()]).isfinite().all()
    elapsed = time.perf_counter()-start-overhead
    if not finite:
        return "nonfinite_adam_update", elapsed, overhead, float(norm), {}
    if probe:
        ts = time.perf_counter()
        diagnostics.after_step(net, opt, before, updates, step)
        updates.update(lr_base=base, lr_made=made, lr_w1_scale=scale, lr_w1_shift=shift,
                       grad_pre=norm, pre_elbo_per_n=elbo/len(net.X))
        overhead += time.perf_counter()-ts
    return "", elapsed, overhead, float(norm), updates


def fit(t, data, progress=None, pilot=False, checkpoint=None, branch_path=None):
    reference._check_shapes(t["config"]["p"], data)
    reference._configure_cpu()
    return _run(t, data, progress, pilot, checkpoint, branch_path)


def _run(t, data, progress=None, pilot=False, checkpoint=None, branch_path=None):
    cfg, run_seed, group = t["config"], t["run_seed"], t["group"]
    if t["name"] not in design.NEW or t != design.make(t["name"], t["data_seed"], t["r"], pilot=pilot):
        raise ValueError("Unregistered GH425 trajectory")
    if not pilot:
        reference._check_shapes(cfg["p"], data)
    if set(data) != {"x", "y", "xa", "ya", "xb"}:
        raise ValueError("Expected only train, noisy A and held-out inputs")
    branch = group == "C"
    if branch and checkpoint is None:
        raise ValueError("Missing prefix path")
    if not branch and (checkpoint is not None or branch_path is not None):
        raise ValueError("Only C fits may resume a prefix")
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

    def finish(done, reason="", failure_step=None):
        arrays.update({k: np.stack(v) for k, v in storage.items() if v})
        arrays["grad_norm"] = np.asarray(norms, dtype=np.float32)
        steps = [r["step"] for r in records]
        arrays["probe_steps"] = np.asarray(steps, dtype=np.int32)
        meta = dict(steps=done, updates=done-origin, start_step=origin, train_s=train_s, score_s=score_s,
                    diag_s=diag_s, pilot_check_s=pilot_check_s, intervention_s=intervention_s,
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
                    a_invalid=not bool(np.isfinite(arrays.get("pred_a", np.nan)).all()),
                    b_invalid=not bool(np.isfinite(arrays.get("pred_b", np.nan)).all()),
                    **cpu_observation(), **final)
        return meta, arrays

    if branch:
        ts = time.perf_counter()
        state = model.load_prefix(checkpoint, design.prefix_for(t), net, opt, unit, pilot)
        hashes = state["prefix_hashes"]
        del state
        snapshot_s += time.perf_counter()-ts
        ts = time.perf_counter()
        gates.install(net, cfg["cutoff"])
        intervention_s = time.perf_counter()-ts
        ts = time.perf_counter()
        model.save_branch(branch_path, t, data, net, opt, unit, hashes, pilot)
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
                group=group, cutoff=cfg["cutoff"], shifted=False)
    if (cfg != design.config(t["name"]) or t["name"] not in design.NEW
            or any(np.asarray(arrays[k]).item() != v for k, v in tags.items())):
        raise ValueError("Wrong archived GH425 configuration or intervention")
    spec = layout(cfg["p"], cfg["hidden"])
    d = np.asarray(arrays["shift_vector"])
    if d.shape != (spec.dim,) or d.any():
        raise ValueError("GH425 does not use posterior translation")
    return LayerDecoder(spec, cfg["delta"], cfg["activation"], tags["cutoff"])


@torch.no_grad()
def replay(t, arrays, data, pilot=False, device=None):
    """Recompute all natural endpoint forecasts from the archived 500 joint draws."""
    dec = _decoder(t, arrays, device)
    step = design.boundaries(t["config"], pilot)[-1]
    xi, event = _archived(dec, arrays, step, True)
    if t["group"] == "C":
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
