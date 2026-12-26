"""Paired full-batch CUDA execution and frozen-design checks for the four-row ablation."""
import hashlib
import importlib.util
import os
import time

import numpy as np
import torch

from .models import (JOINT, SPARSE, U, conditioners, noise, objective, prepare, streams,
                     transform)


STEPS, WARMUP, MC, DRAWS, CLIP = 2000, 225, 256, 500, 40000.
PILOT_STEPS, PILOT_WARMUP = 16, 8
ADAM = dict(lr=.0003, betas=(.9, .999), eps=1e-8, weight_decay=0.)


def _digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def configure_cuda():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA allocation required, no CPU training")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def _readout(net, method, unit, data):
    net.eval()
    xi, logq = transform(net, noise(net, unit, None, DRAWS))
    if not xi.isfinite().all() or not logq.isfinite().all():
        return "nonfinite_posterior", {}
    arrays = {}
    for k in ("a", "b"):
        x = torch.as_tensor(data["x" + k], device=xi.device, dtype=xi.dtype)
        # Same 50-draw decode blocks as the earlier 05 anchor, one draw mean.
        draws = torch.cat([net.decoder(x, part) for part in xi.split(50)])
        arrays["pred_" + k] = draws.mean(0).cpu().numpy()
    if method != 1:
        arrays["gates"] = net.decoder.events(xi)["active"].cpu().numpy()
    return "", arrays


def fit(method, seed, data, progress=None, pilot=False):
    """One isolated fit. I/O, CUDA and allocation failures propagate to the scheduler."""
    if bool(pilot) == (400 <= seed <= 499):
        raise ValueError("Pilot and formal seeds must be disjoint")
    if (np.shape(data["x"]) != (4000, 200) or np.shape(data["xa"]) != (1000, 200)
            or np.shape(data["xb"]) != (1000, 200)):
        raise ValueError("Expected the frozen training/validation/evaluation sizes")
    configure_cuda()
    torch.cuda.reset_peak_memory_stats()
    x = torch.as_tensor(data["x"], device="cuda", dtype=torch.float32)
    y = torch.as_tensor(data["y"], device="cuda", dtype=torch.float32).reshape(-1)
    if y.shape != (4000,) or not x.isfinite().all() or not y.isfinite().all():
        raise ValueError("Invalid training data")
    unit = streams(seed)
    net = prepare(method, unit, x, y)
    net.train()
    init = _digest(*net.parameters())
    layout_hash = _digest(*(t for k, t in net.named_buffers() if k not in ("X", "y")))
    opt = torch.optim.Adam(net.parameters(), **ADAM)
    steps, warmup = (PILOT_STEPS, PILOT_WARMUP) if pilot else (STEPS, WARMUP)
    if method == 1:
        warmup = 0
    train_s, score_s, times, clipped = 0., 0., [], 0

    def finish(n, arrays, reason="", failure_step=None):
        meta = dict(steps=n, train_s=train_s, score_s=score_s, numeric_failure=reason,
                    failure_step=failure_step, gpu=torch.cuda.get_device_name(),
                    peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,
                    steady_p90_s=float(np.quantile(times[2:], .9)) if len(times)>2 else None,
                    clip_count=clipped, mc=MC, draws=DRAWS if arrays else 0, warmup=warmup,
                    dim=net.layout.dim, init_hash=init, buffer_hash=layout_hash,
                    tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    a_invalid=not bool(np.isfinite(arrays.get("pred_a", np.nan)).all()),
                    b_invalid=not bool(np.isfinite(arrays.get("pred_b", np.nan)).all()))
        return meta, arrays

    torch.cuda.synchronize()
    for step in range(1, steps+1):
        # Exclude only the periodic filesystem heartbeat, data/initialization
        # and final readout. Each training update uses the entire MC block.
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        obj = objective(net, noise(net, unit, step, MC), forced=step <= warmup)
        (-obj).backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        valid = torch.isfinite(torch.stack([obj.detach(), norm])).tolist()
        if not all(valid):
            torch.cuda.synchronize()
            train_s += time.perf_counter() - start
            return finish(step-1, {}, "nonfinite_gradient" if valid[0] else "nonfinite_elbo", step)
        opt.step()
        with torch.no_grad():
            finite = torch.stack([p.abs().max() for p in net.parameters()]).isfinite().all()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        train_s += elapsed
        if not finite:
            return finish(step-1, {}, "nonfinite_adam_update", step)
        times.append(elapsed)
        clipped += int(float(norm) > CLIP)
        if step in (warmup, warmup+1, steps):
            if any(int(opt.state[p]["step"]) != step for p in net.parameters()):
                raise RuntimeError("Incomplete Adam update or state reset at end of warmup")
        if progress is not None and (step % 25 == 0 or step in (1, warmup, warmup+1, steps)):
            progress(dict(step=step, elapsed_s=train_s,
                          peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20))

    torch.cuda.synchronize()
    start = time.perf_counter()
    reason, arrays = _readout(net, method, unit, data)
    torch.cuda.synchronize()
    score_s = time.perf_counter() - start
    return finish(steps, arrays, reason, steps if reason else None)


def _describe(net, method):
    """Reconstruct and verify both hidden degrees and both strict output masks."""
    layers = []
    for i, layer in enumerate(net.flow.layers):
        made = layer.conditioner
        p = layer.permutation.cpu()
        if not torch.equal(p, net.flow.orderings[i].cpu()) or not torch.equal(
                p[layer.inverse_permutation.cpu()], torch.arange(net.layout.dim)):
            raise ValueError("Permutation or inverse mismatch")
        cuts = list(conditioners.boundaries(net.flow, i)) if method >= 3 else []
        degrees = conditioners.degrees(made.dim, 64, cuts, "boundary" if method == 4 else "uniform")
        if method == 4 and any(degrees.count(c) != 1 for c in cuts):
            raise ValueError("Missing or duplicated role boundary")
        d = torch.tensor(degrees)
        pos = torch.arange(1, made.dim + 1)
        expected = [pos[None, :] <= d[:, None], d[None, :] <= d[:, None],
                    d[None, :] < pos.repeat(2)[:, None]]
        masks = [mod.mask.cpu() for mod in (*made.hidden, made.output)]
        if not all(torch.equal(m, ref.float()) for m, ref in zip(masks, expected)):
            raise ValueError("Unexpected MADE connectivity")
        layers.append(dict(layer=i+1, boundaries=cuts, permutation_sha256=_digest(p),
                           hidden_degrees=[degrees, degrees], mask_sha256=[_digest(m) for m in masks],
                           effective_connections=sum(int(m.sum()) for m in masks)))
    return dict(dim=net.layout.dim, layers=layers, init_sha256=_digest(*net.parameters()),
                **conditioners.counts(net, layers))


def _compare05(net, unit, x, y):
    """Check against the historical implementation if installed in this checkout."""
    if importlib.util.find_spec("experiments.bnn.iaf_group_a") is None:
        return dict(checked=False, reason="05 reference not in this snapshot")
    from ..iaf_group_a import flow as ref
    anchor = ref.prepare(ref.CONFIGS["05"], unit, x, y)
    for k, v in anchor.state_dict().items():
        torch.testing.assert_close(v, net.state_dict()[k], atol=0, rtol=0)
    opts = [torch.optim.Adam(model.parameters(), **ADAM) for model in (net, anchor)]
    errors = {}
    def check(k, a, b):
        errors[k] = float((a-b).detach().abs().max())
        torch.testing.assert_close(a, b, atol=0, rtol=0)

    # Compare both before and after an update, when MADE heads are nonzero.
    for step in (1, 2):
        eps = noise(net, unit, step, 16)
        xi, q = transform(net, eps)
        xi0, q0 = ref.transform(anchor, eps)
        check(f"xi_{step}", xi, xi0)
        check(f"logq_{step}", q, q0)
        check(f"prediction_{step}", net.decoder(x, xi), anchor.decoder(x, xi0))
        obj = objective(net, eps, forced=step == 1)
        ll = anchor.log_likelihood(xi0, force_all_on=step == 1)
        obj0 = (ll + anchor.log_prior(xi0) - q0).sum()/len(eps)
        check(f"elbo_{step}", obj, obj0)
        if step == 1:
            for model, opt, value in zip((net, anchor), opts, (obj, obj0)):
                (-value).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                opt.step()
            errors["max_gradient"] = max(float((a.grad-b.grad).abs().max())
                                         for a, b in zip(net.parameters(), anchor.parameters()))
            if errors["max_gradient"] or _digest(*net.parameters()) != _digest(*anchor.parameters()):
                raise ValueError("05 first Adam step mismatch")
            if any(not layer.conditioner.output.weight.count_nonzero() for layer in net.flow.layers):
                raise ValueError("Need nonzero heads for paired comparison")
    return dict(checked=True, device=str(x.device), max_abs_errors=errors, reference="05")


def audit(seed):
    """Independent, fixed synthetic inputs. Never consult any formal training or test rows."""
    gen = torch.Generator().manual_seed(251)
    x, y = torch.randn(24, 200, generator=gen), torch.randn(24, generator=gen)
    unit = streams(seed)
    dense, plain, role, boundary = nets = [prepare(m, unit, x, y) for m in range(1, 5)]
    info = {str(m): _describe(net, m) for m, net in enumerate(nets, 1)}
    if any(info[str(m)]["init_sha256"] != info["4"]["init_sha256"] for m in (2, 3)):
        raise ValueError("Sparse rows must share all initial parameters")
    for net in nets:
        for attr in ("loc", "raw_log_scale"):
            torch.testing.assert_close(getattr(net.q0, attr)[:U], getattr(dense.q0, attr), atol=0, rtol=0)
    for i in range(6):
        p = plain.flow.orderings[i]
        q = role.flow.orderings[i]
        assert torch.equal(p[p < U], dense.flow.orderings[i])
        assert torch.equal(q, boundary.flow.orderings[i])
        for idx in SPARSE.roles().values():
            def block(o):
                return o[(o >= idx.start) & (o < idx.stop)]
            assert torch.equal(block(p), block(q))
        assert info["2"]["layers"][i]["mask_sha256"] == info["3"]["layers"][i]["mask_sha256"]
        assert info["3"]["layers"][i]["mask_sha256"] != info["4"]["layers"][i]["mask_sha256"]
    return dict(methods=info, anchor=_compare05(boundary, unit, x, y), seed=seed,
                boundary_source="experiments.bnn.msi_bnn.conditioners.configure", rebuilt=False)
