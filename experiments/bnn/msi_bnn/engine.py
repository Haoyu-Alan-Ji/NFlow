"""CUDA-only independent full-batch IAF fits and exact paired warmup continuations."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from Python.bnn.flow import _Reorder
from Python.bnn.train import initialize
from ..fit import LAYOUT, fingerprint
from . import conditioners


DRAWS = 500
TRACE = ("elbo", "grad_norm", "step_s", "peak_gpu_mb", "bound_fraction", "chunk")
OPT = dict(lr=3e-4, betas=(.9, .999), eps=1e-8, weight_decay=0.)


class NumericalFailure(FloatingPointError):
    """Only model arithmetic failures. Programming, memory and I/O errors propagate."""
    def __init__(self, reason, step, stats):
        self.step, self.stats = step, stats
        super().__init__(f"step {step}: {reason}")


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _digest(params):
    return fingerprint(*(p.detach().cpu().numpy() for p in params))


def atomic(path, writer):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            writer(f)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def configure_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA allocation is required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def check_gate(net, cfg):
    kind, w = cfg["gate_type"], float(cfg["gate_scale"])
    if net.options["gate_type"] != kind or net.decoder.gate_type != kind:
        raise ValueError("Decoder gate family mismatch")
    if net.options["gate_scale"] != w or net.decoder.gate_scale != w:
        raise ValueError("Decoder gate width mismatch")
    probe = net.X.new_zeros((7, net.layout.dim))
    probe[:, net.layout.J] = net.X.new_tensor([-w, 0., w/4., w/2., .75*w, w, 2*w])
    v = net.decoder.events(probe)
    want = net.X.new_tensor([0., 0., 1/17., 1/5., 9/25., .5, .8])
    if kind == "smooth_step":
        lo = 1/(1 + math.exp(8/3))
        want = net.X.new_tensor([0., 0., lo, .5, 1-lo, 1., 1.])
    torch.testing.assert_close(v["gate"][:, 0], want, atol=2e-7, rtol=1e-6)
    if not torch.equal(v["active"][:, 0], probe[:, net.layout.J] > 0):
        raise ValueError("Decoder activation mismatch")


def prepare(cfg, unit, x, y):
    net = initialize(x, y, LAYOUT, int(unit["init_seed"]), jitter=.05, family="gaussian",
                     sigma2=1., init_sd=.5, K_flow=6, flow_hidden_units=128, flow_hidden_layers=2,
                     scale_clip=float(cfg["c"]), flow_seed=int(unit["flow_seed"]),
                     slab_sd_ratio=.1, slab_bias_sd=.02, gate_type=cfg["gate_type"],
                     gate_scale=float(cfg["gate_scale"]))
    layers = conditioners.configure(net.flow, cfg["network"])
    check_gate(net, cfg)
    return net, layers


def noise(unit, step, device):
    """The entire indexed 256-draw block is always generated, including for MC=32."""
    seed = int(unit["mc_seed"]) + step
    gen = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(256, LAYOUT.dim, generator=gen, dtype=torch.float32, device=device)


def transform(net, eps):
    """Same affine map and exact density as BNN.sample_posterior, plus observed scales."""
    q = net.q0
    z = q.loc[None, :] + torch.exp(q.raw_log_scale.clamp(-5., 2.))[None, :] * eps
    logq = q.log_prob(z)
    logdet = z.new_zeros(len(z))
    scales = []
    for layer in net.flow.layers:
        xp = _Reorder.apply(z, layer.permutation, layer.inverse_permutation)
        a, shift = layer._params(xp)
        scales.append(a.detach())
        yp = xp * torch.exp(a) + shift
        z = _Reorder.apply(yp, layer.inverse_permutation, layer.permutation)
        logdet = logdet + a.sum(dim=1)
    return z, logq-logdet, torch.stack(scales)


def gradients(net, eps, chunk, all_on):
    """Exactly one global normalization, even when the last draw block is shorter."""
    net.zero_grad(set_to_none=True)
    elbo = eps.new_zeros(())
    bound = eps.new_zeros(())
    for draws in eps.split(chunk):
        xi, logq, a = transform(net, draws)
        ll = net.log_likelihood(xi, force_all_on=all_on)
        objective = (ll + net.log_prior(xi) - logq).sum() / len(eps)
        (-objective).backward()
        elbo.add_(objective.detach())
        bound.add_((a.abs() >= .95 * net.flow.scale_clip).sum())
    return elbo, bound / (len(eps) * net.flow.K * net.layout.dim)


def _state_hash(net, opt, unit, step):
    return dict(warm_param_hash=_digest(net.parameters()),
                warm_adam_hash=_digest(opt.state[p][key] for p in net.parameters()
                                       for key in ("step", "exp_avg", "exp_avg_sq")),
                warm_rng_hash=_hash([_digest([torch.get_rng_state(), torch.cuda.get_rng_state()]),
                                     unit["mc_seed"], step+1, unit["final_seed"]]))


def _phase(cfg, step):
    if step < cfg["warmup"]:
        return "forced"
    if step == cfg["warmup"] and step:
        return "pre_switch"
    return "natural"


def _payload_digest(payload):
    """Verify all numerical state and optimizer metadata before accepting a retry."""
    digest = hashlib.sha256()

    def describe(obj):
        if isinstance(obj, torch.Tensor):
            a = obj.detach().cpu().numpy()
            digest.update(np.ascontiguousarray(a))
            return ["tensor", str(a.dtype), list(a.shape)]
        if isinstance(obj, dict):
            return {k: describe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [describe(v) for v in obj]
        return obj

    schema = describe(payload)
    digest.update(_hash(schema).encode())
    return digest.hexdigest()


def _save(path, identity, net, opt, unit, cfg, step, trace, fork):
    obj = dict(identity=identity, step=step, phase=_phase(cfg, step),
               cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
               next_mc_seed=int(unit["mc_seed"]) + step+1,
               model={k: p.detach() for k, p in net.named_parameters()},
               optimizer=opt.state_dict(), fork=fork, trace=torch.from_numpy(trace[:step]))
    obj["integrity"] = _payload_digest(obj)
    atomic(path, lambda f: torch.save(obj, f))


def _load(path, identity, net, opt, unit, cfg, trace):
    state = torch.load(path, map_location="cpu", weights_only=True)
    integrity = state.pop("integrity")
    if _payload_digest(state) != integrity:
        raise ValueError("Checkpoint integrity failure")
    n = state["step"]
    if (state["identity"] != identity or not 0 < n <= len(trace) or state["phase"] != _phase(cfg, n)
            or state["next_mc_seed"] != int(unit["mc_seed"])+n+1):
        raise ValueError("Incompatible checkpoint identity, phase or random stream")
    pars = dict(net.named_parameters())
    if pars.keys() != state["model"].keys():
        raise ValueError("Incomplete parameter state")
    with torch.no_grad():
        for k, p in pars.items():
            p.copy_(state["model"][k])
    check_gate(net, cfg)
    opt.load_state_dict(state["optimizer"])
    expected = n-cfg["warmup"] if cfg["reset"] and n > cfg["warmup"] else n
    if any(float(opt.state[p]["step"]) != expected for p in pars.values()):
        raise ValueError("Adam step mismatch")
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    trace[:n] = state["trace"].numpy()
    if not np.isfinite(trace[:n]).all():
        raise ValueError("Invalid checkpoint trajectory")
    fork = state["fork"]
    if n == cfg["warmup"] and _state_hash(net, opt, unit, n) != fork:
        raise ValueError("Warm start did not preserve parameters, optimizer and RNG")
    return n, fork


def _publish(path, identity, net, opt, unit, cfg, step, trace, fork):
    """The first complete prefix wins. Concurrent replicas must match the winner."""
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.{time.time_ns()}.pending")
    try:
        _save(tmp, identity, net, opt, unit, cfg, step, trace, fork)
        try:
            os.link(tmp, path)
        except FileExistsError:
            _, existing = _load(path, identity, net, opt, unit, cfg, trace)
            if existing != fork:
                raise ValueError("Inconsistent duplicate prefix")
    finally:
        tmp.unlink(missing_ok=True)


def _metadata(cfg, unit, steps, net):
    # Store plain Python scalar types so that weights_only=True is sufficient.
    return json.loads(json.dumps(dict(cfg=cfg, unit=unit, steps=steps, optimizer=OPT,
                         model=net.options, draws=DRAWS, shape=list(LAYOUT.widths),
                         training_hash=_digest((net.X, net.y)), version=1), allow_nan=False))


def _summarize(folder, trace, stats, cfg, actual):
    atomic(folder/"trace.npz", lambda f: np.savez_compressed(f, **dict(zip(TRACE, trace.T))))
    stats.update(steps=len(trace), actual_train_s=actual, train_s=float(trace[:, 2].sum()),
                 peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20,
                 peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20)
    if len(trace):
        stats["peak_gpu_mb"] = max(stats["peak_gpu_mb"], float(trace[:, 3].max()))
        g = trace[:, 1]
        stats.update(grad_norm_q50=float(np.quantile(g, .5)), grad_norm_q90=float(np.quantile(g, .9)),
                     grad_norm_q95=float(np.quantile(g, .95)), bound_fraction=float(trace[:, 4].mean()),
                     clip_rate=float((g > cfg["G"]).mean()) if cfg["G"] is not None else 0.)
    return stats


@torch.no_grad()
def _readout(net, unit, chunk):
    net.eval()
    gen = torch.Generator(device=net.X.device).manual_seed(int(unit["final_seed"]))
    eps = torch.randn(DRAWS, LAYOUT.dim, dtype=torch.float32, device=net.X.device, generator=gen)
    vals, scales = [], []
    for e in eps.split(chunk):
        draw, _, scale = transform(net, e)
        vals.append(draw)
        scales.append(scale.flatten())
    return torch.cat(vals), torch.cat(scales), _digest([eps])


def train(cfg, unit, x, y, folder, *, steps=2000, chunk=32, prefix_dir=None,
          checkpoint_every=250, progress=None):
    """Use only the supplied training rows. The action after a pre-switch checkpoint is idempotent."""
    if not (0 <= cfg["warmup"] <= steps <= 2000 and cfg["mc"] in (32, 128, 256)
            and chunk > 0 and checkpoint_every > 0):
        raise ValueError("Invalid MC, chunk or update schedule")
    if cfg["reset"] and not 0 < cfg["warmup"] < steps:
        raise ValueError("An Adam reset requires two phases")
    configure_cuda()
    chunk = min(chunk, cfg["mc"])
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    torch.cuda.reset_peak_memory_stats()
    xt, yt = (torch.as_tensor(v, device="cuda", dtype=torch.float32) for v in (x, y))
    if not (torch.isfinite(xt).all() and torch.isfinite(yt).all()):
        raise ValueError("Nonfinite input training data")
    net, details = prepare(cfg, unit, xt, yt)
    net.train()
    opt = torch.optim.Adam(net.parameters(), **OPT)
    info = conditioners.counts(net, details)
    atomic(folder/"architecture.json", lambda f: f.write(json.dumps(dict(network=cfg["network"],
           layers=details, **info), indent=2).encode()))
    stats = dict(**info, init_hash=_digest(net.parameters()), base_hash=_digest(net.q0.parameters()),
                 order_hash=_digest([net.flow.orderings]),
                 mc_hash=_digest([noise(unit, 1, "cuda"), noise(unit, steps, "cuda")]),
                 chunk=chunk, resumed_step=0, prefix_reused=False)
    # Each stream is indexed from unit seeds. Prefix keys include every setting
    # affecting arithmetic, excluding only the *future* choice to reset Adam.
    identity = _metadata(cfg, unit, steps, net)
    path = folder/"checkpoint.pt"
    trace = np.empty((steps, len(TRACE)), dtype=np.float64)
    warm = cfg["warmup"]
    fork = {}
    actual = 0.
    cursor = 0
    prefix = None
    if prefix_dir is not None and 0 < warm < steps:
        key = dict(identity, cfg=dict(identity["cfg"], reset=False),
                   model_name=torch.cuda.get_device_name(), torch=str(torch.__version__), chunk=chunk)
        prefix = Path(prefix_dir)/(_hash(key)+".pt")
    if path.exists():
        cursor, fork = _load(path, identity, net, opt, unit, cfg, trace)
        stats["resumed_step"] = cursor
    elif prefix is not None and prefix.exists():
        cursor, fork = _load(prefix, key, net, opt, unit, cfg, trace)
        if cursor != warm:
            raise ValueError("Unexpected branch point")
        stats["prefix_reused"] = True
    stats.update(fork)

    def fail(reason, step, n_valid):
        _summarize(folder, trace[:n_valid], stats, cfg, actual)
        raise NumericalFailure(reason, step, stats)

    torch.cuda.synchronize()
    for i in range(cursor, steps):
        if i == warm and cfg["reset"]:
            # A new optimizer has zero moments and step zero. Model and RNG stay in place.
            opt = torch.optim.Adam(net.parameters(), **OPT)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        step = i+1
        eps = noise(unit, step, "cuda")[:cfg["mc"]]
        obj, bound = gradients(net, eps, chunk, i < warm)
        if cfg["G"] is not None:
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["G"])
        else:
            norm = torch.linalg.vector_norm(torch.stack(
                [torch.linalg.vector_norm(p.grad) for p in net.parameters() if p.grad is not None]))
        if not torch.isfinite(torch.stack((obj, norm))).all():
            fail("non-finite ELBO or global gradient norm", step, i)
        opt.step()
        with torch.no_grad():
            norm_inf = torch.stack([p.abs().max() for p in net.parameters()])
            if not torch.isfinite(norm_inf).all():
                fail("non-finite model parameter after Adam", step, i)
        elapsed = time.perf_counter()-t0
        actual += elapsed
        trace[i] = (float(obj), float(norm), elapsed, torch.cuda.max_memory_allocated()/2**20,
                    float(bound), chunk)
        if step == warm:
            fork = _state_hash(net, opt, unit, step)
            stats.update(fork)
            if prefix is not None and np.all(trace[:step, 5] == chunk):
                _publish(prefix, key, net, opt, unit, cfg, step, trace, fork)
        if step % checkpoint_every == 0 or step == steps or step == warm:
            _save(path, identity, net, opt, unit, cfg, step, trace, fork)
        if progress is not None and (step % 50 == 0 or step == steps or step == warm):
            progress(step)

    stats.update(final_param_hash=_digest(net.parameters()),
                 adam_steps=int(opt.state[next(net.parameters())]["step"]),
                 final_adam_hash=_digest(opt.state[p][k] for p in net.parameters()
                                         for k in ("step", "exp_avg", "exp_avg_sq")))
    draws, scales, final_hash = _readout(net, unit, chunk)
    if not (torch.isfinite(draws).all() and torch.isfinite(scales).all()):
        fail("non-finite draws or log scales at readout", steps, steps)
    quantiles = np.quantile(scales.cpu().numpy(), [.05, .5, .95])
    stats.update(draws=len(draws), final_noise_hash=final_hash, final_draw_hash=_digest([draws]),
                 log_scale_q05=float(quantiles[0]), log_scale_q50=float(quantiles[1]),
                 log_scale_q95=float(quantiles[2]),
                 final_bound_fraction=float((scales.abs() >= .95*cfg["c"]).float().mean()))
    return net, draws, _summarize(folder, trace, stats, cfg, actual)
