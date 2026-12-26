"""Fine-tuning driver. CUDA with 256 draws per update and a single temporary checkpoint."""
import gc
import math
import os
from pathlib import Path
import pickle
import tempfile
import time

import numpy as np
import torch

from Python.bnn.model import Layout
from Python.bnn.train import initialize
from ..msi_bnn import conditioners, engine as previous, evaluation
from .metrics import readout

FIXED = dict(family="gaussian", sigma2=1., init_sd=.5, K_flow=6, flow_hidden_layers=2,
             scale_clip=3., slab_sd_ratio=.1, slab_bias_sd=.02,
             gate_type="smooth_step", gate_scale=2.25)
SCHEDULE = (200, 500, 1000, 1500, 1750, 2000)
TRACE = ("grad_norm", "bound_fraction", "seconds", "peak_gpu_mb", "chunk")
PILOT_SIZES = (((20, 20), 128), ((48, 48), 256), ((40, 40, 40), 256))


def layout_for(mlp):
    mlp = tuple(mlp)
    if mlp not in ((20, 20), (40, 40), (48, 48), (40, 40, 40)):
        raise ValueError("Unknown MLP capacity")
    return Layout((200, *mlp, 1), R=2, r=(1,)*200 + (2,)*sum(mlp))


def prepare(cfg, unit, x, y):
    if cfg["made"] not in (64, 128, 256):
        raise ValueError("Unknown MADE width")
    net = initialize(x, y, layout_for(cfg["mlp"]), int(unit["init_seed"]), jitter=.05,
                     flow_hidden_units=cfg["made"], flow_seed=int(unit["flow_seed"]), **FIXED)
    layers = conditioners.configure(net.flow, "boundary")
    previous.check_gate(net, FIXED)
    return net, conditioners.counts(net, layers)


def _optimizer(net, cfg):
    return torch.optim.Adam(net.parameters(), **dict(previous.OPT, lr=cfg["lr"]))


def noise(unit, step, net):
    generator = torch.Generator(device=net.X.device).manual_seed(int(unit["mc_seed"])+step)
    return torch.randn(256, net.layout.dim, device=net.X.device, dtype=torch.float32,
                       generator=generator)


def _save(path, identity, net, opt, n, trace, snapshots):
    # No X, y, constant masks or posterior draws. Only one active attempt per folder.
    state = dict(identity=identity, step=n, model={k: v.detach().cpu() for k, v in net.named_parameters()},
                 optimizer=opt.state_dict(), trace=torch.from_numpy(trace[:n]), trajectory=snapshots,
                 cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
    state["integrity"] = previous._payload_digest(state)
    tmp = path.with_suffix(".pt.tmp")
    if tmp.is_symlink():
        raise ValueError("Unsafe checkpoint destination")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _load(path, identity, net, opt, trace):
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        checksum = state.pop("integrity")
        if checksum != previous._payload_digest(state):
            return None
    except (RuntimeError, EOFError, pickle.UnpicklingError, AttributeError, IndexError, KeyError,
            ValueError, TypeError, UnicodeDecodeError):
        # A truncated or damaged receipt can never supply parameters.
        return None
    if state["identity"] != identity:
        raise ValueError("Checkpoint belongs to another configuration, data set or training stream")
    n = state["step"]
    if not 0 < n <= len(trace) or tuple(state["trace"].shape) != (n, len(TRACE)):
        raise ValueError("Invalid recovery position")
    pars = dict(net.named_parameters())
    if pars.keys() != state["model"].keys():
        raise ValueError("Incomplete model state")
    with torch.no_grad():
        for name, p in pars.items():
            p.copy_(state["model"][name])
    opt.load_state_dict(state["optimizer"])
    if any(float(opt.state[p]["step"]) != n for p in pars.values()):
        raise ValueError("Adam step mismatch")
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    trace[:n] = state["trace"].numpy()
    previous.check_gate(net, FIXED)
    return n, state["trajectory"]


def _phase_stats(trace, clip):
    if not len(trace):
        return dict(grad_norm_q50=None, grad_norm_q90=None, grad_norm_q95=None,
                    bound_fraction=None, clip_rate=None)
    g = trace[:, 0]
    return dict(grad_norm_q50=float(np.quantile(g, .5)), grad_norm_q90=float(np.quantile(g, .9)),
                grad_norm_q95=float(np.quantile(g, .95)), clip_rate=float((g > clip).mean()),
                bound_fraction=float(trace[:, 1].mean()))


def _summary(trace, cfg, cursor, path):
    n = len(trace)
    warm = cfg["warmup"]
    info = _phase_stats(trace, cfg["G"])
    for name, part in (("warm", trace[:warm]), ("natural", trace[warm:])):
        info.update({name+"_"+k: v for k, v in _phase_stats(part, cfg["G"]).items()})
    times = trace[:, 2]
    info.update(steps=n, train_s=float(times.sum()), actual_train_s=float(times[cursor:].sum()),
                steady_p90_s=float(np.quantile(times[min(2, n-1):], .9)) if n else 0.,
                checkpoint_bytes=path.stat().st_size if path.is_file() else 0,
                peak_gpu_mb=max(torch.cuda.max_memory_allocated()/2**20,
                                float(trace[:, 3].max()) if n else 0.),
                peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,
                resumed_step=cursor)
    return info


def _failed(reason):
    row = dict.fromkeys(("q_a a_mean a_sd a_sse a_baseline r2 mse b_mean b_sd tp fp tn fn "
                         "tpr fpr fdp n_selected all_selected empty exact first4_recall last6_recall "
                         "x_open x_rate h1 h2 h3 h1_rate h2_rate h3_rate h1_selected h2_selected "
                         "h3_selected hidden_open hidden_rate hidden_selected dparam network_density "
                         "path_density no_path elbo loglik kl log_scale_q05 log_scale_q50 "
                         "log_scale_q95 final_bound_fraction").split())
    return dict(row, success=False, reason=reason, nonfinite=True, near_constant=False,
                b_error="", draws=0)


def fit(cfg, unit, data, folder, chunk, progress=None, steps=2000, *, checkpoint_every=1000):
    """Full Gaussian ELBO. The only training intervention is likelihood-only gate warm-up."""
    started = time.perf_counter()
    previous.configure_cuda()
    warm, clip = cfg["warmup"], cfg["G"]
    if not (0 < warm < steps <= 2000 and 0 < chunk <= 256 and checkpoint_every > 0
            and clip > 0 and math.isfinite(clip) and 0 < cfg["lr"] < 1):
        raise ValueError("Invalid training schedule or MC chunk")
    if unit["dgp"] != "sine":
        raise ValueError("Only the sine-interaction design is eligible for tuning")
    path = Path(folder)/"checkpoint.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Unsafe checkpoint source")
    torch.cuda.reset_peak_memory_stats()
    xt, yt = [torch.as_tensor(data[k], device="cuda", dtype=torch.float32) for k in ("x", "y")]
    if xt.shape != (4000, 200) or yt.shape != (4000,) or not (xt.isfinite().all() and yt.isfinite().all()):
        raise ValueError("Invalid training data")
    net, stats = prepare(cfg, unit, xt, yt)
    net.train()
    opt = _optimizer(net, cfg)
    identity = previous._hash(dict(cfg=cfg, unit=unit, steps=steps, fixed=FIXED, version=1,
                                   data=evaluation.signature(data)))
    stats.update(chunk=chunk, mc=256, latent_dim=net.layout.dim,
                 init_hash=previous._digest(net.parameters()),
                 order_hash=previous._digest([net.flow.orderings]), checkpoint_corrupt=False)
    trace = np.empty((steps, len(TRACE)), dtype=np.float64)
    cursor, snapshots = 0, []
    if path.is_file():
        restored = _load(path, identity, net, opt, trace)
        if restored is None:
            stats["checkpoint_corrupt"] = True
        else:
            cursor, snapshots = restored

    def result(n, row):
        info = _summary(trace[:n], cfg, cursor, path)
        info.update(stats)
        info.update(row)
        info.update(trajectory=snapshots, adam_steps=n, wall_s=time.perf_counter()-started)
        return info

    torch.cuda.synchronize()
    times = set(SCHEDULE) | {warm, steps}
    for i in range(cursor, steps):
        step = i+1
        start = time.perf_counter()
        eps = noise(unit, step, net)
        obj, bound = previous.gradients(net, eps, chunk, i < warm)
        # One clip and one Adam step after accumulation across all 256 posterior draws.
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
        if not torch.isfinite(torch.stack((obj, norm))).all():
            return result(i, _failed(f"nonfinite_elbo_or_gradient_step_{step}"))
        opt.step()
        with torch.no_grad():
            if not torch.isfinite(torch.stack([p.abs().max() for p in net.parameters()])).all():
                return result(step-1, _failed(f"nonfinite_adam_update_step_{step}"))
        trace[i] = (float(norm), float(bound), time.perf_counter()-start,
                    torch.cuda.max_memory_allocated()/2**20, chunk)
        if step in times:
            obs = readout(net, unit, data, chunk, final=step == steps, forced=step <= warm)
            snapshots.append(dict(obs, step=step, grad_norm=float(norm), clipped=bool(norm > clip),
                                  train_elbo=float(obj), bound_fraction=float(bound)))
        if step % checkpoint_every == 0 or step == steps:
            _save(path, identity, net, opt, step, trace, snapshots)
        if progress is not None and (step == 1 or step % 50 == 0 or step in times):
            progress(step)

    if int(opt.state[next(net.parameters())]["step"]) != steps:
        raise RuntimeError("Adam state was reset or updates were missed")
    stats.update(final_param_hash=previous._digest(net.parameters()))
    row = {k: v for k, v in snapshots[-1].items()
           if k not in ("step", "clipped", "grad_norm", "bound_fraction", "train_elbo")}
    if row["nonfinite"] and "q_a" not in row:
        row = dict(_failed(row["reason"]), **row)
    return result(steps, row)


def pilot(folder, chunk=256, steps=12):
    """Measure exactly the same fit path at each representative size. No production outputs."""
    previous.configure_cuda()
    if not (4 <= steps < 200 and 1 <= chunk <= 256):
        raise ValueError("Invalid pilot schedule")
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    unit = dict(seed=840999, rep=1, a_seed=90840999, init_seed=17009999, flow_seed=27009999,
                mc_seed=37009999, final_seed=47009999, dgp="sine")
    data = evaluation.inputs(unit)
    limit = .70*torch.cuda.get_device_properties(0).total_memory/2**20
    while chunk:
        rows = []
        for widths, made in PILOT_SIZES:
            cfg = dict(mlp=list(widths), made=made, G=5, lr=.0003, warmup=steps//3)
            torch.cuda.empty_cache()
            try:
                with tempfile.TemporaryDirectory(dir=folder) as name:
                    r = fit(cfg, unit, data, name, chunk, steps=steps)
            except torch.cuda.OutOfMemoryError:
                print("Pilot OOM", widths, made, chunk, flush=True)
                break
            if r["nonfinite"] or r["draws"] != 500 or r["steps"] != steps or r["b_error"]:
                raise RuntimeError("Invalid pilot result at "+str(cfg))
            peak = max(r["peak_gpu_mb"], r["peak_reserved_mb"])
            print("Pilot", widths, made, chunk, peak, "MiB", r["steady_p90_s"], "s", flush=True)
            if peak > limit:
                break
            rows.append(dict(r, cfg=cfg))
        if len(rows) == len(PILOT_SIZES):
            return rows
        gc.collect()
        torch.cuda.empty_cache()
        chunk //= 2
    raise RuntimeError("Insufficient VRAM even at minimum MC chunk")
