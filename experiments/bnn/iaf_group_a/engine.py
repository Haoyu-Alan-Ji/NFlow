"""Paired full-batch CUDA updates and a single post-update readout for Scheme A."""
import gc
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from Python.bnn.model import Decoder
from .. import design
from ..fit import fingerprint
from ..finetune import engine as anchor
from ..msi_bnn import engine as prior
from . import flow


STEPS, WARMUP, MC, DRAWS, CLIP = 2000, 225, 256, 500, 40000.
SCHEDULE = (0, 1, 2, 25, 100, 225, 226, 500, 1000, 1500, 1750)
TEST_UNIT = dict(seed=839797, dgp="sine", rep=1, a_seed=90839797,
                 init_seed=16839797, flow_seed=26839797, mc_seed=36839797, final_seed=46839797)


def _gradients(net, eps, forced, diagnostics=None):
    """One base draw matrix, one evaluation of the full joint density, one backward."""
    net.zero_grad(set_to_none=True)
    xi, logq = flow.transform(net, eps, diagnostics=diagnostics)
    ll = net.log_likelihood(xi, force_all_on=forced)
    elbo = (ll + net.log_prior(xi) - logq).sum()/len(eps)
    (-elbo).backward()
    return elbo.detach()


def _buffer_hash(net):
    # The training data have a separate digest. Keep a reproducible reference
    # to the regenerated masks, permutations, group and threshold indices.
    return prior._payload_digest({k:v for k,v in net.named_buffers() if k not in ("X","y")})


def _check_adam(net, opt, step):
    if any(float(opt.state[p]["step"]) != step for p in net.parameters()):
        raise RuntimeError("Incomplete Adam state or reset at the warm-up boundary")


def _observations(records, step, net, current):
    if [r["layer"] for r in current] != list(net.flow.structured):
        raise RuntimeError("Structural layer list changed during evaluation")
    if not all(math.isfinite(r[k]) for r in current for k in ("lam", "delta_rms", "shift_rms")):
        return False
    records.extend(dict(r, step=step) for r in current)
    return True


@torch.no_grad()
def _mean_prediction(decoder, xi, features):
    x = torch.as_tensor(features, dtype=torch.float32, device=xi.device)
    if x.ndim != 2 or x.size(1) != 200 or not x.isfinite().all():
        raise ValueError("Unexpected evaluation features")
    # Match the earlier 50-draw prediction blocks, then take a single draw mean.
    preds = torch.cat([decoder(x, draw) for draw in xi.split(50)])
    return preds.mean(0).cpu().numpy()


def predict(xi, bx):
    """For the post-selection B pass. Input xi is the exact joint sample saved for A."""
    prior.configure_cuda()
    draws = torch.as_tensor(xi,dtype=torch.float32,device="cuda")
    if draws.shape != (DRAWS,4703):
        raise ValueError("Expected the 500 final joint draws")
    decoder = Decoder(anchor.layout_for([20,20]), gate_type="smooth_step", gate_scale=2.25)
    return _mean_prediction(decoder.to("cuda"),draws,bx)


@torch.no_grad()
def _readout(net, unit, ax, folder, diagnostics, step):
    net.eval()
    rng = torch.Generator(device=net.X.device).manual_seed(int(unit["final_seed"]))
    eps = torch.randn(DRAWS, net.layout.dim, generator=rng, device=net.X.device, dtype=net.X.dtype)
    current = []
    xi, logq = flow.transform(net, eps, diagnostics=current)
    if not (torch.isfinite(xi).all() and torch.isfinite(logq).all()
            and _observations(diagnostics,step,net,current)):
        return "nonfinite_posterior"
    pred_a = _mean_prediction(net.decoder, xi, ax)
    if not np.isfinite(pred_a).all():
        return "nonfinite_A"
    active = net.decoder.events(xi)["active"]
    prior.atomic(folder/"final.npz", lambda f: np.savez(
        f, xi=xi.cpu().numpy(), logq=logq.cpu().numpy(),
        pred_a=pred_a, active=active.cpu().numpy()))
    return ""


def fit(cfg, unit, data, folder, progress=None, *, checkpoint_every=500):
    """The public entry point is restricted to the full frozen design."""
    if np.shape(data["x"]) != (4000,200) or np.shape(data["ax"]) != (1000,200):
        raise ValueError("Formal fits require the original training and A sizes")
    return _run(cfg,unit,data,Path(folder),STEPS,WARMUP,progress,checkpoint_every)


def _run(cfg, unit, data, folder, steps, warmup, progress=None, checkpoint_every=500):
    started = time.perf_counter()
    prior.configure_cuda()
    if cfg != flow.CONFIGS[cfg["id"]] or unit["dgp"] != "sine":
        raise ValueError("Unknown design")
    if not (0 < warmup < steps <= STEPS and checkpoint_every > 0):
        raise ValueError("Bad update schedule")
    folder.mkdir(exist_ok=True, parents=True)
    path = folder/"checkpoint.pt"
    if path.is_symlink():
        raise ValueError("Invalid checkpoint path")
    torch.cuda.reset_peak_memory_stats()
    x, y = [torch.as_tensor(data[k], dtype=torch.float32, device="cuda") for k in ("x","y")]
    if y.shape != (len(x),) or x.shape[1:] != (200,) or not (x.isfinite().all() and y.isfinite().all()):
        raise ValueError("Bad training inputs")
    net = flow.prepare(cfg,unit,x,y)
    if list(net.flow.structured) != cfg["structured"] or list(net.flow.orders) != cfg["orders"]:
        raise ValueError("Incorrect role schedule")
    prior.check_gate(net,anchor.FIXED)
    net.train()
    opt = torch.optim.Adam(net.parameters(), **prior.OPT)
    fixed_hash = _buffer_hash(net)
    identity = prior._hash(dict(version=1,cfg=cfg,unit=unit,steps=steps,warmup=warmup,adam=prior.OPT,
                                mc=MC,draws=DRAWS,clip=CLIP,options=net.options,buffers=fixed_hash,
                                data=fingerprint(data["x"],data["y"],data["ax"])))
    # Reuse the isolated anchor's atomic lightweight checkpoint format. The
    # second numeric slot is the ELBO here. No affine-only transform is reused.
    trace = np.empty((steps,len(anchor.TRACE)),dtype=np.float64)
    diagnostics = []
    cursor, previous_wall = 0, 0.
    stats = dict(init_hash=prior._digest(net.parameters()), buffer_hash=fixed_hash,
                 checkpoint_corrupt=False, mc=MC, device=torch.cuda.get_device_name())
    if path.is_file():
        restored = anchor._load(path,identity,net,opt,trace)
        if restored is None:
            stats["checkpoint_corrupt"] = True
        else:
            cursor, saved = restored
            previous_wall,diagnostics = saved["elapsed_s"],saved["diagnostics"]
            if fixed_hash != _buffer_hash(net):
                raise RuntimeError("Reconstructed structure does not match the checkpoint")
            if progress is not None:
                progress(cursor)

    def elapsed():
        return previous_wall + time.perf_counter() - started

    def result(n, reason="", failure_step=None):
        t = trace[:n]
        norms, times = t[:,0],t[:,2]
        return dict(stats,steps=n,adam_steps=n,draws=0 if reason else DRAWS,
                    nonfinite=bool(reason),reason=reason,failure_step=failure_step,
                    train_s=float(times.sum()),actual_train_s=float(times[cursor:].sum()),wall_s=elapsed(),
                    steady_p90_s=float(np.quantile(times[2:],.9)) if n>2 else None,
                    peak_gpu_mb=max(torch.cuda.max_memory_allocated()/2**20,
                                    float(t[:,3].max()) if n else 0.),
                    peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,
                    clip_rate=float((norms>CLIP).mean()) if n else None,
                    grad_norm_q90=float(np.quantile(norms,.9)) if n else None,
                    last_train_elbo=float(t[-1,1]) if n else None,
                    resumed_step=cursor,diagnostics=diagnostics)

    torch.cuda.synchronize()
    for i in range(cursor,steps):
        step = i+1
        tic = time.perf_counter()
        eps = anchor.noise(unit,step,net)
        current = [] if i in SCHEDULE or i==warmup else None
        obj = _gradients(net,eps,step<=warmup,current)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),CLIP)
        if not torch.isfinite(torch.stack((obj,norm))).all():
            return result(i,"nonfinite_elbo_or_gradient",step)
        if current is not None and not _observations(diagnostics,i,net,current):
            return result(i,"nonfinite_structure",step)
        opt.step()
        with torch.no_grad():
            if not torch.isfinite(torch.stack([p.abs().max() for p in net.parameters()])).all():
                return result(i,"nonfinite_adam_update",step)
        trace[i] = (float(norm),float(obj),time.perf_counter()-tic,
                    torch.cuda.max_memory_allocated()/2**20, MC)
        if step in (warmup,warmup+1,steps):
            _check_adam(net,opt,step)
        if step%checkpoint_every==0 or step==steps:
            anchor._save(path,identity,net,opt,step,trace,dict(elapsed_s=elapsed(), diagnostics=diagnostics))
        if progress is not None and (step in (1,warmup,warmup+1,steps) or step%25==0):
            progress(step)

    _check_adam(net,opt,steps)
    stats["final_param_hash"] = prior._digest(net.parameters())
    failure = _readout(net,unit,data["ax"],folder,diagnostics,steps)
    return result(steps, failure, steps if failure else None)


def _test_inputs():
    """Isolated test seeds. Do not construct evaluation B or read any formal archive."""
    sample = design.generate(TEST_UNIT["seed"],"sine")
    train = sample["train_idx"]
    ax = design.generate(TEST_UNIT["a_seed"],"sine")["X"][:1000]
    return dict(x=sample["X"][train],y=sample["y"][train],ax=ax)


def pilot():
    """Exercise every schedule and measure production-sized CUDA batches, outside the 55 fits."""
    prior.configure_cuda()
    full = _test_inputs()
    small = {k:v[:128] for k,v in full.items()}
    device = torch.cuda.get_device_properties(0)
    smi = subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total,memory.free",
                                   "--format=csv,noheader"],text=True).strip()
    report = dict(python=platform.python_version(), interpreter=sys.executable, torch=str(torch.__version__),
                  cuda=torch.version.cuda, gpu=device.name, total_mb=device.total_memory/2**20,
                  free_mb=torch.cuda.mem_get_info()[0]/2**20, smi=smi, seed=TEST_UNIT["seed"],
                  tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                  deterministic=torch.are_deterministic_algorithms_enabled(), mc=MC,
                  disk_free_gb=shutil.disk_usage(Path.cwd()).free/1e9, small=[], full=[])
    for mode, data, ids, steps in [("small",small,flow.CONFIGS,4),
                                    ("full",full,("01","04","05","09","11"),12)]:
        for cid in ids:
            gc.collect()
            torch.cuda.empty_cache()
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                stats = _run(flow.CONFIGS[cid], TEST_UNIT, data, folder, steps, steps//2)
                if stats["nonfinite"] or stats["draws"] != DRAWS:
                    raise RuntimeError(f"Bad CUDA short run {cid}: {stats['reason']}")
                with np.load(folder/"final.npz",allow_pickle=False) as saved:
                    assert saved["xi"].shape==(DRAWS,4703)
                    assert saved["active"].shape==(DRAWS,240) and saved["active"].dtype==bool
                    assert saved["pred_a"].shape==(len(data["ax"]),)
                report[mode].append(dict(id=cid, checkpoint_bytes=(folder/"checkpoint.pt").stat().st_size,
                                         **stats))
                print(mode, cid, "step p90", stats["steady_p90_s"], "s, CUDA peak",
                      stats["peak_reserved_mb"], "MiB", flush=True)
    report["ok"]=True
    return report
