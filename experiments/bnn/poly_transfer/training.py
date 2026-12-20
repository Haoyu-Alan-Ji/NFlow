"""Paired 1,000-step training and synchronized continuation of a saved N0."""
from pathlib import Path

import numpy as np
import torch

from ..fit import fingerprint
from ..hidden_layers import engine as h
from ..recovery import conditional, training as old
from . import guided, starts

STEPS = (0, 20, 40, 80, 120, 1000)
TRACE = ("objective", "norm", "ll_or_auxiliary", "kl", "connected")


def rng(model):
    return (torch.cuda.get_rng_state(model.X.device) if model.X.is_cuda
            else torch.get_rng_state())


def initialize(x, y, seed, loc, mode, device):
    """No teacher, optimization state, or auxiliary data can cross this boundary."""
    if mode not in guided.MODES:
        raise ValueError(mode)
    model = starts.m50(x, y, seed, device)
    with torch.no_grad():
        if loc is not None:
            initial = torch.as_tensor(loc, device=device, dtype=model.X.dtype)
            j = model.layout.J
            if initial.shape != model.q0.loc.shape or not torch.equal(initial[j:], model.q0.loc[j:]):
                raise ValueError("Initialization may change only original slab positions")
            model.q0.loc[:j].copy_(initial[:j])
        if mode != "natural":
            conditional.unit_(model)
    if model.X.is_cuda:
        old.accelerate(model)
    model.train()
    return model, torch.optim.Adam(model.parameters(), lr=.0003)


def _gradient(model, noise, t, lam=0., aux=None):
    xi, logq = h.sample(model, noise)
    value, density, ll = guided.terms(model, xi, logq, t, lam, aux)
    prior = model.log_prior(value)
    obj = (ll+prior-density).mean()
    (-obj).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    with torch.no_grad():
        connected = h.count(model.decoder.events(value)["active"])
        return torch.stack((obj, norm, ll.mean(), (density-prior).mean(), connected))


class _Capture:
    """Capture gradients only. Adam and paired noise stay in their original order."""
    def __init__(self, model, mode):
        self.model = model
        self.mode = mode
        self.noise = model.X.new_zeros((32, model.layout.dim))
        if not model.X.is_cuda:
            return
        t, self.lam, self.aux = 1., 0., None
        if mode == "cp":
            t = torch.zeros((), dtype=torch.float64, device=model.X.device)
        elif mode in ("train", "function"):
            t, self.lam = 0., model.X.new_ones(())
            self.aux = ((None, torch.zeros_like(model.y)) if mode == "train"
                        else (model.X.new_zeros((starts.BATCH, 20)), model.X.new_zeros(starts.BATCH)))
        self.t = t
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model.zero_grad(set_to_none=True)
                _gradient(model, self.noise, t, self.lam, self.aux)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        model.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph, stream=stream):
            self.out = _gradient(model, self.noise, t, self.lam, self.aux)
        self.grads = [p.grad for p in model.parameters()]
        assert all(g is not None for g in self.grads)

    def bind(self):
        if self.model.X.is_cuda:
            for p, g in zip(self.model.parameters(), self.grads):
                p.grad = g

    def __call__(self, step, aux=None):
        self.noise.normal_()
        t, lam = guided.schedule(self.mode, step)
        if not self.model.X.is_cuda:
            self.model.zero_grad(set_to_none=True)
            return _gradient(self.model, self.noise, t, lam, aux)
        if self.mode == "cp":
            self.t.fill_(t)
        if self.aux is not None:
            assert lam > 0 and t == 0
            self.lam.fill_(lam)
            for a, b in zip(self.aux, aux):
                if a is not None:
                    a.copy_(b)
        self.graph.replay()
        return self.out


@torch.no_grad()
def _measure(model, eps, mode, step, check=None):
    t, lam = guided.schedule(mode, step)
    xi, logq = h.sample(model, eps)
    value, density, ll = guided.terms(model, xi, logq, t, lam, check)
    kl = density-model.log_prior(value)
    ev = model.decoder.events(value)
    paths = model.decoder.paths(value)
    row = dict(step=step, t=t, lam=lam, auxiliary=lam > 0, kl=kl.mean(),
               objective=(ll-kl).mean(), ll=ll.mean(), group_pip=ev["active"].float().mean(0),
               path_density=paths.mean(), no_path=(paths==0).float().mean())
    return {k: h.as_array(v) for k,v in row.items()}, h.as_array(value)


def _save(path, model, opt, seed, seconds):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(seed=int(seed), steps=1000, train_s=seconds,
                    state=model.state_dict(), optimizer=opt.state_dict(), rng=rng(model)), tmp)
    tmp.replace(path)


def fit(x, y, seed, loc=None, mode="natural", teacher=None, checkpoint=None, device="cuda"):
    """No-CP and ordinary-CP execution never consult a supplied teacher."""
    clock = lambda: h.clock(device)
    start = clock()
    model, opt = initialize(x, y, seed, loc, mode, device)
    if checkpoint is not None and (mode != "natural" or loc is not None):
        raise ValueError("Continuation is reserved for plain M50")
    fallback = mode in ("train", "function") and bool(teacher.constant)
    if fallback:
        mode = "cp"
    batches = check = None
    if mode in ("train", "function"):
        batches, check = guided.labels(model, teacher, mode, seed)
    del teacher
    eps = h.source_noise(model, 500, model.layout.dim, h.generator(model, 400000+seed))
    out = dict(init_hash=fingerprint(*(h.as_array(p) for p in model.parameters())),
               order_hash=fingerprint(h.as_array(model.flow.orderings)),
               eps_hash=fingerprint(h.as_array(eps)), guide_fallback=fallback,
               initial_loc=h.as_array(model.q0.loc).copy(),
               initial_log_sd=h.as_array(model.q0.raw_log_scale).copy())
    natural = _Capture(model, "natural")
    cp = _Capture(model, "cp") if mode != "natural" else None
    early = _Capture(model, mode) if batches else None
    trace = model.X.new_empty((1000, len(TRACE)))
    torch.manual_seed(300000+seed)
    out.update(start_rng=fingerprint(rng(model).numpy()), setup_s=clock()-start)
    rows, draws = [], []
    cp_s = natural_s = diagnostic_s = readout_s = 0.
    last = 0
    # Split before 40 and 120 so no teacher batch or CP transform is
    # present in the first update after its corresponding boundary.
    for step in (0, 20, 39, 40, 80, 119, 120, 1000):
        if step > last:
            before = clock()
            engine = early if step < 40 and early else cp if step < 120 and cp else natural
            engine.bind()
            for s in range(last+1, step+1):
                aux = batches[s-1] if engine is early else None
                trace[s-1].copy_(engine(s, aux))
                opt.step()
            elapsed = clock()-before
            if engine is natural:
                natural_s += elapsed
            else:
                cp_s += elapsed
            last = step
            if step == 39:
                early = batches = check = engine = aux = None
        if step in STEPS:
            before = clock()
            row, value = _measure(model, eps, mode, step, check)
            rows.append(row)
            draws.append(value)
            if step < 1000:
                diagnostic_s += clock()-before
            else:
                readout_s = clock()-before
    out.update({k: np.stack([row[k] for row in rows]) for k in rows[0]})
    out.update(xi=draws[-1], early_xi=np.stack(draws[:-1]), steps=1000,
               cp_s=cp_s, natural_s=natural_s, train_s=out["setup_s"]+cp_s+natural_s,
               diagnostic_s=diagnostic_s, readout_s=readout_s, end_rng=fingerprint(rng(model).numpy()),
               trace=h.as_array(trace), trace_columns=TRACE)
    for key in ("trace", "objective", "xi", "early_xi"):
        if not np.isfinite(out[key]).all():
            raise FloatingPointError("Nonfinite BNN "+key)
    if checkpoint is not None:
        _save(checkpoint, model, opt, seed, out["train_s"])
    return out


def extend(x, y, seed, checkpoint, budgets, device="cuda"):
    """Continue one N0 until each total training budget is reached.

    Reload/recapture, readouts and disk I/O do not consume a method's budget.
    Decisions use only the synchronized clock. Matched evaluation draws never
    advance the training RNG, including at the earlier of the two time points.
    """
    clock = lambda: h.clock(device)
    before = clock()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, opt = initialize(x, y, seed, None, "natural", device)
    if saved["steps"] != 1000 or saved["seed"] != seed:
        raise ValueError("Unexpected continuation state")
    for name in ("X", "y", "flow.orderings"):
        if not torch.equal(model.state_dict()[name].cpu(), saved["state"][name]):
            raise ValueError("Mismatched N0 data or flow order")
    model.load_state_dict(saved["state"])
    opt.load_state_dict(saved["optimizer"])
    assert all(st["step"].item() == 1000 for st in opt.state.values())
    eps = h.source_noise(model, 500, model.layout.dim, h.generator(model, 400000+seed))
    graph = _Capture(model, "natural")
    graph.bind()
    if model.X.is_cuda:
        torch.cuda.set_rng_state(saved["rng"], model.X.device)
    else:
        torch.set_rng_state(saved["rng"])
    elapsed, step = saved["train_s"], 1000
    resume_s = clock()-before
    records = {}
    batch = model.X.new_empty((128, len(TRACE)))
    for key, target in sorted(budgets.items(), key=lambda kv: kv[1]):
        if not np.isfinite(target) or target < 0:
            raise ValueError("Invalid elapsed-time budget")
        start = elapsed
        while elapsed < target:
            begin = clock()
            chunk = min(128, max(1, int(.75*(target-elapsed)*step/elapsed)))
            for i in range(chunk):
                step += 1
                batch[i].copy_(graph(step))
                opt.step()
            elapsed += clock()-begin
            if not torch.isfinite(batch[:chunk]).all().item():
                raise FloatingPointError("Nonfinite N0 continuation")
        begin = clock()
        row, value = _measure(model, eps, "natural", step)
        if not np.isfinite(value).all() or not np.isfinite(row["objective"]):
            raise FloatingPointError("Nonfinite extended readout")
        record = {k: np.stack([v]) for k,v in row.items()}
        record.update(xi=value, steps=step, train_s=elapsed, budget_s=float(target),
                      difference_s=elapsed-target, extra_s=elapsed-saved["train_s"],
                      incremental_s=elapsed-start, resume_s=resume_s, readout_s=clock()-begin,
                      eps_hash=fingerprint(h.as_array(eps)), end_rng=fingerprint(rng(model).numpy()))
        records[key] = record
    return records
