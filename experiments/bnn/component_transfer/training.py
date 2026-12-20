"""Paired natural-ELBO branches and a separate replay of the historical guided control."""
from pathlib import Path

import numpy as np
import torch

from Python.bnn.model import Decoder
from ..fit import fingerprint
from ..hidden_layers import engine as h
from ..poly_transfer import guided, training as old
from ..recovery.training import accelerate
from . import base, network

STEPS = (0, 100, 200, 1000)


def blocks(layout):
    """Disjoint Gaussian coordinates, keyed by the phase of first update."""
    width = layout.widths[1]
    p = width*3//4
    (w1, b1), (w2, b2), (w3, b3) = layout.blocks
    late = (slice(w1.start, b1.stop), slice(layout.J, layout.dim))
    second, free = [b3], []
    for sl, count in ((w2, p*width), (b2, p), (w3, p)):
        second.append(slice(sl.start, sl.start+count))
        free.append(slice(sl.start+count, sl.stop))
    return free, second, late


class PhasedAdam:
    """Non-overlapping storage views give each block genuine Adam state and clock.

    Differentiation always uses the original two full Gaussian parameters.
    Only released views receive a grad or enter clipping. Adam never sees a
    frozen coordinate, even during bias correction. The IAF releases last.
    """
    def __init__(self, model, protect):
        self.model = model
        self.parts = []
        self.parameters = []
        if protect:
            for phase, slices in enumerate(blocks(model.layout)):
                for p in model.q0.parameters():
                    for index in slices:
                        view = p.detach()[index]
                        self.parts.append((phase, view, p, index))
                        self.parameters.append(view)
            self.parameters.extend(model.flow.parameters())
        else:
            self.parameters = list(model.parameters())
        self.opt = torch.optim.Adam(self.parameters, lr=.0003)

    def bind(self, phase):
        for start, view, source, index in self.parts:
            view.grad = source.grad[index] if start <= phase else None

    def verify(self, completed):
        """Check lazy moment initialization and the clocks after each stage."""
        def check(p, count):
            state = self.opt.state.get(p)
            if (count == 0 and state) or (count and (not state or state["step"].item() != count)):
                raise AssertionError("Wrong Adam state or step")
        for start, view, _, _ in self.parts:
            check(view, max(0, completed - STEPS[start]))
        for p in self.model.parameters():
            if self.parts and any(p is q for q in self.model.q0.parameters()):
                continue
            check(p, max(0, completed - (200 if self.parts else 0)))


class _Wide(Decoder):
    """Broadcast the two shared thresholds. Avoid sorting repeated indices on CUDA."""
    def events(self, xi):
        _, v, tau = xi.split((self.layout.J, self.layout.G, 2), 1)
        m = torch.cat((v[:, :20] - tau[:, :1], v[:, 20:] - tau[:, 1:]), dim=1)
        edge = torch.finfo(m.dtype).eps
        x = m.clamp(edge, 1-edge)
        g = torch.sigmoid(1. / (1.-x) - 1. / x)
        active = m > 0
        return dict(margin=m, active=active, gate=torch.where(active & (m < 1), g, (m >= 1).to(m)))


def initialize(x, y, seed, loc=None, width=20, protect=False, device="cuda"):
    model = network.m50(x, y, seed, width, device)
    if loc is not None:
        new = model.X.new_tensor(loc)
        j = model.layout.J
        if new.shape != model.q0.loc.shape or not torch.equal(new[j:], model.q0.loc[j:]):
            raise ValueError("Only the original weight and bias locations may change")
        with torch.no_grad():
            model.q0.loc.copy_(new)
    if model.X.is_cuda:
        if width == 20:
            accelerate(model)
        else:
            model.decoder = _Wide(model.layout, gate_type="smooth_step").to(device)
    return model.train(), PhasedAdam(model, protect)


class _Gradient:
    """Capture deterministic work only. Draws and ordinary Adam stay eager."""
    def __init__(self, model, policy, phase):
        self.model, self.phase, self.policy = model, phase, policy
        self.noise = model.X.new_zeros(32, model.layout.dim)
        if not model.X.is_cuda:
            return
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.gradient()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.out = self.gradient()

    def gradient(self):
        model = self.model
        model.zero_grad(set_to_none=True)
        if self.phase < 2:
            # The frozen six-layer IAF is exactly identity with logdet zero.
            q = model.q0
            xi = q.loc[None, :] + q.raw_log_scale.clamp(-5., 2.).exp()[None, :] * self.noise
            density = q.log_prob(xi)
        else:
            xi, density = h.sample(model, self.noise)
        ll = model.log_likelihood(xi)
        prior = model.log_prior(xi)
        obj = (ll + prior - density).mean()
        (-obj).backward()
        self.policy.bind(self.phase)
        norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters, 5.)
        with torch.no_grad():
            live = (model.decoder.paths(xi) > 0).sum()
            return torch.stack((obj, norm, ll.mean(), (density-prior).mean(), live))

    def __call__(self):
        self.noise.normal_()
        if not self.noise.is_cuda:
            return self.gradient()
        self.graph.replay()
        return self.out


def _save(path, key, model, opt, history):
    payload = dict(key=key, model=model.state_dict(), opt=opt.state_dict(),
                   rng=old.rng(model), history=history)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


@torch.no_grad()
def _protection(model, draws):
    # Check all 500 common draws on identical training inputs, outside the objective.
    def values(xi):
        return network.contributions(model.decoder, model.X[:100], xi)
    a, b = values(draws[0].to(model.X.device))
    c, d = values(draws[1].to(model.X.device))
    return float((a-c).abs().max()), float((b-d).abs().max())


def fit(x, y, seed, loc=None, width=20, protect=False, device="cuda", checkpoint=None):
    """The merged location is the only transferred object. No teacher or test argument."""
    clock = lambda: h.clock(device)
    begin = clock()
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, policy = initialize(x, y, seed, loc, width, protect, device)
    return _run(model, seed, begin, policy=policy, checkpoint=checkpoint)


def fit_cp(x, y, seed, teacher, device="cuda"):
    """Historical control only. The teacher may supply labels solely on this route."""
    begin = h.clock(device)
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    fallback = bool(teacher.constant)
    mode = "cp" if fallback else "function"
    model, opt = old.initialize(x, y, seed, None, mode, device)
    batches, check = (None, None) if fallback else guided.labels(model, teacher, mode, seed)
    del teacher
    engines = {k: old._Capture(model, k) for k in ("natural", "cp")}
    if batches:
        engines["function"] = old._Capture(model, mode)
    return _run(model, seed, begin, mode=mode, engines=engines, opt=opt, batches=batches, check=check)


def _run(model, seed, begin, *, policy=None, checkpoint=None, mode="natural",
         engines=None, opt=None, batches=None, check=None):
    device = model.X.device
    clock = lambda: h.clock(device)
    protect = bool(policy and policy.parts)
    if policy:
        opt = policy.opt
    eps = h.source_noise(model, 500, model.layout.dim, h.generator(model, 400000+seed))
    torch.manual_seed(300000+seed)
    out = dict(init_hash=fingerprint(*(h.as_array(p) for p in model.parameters())),
               order_hash=fingerprint(h.as_array(model.flow.orderings)), protect=protect,
               eps_hash=fingerprint(h.as_array(eps)), start_rng=fingerprint(old.rng(model).numpy()),
               initial_loc=h.as_array(model.q0.loc).copy(), guide_fallback=mode=="cp",
               initial_log_sd=h.as_array(model.q0.raw_log_scale).copy())
    trace = model.X.new_empty((1000, len(old.TRACE)))
    history = dict(rows=[], draws=[], phase_s=[], release_delta=[], release_grad=[],
                   diagnostic_s=0., cp_s=0., setup_s=clock()-begin)
    if checkpoint is not None:
        path = Path(checkpoint)
        key = dict(seed=int(seed), protect=protect, init=out["init_hash"], device=str(device),
                   train=fingerprint(h.as_array(model.X), h.as_array(model.y)),
                   sources=base.hashes("training", "network"), torch=str(torch.__version__))
        if path.exists():
            restore = torch.load(path, weights_only=True, map_location="cpu")
            if key != restore["key"]:
                raise ValueError("Checkpoint settings do not match the requested run")
            model.load_state_dict(restore["model"])
            opt.load_state_dict(restore["opt"])
            history = restore["history"]
            saved = history.pop("trace")
            trace[:len(saved)].copy_(saved)
            if model.X.is_cuda:
                torch.cuda.set_rng_state(restore["rng"], device)
            else:
                torch.set_rng_state(restore["rng"])
            policy.verify(len(saved))
            del restore

    def measure(step):
        start = clock()
        row, value = old._measure(model, eps, mode, step, check)
        history["rows"].append({k: torch.as_tensor(v) for k,v in row.items()})
        history["draws"].append(torch.from_numpy(value))
        if step < 1000:
            history["diagnostic_s"] += clock()-start
        else:
            out["readout_s"] = clock()-start

    if not history["rows"]:
        measure(0)
    engine = None
    for i in range(len(history["phase_s"]), 3):
        start, end = STEPS[i:i+2]
        if policy and (engine is None or protect):
            t = clock()
            engine = _Gradient(model, policy, i if protect else 2)
            history["setup_s"] += clock()-t
        before = clock()
        if policy:
            fresh = [v for s, v, _, _ in policy.parts if s == i]
            initial = [p.clone() for p in fresh]
            for j in range(start, end):
                trace[j].copy_(engine())
                opt.step()
                if j == start and fresh:
                    history["release_delta"].append(torch.stack(
                        [(p-q).abs().max() for p,q in zip(fresh, initial)]).max().item())
                    history["release_grad"].append(torch.stack(
                        [p.grad.abs().max() for p in fresh]).max().item())
        else:
            # The guided control consumes labels at updates 1..39 only.
            # CP continues through 119, then the natural objective takes over.
            for lo, hi, name in ((0, 39, mode), (39, 119, "cp"), (119, 1000, "natural")):
                a, b = max(lo, start), min(hi, end)
                if b <= a:
                    continue
                t = clock()
                engines[name].bind()
                for j in range(a, b):
                    aux = batches[j] if name == "function" else None
                    trace[j].copy_(engines[name](j+1, aux))
                    opt.step()
                if name != "natural":
                    history["cp_s"] += clock()-t
                if b == 39:
                    aux = batches = check = None
        history["phase_s"].append(clock()-before)
        if policy:
            policy.verify(end)
        if not torch.isfinite(trace[start:end]).all().item():
            raise FloatingPointError(f"Nonfinite update at steps {start+1}..{end}")
        measure(end)
        if checkpoint is not None and end < 1000:
            history["trace"] = trace[:end].cpu().clone()
            _save(path, key, model, opt, history)
            del history["trace"]
    t = clock()
    draws = history.pop("draws")
    rows = history.pop("rows")
    pd, fd = _protection(model, draws)
    if protect and (pd != 0. or fd <= 0. or min(history["release_delta"]) <= 0. or
                    min(history["release_grad"]) <= 0.):
        raise AssertionError("Protection or release check failed")
    history["diagnostic_s"] += clock()-t
    out.update({k: torch.stack([row[k] for row in rows]).numpy() for k in rows[0]})
    out.update({"param."+key: h.as_array(p) for key, p in model.named_parameters()})
    out.update(**history, xi=draws[-1].numpy(), early_xi=torch.stack(draws[:-1]).numpy(),
               protected_diff=pd, free_diff=fd, trace=h.as_array(trace), trace_columns=old.TRACE,
               steps=1000, natural_s=sum(history["phase_s"])-history["cp_s"],
               train_s=history["setup_s"]+sum(history["phase_s"]),
               peak_mb=torch.cuda.max_memory_allocated(device)/2**20 if model.X.is_cuda else 0.,
               end_rng=fingerprint(old.rng(model).numpy()))
    for key in ("objective", "xi", "early_xi"):
        if not np.isfinite(out[key]).all():
            raise FloatingPointError("Nonfinite " + key)
    return out
