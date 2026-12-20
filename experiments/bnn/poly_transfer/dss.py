"""P3 uses the scalar Gaussian RAT-Flow with a single shared threshold.

Use the Gaussian baseline's fixed readout (step 25), not the full 800-step
AAAI timing experiment. No later checkpoints or validation diagnostics are
needed to define this estimator. Each stage has a new optimizer. All donors
must have been estimated on the very same centered training design.
"""
import hashlib
import math
import time
from functools import lru_cache

import numpy as np
from scipy.special import expit, logit, ndtri
import torch

from Python.model import build_flow_vi


SETTINGS = dict(
    reference="test/AAAI/unified_formal/protocol.json:settings.baseline.rat",
    steps=25, draws=5000, elbo_samples=64, starts=1, sigma2=1., temperature=.075,
    prior="iid standard normal", cycles=4, coupling="semantic", hidden_units=64,
    hidden_layers=2, scale_clip=2., lr=5e-6, grad_clip=3., optimizer="Adam",
    betas=[.9, .999], eps=1e-8, gate_logit_slope=1.25, gate_logit_offset=1.8,
    slab_mean_factor=.995, slab_sd_factor=1.18, gate_sd=1., threshold_sd=.25,
    decode="mean of s * (u>t) on common joint draws", posterior_seed_offset=130000,
    transfer="prefix basis: copy base and all old conditioners; zero new connections",
)


def _model(n, p, device):
    c = SETTINGS
    return build_flow_vi(
        torch.zeros(n, p), torch.zeros(n), sigma2=c["sigma2"], tau=c["temperature"],
        family="gaussian", K_flow=c["cycles"], coupling_type=c["coupling"],
        conditioner_type="mlp", hidden_units=c["hidden_units"],
        num_hidden_layers=c["hidden_layers"], scale_clip=c["scale_clip"],
    ).to(device)


def _fingerprint(x, y):
    digest = hashlib.sha256()
    for value in (x, y):
        digest.update(np.ascontiguousarray(value, dtype=np.float32))
    return digest.hexdigest()


def _donor(donor, p):
    prob, mean, sd = [np.asarray(donor[k], dtype=float)
                      for k in ("pip", "mean_active", "sd_active")]
    if (not all(v.shape == (p,) for v in (prob, mean, sd))
            or not np.isfinite([prob, mean, sd]).all() or np.any(sd <= 0)
            or np.any((prob < 0) | (prob > 1))):
        raise ValueError("Expected finite same-stage MFVB donor vectors")
    c = SETTINGS
    target = expit(c["gate_logit_slope"]*logit(prob.clip(1.e-6, 1.-1.e-6))
                   + c["gate_logit_offset"]).clip(1.e-6, 1.-1.e-6)
    margin_sd = math.hypot(c["gate_sd"], c["threshold_sd"])
    threshold = -margin_sd*ndtri(target.mean())
    loc = np.r_[mean*c["slab_mean_factor"], threshold + margin_sd*ndtri(target), threshold]
    log_sd = np.log(np.r_[sd*c["slab_sd_factor"], np.full(p, c["gate_sd"]), c["threshold_sd"]])
    return np.stack((loc, log_sd)), ndtri(target)


@torch.no_grad()
def _extend_layer(layer, old, q, p):
    """Embed an old (s,u,t) conditioner with identity on new coordinates."""
    first, _, middle, _, last = layer.net.net
    first.weight.zero_()
    first.weight[:, :q].copy_(old["0.weight"][:, :q])
    if layer.mode == "t":
        first.weight[:, p:p+q].copy_(old["0.weight"][:, q:])
    else:
        first.weight[:, -1].copy_(old["0.weight"][:, -1])
    first.bias.copy_(old["0.bias"])
    middle.weight.copy_(old["2.weight"])
    middle.bias.copy_(old["2.bias"])
    for key, param in (("4.weight", last.weight), ("4.bias", last.bias)):
        if layer.mode == "t":
            param.copy_(old[key])
        else:
            param.zero_()
            param[:q].copy_(old[key][:q])
            param[p:p+q].copy_(old[key][q:])


@torch.no_grad()
def _initialize(model, donor, previous):
    p = model.generative_model.p
    base, quantile = _donor(donor, p)
    loc, logsd = model.q0.loc, model.q0.raw_log_scale
    initial = loc.new_tensor(base)
    loc.copy_(initial[0])
    logsd.copy_(initial[1])
    layers = model.posterior_flow.layers
    if previous is None:
        # This also resets every parameter when a CUDA graph is reused.
        for layer in layers:
            first, _, middle, _, last = layer.net.net
            first.reset_parameters()
            middle.reset_parameters()
            last.weight.zero_()
            last.bias.zero_()
        return
    old = previous["saved"]
    q = len(old["terms"])
    for dest, src in ((loc, old["loc"]), (logsd, old["logsd"])):
        dest[:q].copy_(src[:q])
        dest[p:p+q].copy_(src[q:2*q])
        dest[-1].copy_(src[-1])
    # New gate locations use the *retained* threshold base, not a refitted
    # one. The inherited flow can subsequently shift the threshold.
    threshold_var = (2*model.q0.log_scale()[-1]).exp()
    margin_sd = (SETTINGS["gate_sd"]**2 + threshold_var).sqrt()
    loc[p+q:2*p].copy_(loc[-1] + margin_sd*loc.new_tensor(quantile[q:]))
    for layer, saved in zip(layers, old["layers"], strict=True):
        _extend_layer(layer, saved, q, p)


def _save(model, terms, data_hash):
    return dict(loc=model.q0.loc.detach().clone(),
                logsd=model.q0.raw_log_scale.detach().clone(),
                layers=[{k: v.clone() for k, v in layer.net.net.state_dict().items()}
                        for layer in model.posterior_flow.layers],
                terms=terms.copy(), data_hash=data_hash)


class _Engine:
    """Reuse only allocations and captured arithmetic, never fitted parameters."""
    def __init__(self, n, p, device):
        self.model = _model(n, p, device)
        self.graph = None
        self.cuda = device.type == "cuda"
        c = SETTINGS
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=c["lr"], betas=tuple(c["betas"]), eps=c["eps"],
            fused=self.cuda, capturable=self.cuda)
        if self.cuda:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.step()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.stat = self.step()

    def step(self):
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.model.neg_elbo(num_samples=SETTINGS["elbo_samples"])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), SETTINGS["grad_clip"])
        self.optimizer.step()
        return torch.stack((loss.detach(), norm))

    def train(self):
        if self.optimizer.state:
            torch._foreach_zero_([v for state in self.optimizer.state.values()
                                  for v in state.values()])
        stats = []
        for _ in range(SETTINGS["steps"]):
            if self.graph is None:
                stats.append(self.step())
            else:
                self.graph.replay()
                stats.append(self.stat.clone())
        return torch.stack(stats).cpu().numpy()


@lru_cache(maxsize=12)
def _engine(n, p, device):
    return _Engine(n, p, device)


@torch.no_grad()
def _draw(model, count):
    _, z0 = model.q0.rsample(count)
    z = model.posterior_flow(z0)
    s, u, t = model.generative_model.split(z)
    events = u > t
    return s*events, events


@torch.no_grad()
def _summary(model, return_events):
    count = SETTINGS["draws"]
    # Chunk only the forward pass. PIPs and groups use the very same events
    # as E[s 1(u>t)]; do not take a product of two marginal averages.
    batch = 1000
    coeffs, events = [], []
    for offset in range(0, count, batch):
        hard, active = _draw(model, min(batch, count-offset))
        coeffs.append(hard.sum(0, dtype=torch.float64))
        events.append(active)
    beta = torch.stack(coeffs).sum(0).cpu().numpy()
    active = torch.cat(events)
    pip = active.sum(0).cpu().numpy()/count
    return beta/count, pip, active.cpu().numpy() if return_events else None


def fit(x, y, terms, seed, previous=None, *, donor, return_events=True, device="cuda"):
    """Estimate one fold and degree in standardized column coordinates.

    Inputs are only training-fold columns, centered noisy response, basis IDs,
    seed and that fold's MFVB donor. 'saved' is ephemeral for the next degree.
    Elapsed seconds exclude the donor, which must be accounted for by the caller.
    """
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    x, y, terms = np.asarray(x), np.asarray(y), np.asarray(terms)
    n, p = x.shape
    if y.shape != (n,) or terms.shape != (p, 4) or not (n and p):
        raise ValueError("Expected non-empty X, a vector y, and (p,4) basis IDs")
    q = 0
    if previous is not None:
        old = previous["saved"]
        q = len(old["terms"])
        if (not 0 < q <= p or not np.array_equal(terms[:q], old["terms"])
                or _fingerprint(x[:, :q], y) != old["data_hash"]):
            raise ValueError("Expansion must preserve old term IDs and training fold")
    data_hash = _fingerprint(x, y)
    devices = [device] if device.type == "cuda" else []
    posterior_seed = int(seed) + SETTINGS["posterior_seed_offset"]
    with torch.random.fork_rng(devices=devices):
        engine = _engine(n, p, device)
        model = engine.model
        obs = model.generative_model
        obs.X.copy_(torch.as_tensor(x, dtype=obs.X.dtype))
        obs.y.copy_(torch.as_tensor(y, dtype=obs.y.dtype))
        torch.random.default_generator.manual_seed(int(seed))
        if devices:
            torch.cuda.manual_seed(int(seed))
        _initialize(model, donor, previous)
        if devices:
            torch.cuda.synchronize(device)
        initialized = time.perf_counter()
        stats = engine.train()
        if not np.isfinite(stats).all():
            raise FloatingPointError("Non-finite RAT-Flow training trace")
        saved = _save(model, terms, data_hash)
        if devices:
            torch.cuda.synchronize(device)
        trained = time.perf_counter()
        if devices:
            torch.cuda.manual_seed(posterior_seed)
        else:
            torch.random.default_generator.manual_seed(posterior_seed)
        beta, pip, events = _summary(model, return_events)
        if not np.isfinite(beta).all():
            raise FloatingPointError("Non-finite RAT-Flow posterior mean")
    finished = time.perf_counter()
    meta = dict(**SETTINGS, device=str(device), seed=int(seed), posterior_seed=posterior_seed,
                inherited=q, data_hash=data_hash, init_seconds=initialized-started,
                train_seconds=trained-initialized, draw_seconds=finished-trained,
                fit_seconds=finished-started, neg_elbo=stats[:, 0].tolist(),
                grad_norm=stats[:, 1].tolist())
    return dict(beta=beta, pip=pip, events=events, meta=meta, saved=saved)
