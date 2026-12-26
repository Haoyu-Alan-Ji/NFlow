"""Only training X and y enter this module. Noise draws and Adam are outside the graph."""
import time

import numpy as np
import torch

from Python.bnn.model import Decoder
from Python.bnn.train import initialize
from ..fit import fingerprint, key, LAYOUT
from ..hidden_layers.engine import sample
from ..recovery import conditional
from .base import MODES, CLOCKS

TRACE = ("elbo", "norm", "ll", "kl", "logq_correction", "t")


def clock(mode, step):
    if mode not in MODES or step < 0:
        raise ValueError((mode, step))
    if mode == "full":
        return 0.
    return conditional.progress(step) if mode == "short" else 1.


class SharedDecoder(Decoder):
    """Equivalent threshold broadcasts without CUDA index_select backward sorting."""
    def __init__(self, layout):
        super().__init__(layout, gate_type="smooth_step")
        p = layout.widths[0]
        assert self.dense_nodes and layout.R == 2 and not layout.groups
        assert layout.r == (1,)*p+(2,)*(layout.G-p)

    def events(self, xi):
        l = self.layout
        _, v, tau = xi.split((l.J, l.G, l.R), dim=1)
        p = l.widths[0]
        m = torch.cat((v[:, :p]-tau[:, :1], v[:, p:]-tau[:, 1:]), 1)
        active = m > 0
        eps = torch.finfo(m.dtype).eps
        x = m.clamp(eps, 1.-eps)
        g = torch.sigmoid(1./(1.-x)-1./x)
        gate = torch.where(active & (m < 1.), g, (m >= 1.).to(m))
        return dict(margin=m, active=active, gate=gate)


@torch.no_grad()
def calibrate(net, spec):
    l = net.layout
    events = net.decoder.events(net.q0.loc[None, :])
    offsets = net.decoder.by_layer(events["margin"])
    evidence = net.q0.loc[l.J:l.J+l.G].split(l.widths[:-1])
    for name, v, margins in zip(("ax", "a1", "a2"), evidence, offsets, strict=True):
        v.add_(spec[name] - margins.mean())
    if spec["mode"] != "ordinary":
        conditional.unit_(net)


def noise(net, seed, n):
    gen = torch.Generator(device=net.X.device).manual_seed(seed)
    return net.X.new_empty(n, net.layout.dim).normal_(generator=gen)


@torch.no_grad()
def initial(net, eps):
    raw, _ = sample(net, eps)
    ev = net.decoder.events(raw)
    loc = net.decoder.events(net.q0.loc[None, :])["margin"]
    out = {}
    for name, a in (("loc", loc), ("margin", ev["margin"]), ("open", ev["active"]), ("gate", ev["gate"])):
        for layer, v in zip(("x", "h1", "h2"), net.decoder.by_layer(a), strict=True):
            out[layer+"_"+name] = float(v.double().mean())
    return out


def parameters(net):
    return fingerprint(*(p.detach().cpu().numpy() for p in net.parameters()))


def build(x, y, cfg, fast=True, device="cuda"):
    x, y = (torch.as_tensor(a, device=device) for a in (x, y))
    net = initialize(x, y, LAYOUT, cfg["fit_seed"], **cfg["model"])
    if fast:
        net.decoder = SharedDecoder(net.layout).to(device)
    eps = noise(net, cfg["diagnostic_seed"], cfg["diagnostic_draws"])
    pair = dict(raw_hash=parameters(net), order_hash=fingerprint(net.flow.orderings.cpu().numpy()),
                rng_hash=fingerprint(rng(net).numpy()))
    before = initial(net, eps)
    calibrate(net, cfg["spec"])
    after = initial(net, eps)
    pair.update(init_hash=parameters(net))
    return net, pair, {when+"_"+k: v for when, diag in (("before", before), ("after", after))
                       for k, v in diag.items()}


def gradient(net, eps, t):
    raw, logq0 = sample(net, eps)
    xi, logq = conditional.transform(net, raw, logq0, t)
    ll = net.log_likelihood(xi)
    prior = net.log_prior(xi)
    objective = (ll+prior-logq).mean()
    (-objective).backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
    with torch.no_grad():
        return torch.stack((objective, norm, ll.mean(), (logq-prior).mean(), (logq-logq0).mean()))


class Gradient:
    """Capture only the deterministic differentiable map and clip."""
    def __init__(self, net, cp, count=32):
        self.net = net
        self.eps = net.X.new_zeros(count, net.layout.dim)
        self.t = net.X.new_zeros((), dtype=torch.float64) if cp else 1.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                net.zero_grad(set_to_none=True)
                gradient(net, self.eps, self.t)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        net.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph, stream=stream):
            self.out = gradient(net, self.eps, self.t)
        self.grads = [p.grad for p in net.parameters()]
        assert all(g is not None for g in self.grads)

    def __call__(self, t, eps=None):
        if eps is None:
            self.eps.normal_()
        else:
            self.eps.copy_(eps)
        if torch.is_tensor(self.t):
            assert t < 1.
            self.t.fill_(t)
        else:
            assert t == 1.
        for p, g in zip(self.net.parameters(), self.grads):
            p.grad = g
        self.graph.replay()
        return self.out


@torch.no_grad()
def readout(net, cfg, step, diagnostic=False):
    count = 32 if diagnostic else cfg["train"]["final_draws"]
    seed = cfg["diagnostic_seed"] if diagnostic else cfg["readout_seed"]
    eps = noise(net, seed, count)
    t = clock(cfg["spec"]["mode"], step)
    raw, q0 = sample(net, eps)
    # Compute H on training rows only, in blocks to limit temporary memory.
    pieces = [conditional.transform(net, u, q, t) for u, q in zip(raw.split(32), q0.split(32))]
    xi, logq = (torch.cat(a) for a in zip(*pieces))
    return dict(xi=xi.cpu().numpy(), raw=raw.cpu().numpy(), logq=logq.cpu().numpy(),
                correction=(logq-q0).cpu().numpy(), eps_hash=fingerprint(eps.cpu().numpy()))


def rng(net):
    return torch.cuda.get_rng_state(net.X.device) if net.X.is_cuda else torch.get_rng_state()


def checkpoint(path, net, opt, cfg, step, trace, diagnostics, seconds):
    # Data, masks, ordering and buffers are deterministic functions of the saved config and seed.
    obj = dict(config_key=key(cfg), step=step, params=dict(net.named_parameters()),
               train_hash=fingerprint(net.X.cpu().numpy(), net.y.cpu().numpy()),
               optimizer=opt.state_dict() if step < cfg["train"]["epochs"] else None,
               rng=rng(net), trace=trace[:step].cpu(), diagnostics=diagnostics, seconds=seconds)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def restore(path, net, cfg, opt=None):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["config_key"] != key(cfg) or obj["train_hash"] != fingerprint(net.X.cpu().numpy(), net.y.cpu().numpy()):
        raise ValueError("Checkpoint does not match training rows or protocol")
    pars = dict(net.named_parameters())
    assert pars.keys() == obj["params"].keys()
    with torch.no_grad():
        for k, p in pars.items():
            p.copy_(obj["params"][k])
    if opt is not None and obj["optimizer"] is not None:
        opt.load_state_dict(obj["optimizer"])
    if net.X.is_cuda:
        torch.cuda.set_rng_state(obj["rng"], net.X.device)
    else:
        torch.set_rng_state(obj["rng"])
    return obj["step"], obj["trace"], obj["diagnostics"], obj["seconds"]


def diagnose(net, cfg, step):
    d = readout(net, cfg, step, True)
    return [step, clock(cfg["spec"]["mode"], step), float(d["correction"].mean()),
            float(np.abs(d["raw"]-d["xi"]).max())]


def train(net, cfg, path, interrupt_at=None):
    spec, budget = cfg["spec"], cfg["train"]
    epochs = budget["epochs"]
    opt = torch.optim.Adam(net.parameters(), lr=budget["lr"])
    trace = net.X.new_empty(epochs, len(TRACE))
    start, elapsed = 0, 0.
    if path.exists():
        start, old, checks, elapsed = restore(path, net, cfg, opt)
        trace[:start].copy_(old)
    else:
        checks = [diagnose(net, cfg, 0)]
    engine = None
    net.train()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for s in range(start+1, epochs+1):
        t = clock(spec["mode"], s)
        if engine is None or torch.is_tensor(engine.t) != (t < 1.):
            engine = Gradient(net, t < 1., budget["train_draws"])
        trace[s-1, :-1].copy_(engine(t))
        trace[s-1, -1] = t
        opt.step()
        if s in CLOCKS:
            checks.append(diagnose(net, cfg, s))
        if s in (500, epochs, interrupt_at):
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-begin
            checkpoint(path, net, opt, cfg, s, trace, checks, elapsed)
            if s == interrupt_at:
                return
            begin = time.perf_counter()
    net.eval()
    return trace.cpu().numpy(), np.array(checks), elapsed


def validate(trace, checks, mode):
    if not (np.isfinite(trace).all() and np.isfinite(checks).all()):
        raise FloatingPointError("Nonfinite training trace or diagnostics")
    assert trace.shape == (1000, len(TRACE))
    np.testing.assert_allclose(trace[:, 0], trace[:, 2]-trace[:, 3], atol=.01, rtol=3e-6)
    np.testing.assert_array_equal(checks[:, 0], CLOCKS)
    for times, actual, corrections in [(range(1, 1001), trace[:, -1], trace[:, -2]),
                                       (CLOCKS, checks[:, 1], checks[:, 2])]:
        expected = np.array([clock(mode, s) for s in times], dtype=actual.dtype)
        np.testing.assert_array_equal(expected, actual)
        assert np.all(corrections[expected == 1.] == 0) and np.all(corrections[expected < 1.] > 0)
    assert np.all((checks[:, 3] > 0) == (checks[:, 1] < 1.))
