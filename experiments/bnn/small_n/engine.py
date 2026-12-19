"""Paired input shifts, full-batch Adam and draw-aligned diagnostics."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import time

import torch
import numpy as np
from scipy.special import ndtr, ndtri

from Python.bnn.model import Layout
from Python.bnn.train import initialize, _FlowForward
from Python.bnn.metrics import recovery, selection
from ..fit import ROOT, config, fingerprint, software
from ..homogeneous.training import diagnostic_draws
from . import design

STEPS = (0, 50, 100, 300, 500, 1000)
METHODS = ("Default", "Nonparametric", "MFVB")
SEEDS_A, SEEDS_B = (811, 812, 813), (821, 822, 823, 824, 825)


def runtime(device):
    info = software(device)
    for path in ("small_n/design", "small_n/engine", "small_n/donors", "small_n/study",
                 "homogeneous/training", "homogeneous/design", "nonlinear/shapes", "run"):
        name = "experiments/bnn/" + path + ".py"
        info["source_sha256"][name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    name = "Python/ratflow/mfvb.py"
    info["source_sha256"][name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    return info


def settings(stage, shape, seed, info):
    p = {"A1": 6, "A2": 20, "A3": 50, "B": 20}[stage]
    baseline = config(seed, 1., info, info["device"] == "cuda")
    fit_seed = 100000 + seed + p
    cfg = {k: baseline[k] for k in ("optimizer", "roles", "prior", "slab", "init",
                                   "threshold", "near_constant_sd", "readout")}
    return dict(**cfg, stage=stage, shape=shape, seed=seed, runtime=info,
                dgp=dict(n=125, n_train=100, p=p, uniform=[-2.5, 2.5], noise_sd=1.,
                         signal_sd=1.5, scaling="population per component, disjoint inputs",
                         quadrature_per_half=design.ORDER, **design.seeds(seed)),
                layout=asdict(Layout((p, 20, 20, 1), R=2, r=(1,)*p+(2,)*40)),
                fit_seed=fit_seed, jitter_seed=fit_seed+99173,
                train_seed=300000+seed, diagnostic_seed=400000+seed,
                screen_seed=500000+seed, mfvb_seed=600000+seed,
                model=dict(baseline["model"], gate_type="smooth_step", gate_scale=1.,
                           flow_seed=fit_seed+17),
                train=dict(baseline["train"], warmup=0, epochs=1000), checkpoints=STEPS,
                screening=dict(folds=5, bins=3, shrinkage=3, permutations=99, cutoff=.10),
                mfvb=dict(center="training X and y", dtype="float64", sigma2=1., lr=.035,
                          epochs=700, clip=50., restarts=1, pi=.1, slab_var=1.,
                          slab_mode="em", m_steps=30, final_e=10, draws=0),
                mapping=dict(weight=.8, lower=.1, upper=.9),
                timing="synchronized seconds, setup + donor + transfer + train incl capture "
                       "+ final readout. Diagnostics, checks, file IO and plots separate.")


def start_model(X_train, y_train, cfg):
    device = cfg["runtime"]["device"]
    x, y = (torch.as_tensor(a, device=device) for a in (X_train, y_train))
    return initialize(x, y, Layout(**cfg["layout"]), cfg["fit_seed"], **cfg["model"])


def coordinates(model):
    layout = model.layout
    p = layout.widths[0]
    return slice(layout.J, layout.J+p), layout.J + layout.G


@torch.no_grad()
def opening(model):
    v, t = coordinates(model)
    mu = model.q0.loc.cpu().double().numpy()
    sigma = model.q0.raw_log_scale.clamp(-5, 2).exp().cpu().double().numpy()
    d = np.hypot(sigma[v], sigma[t])
    return ndtr((mu[v]-mu[t])/d), mu[t], d


@torch.no_grad()
def transfer(model, score, mapping):
    p0, tau, d = opening(model)
    target = p0.copy()
    if score is not None:
        a = np.asarray(score, float)
        if a.shape != p0.shape or not np.isfinite(a).all():
            raise ValueError("Expected one finite score for every input")
        if np.ptp(a) > 0:
            target = np.clip(p0+mapping["weight"]*(a-a.mean()), mapping["lower"], mapping["upper"])
            v, _ = coordinates(model)
            model.q0.loc[v].copy_(torch.as_tensor(tau + d*ndtri(target)))
    return dict(p0=p0, target=target, d=d, tau0=tau)


@torch.no_grad()
def check_start(base, model, target):
    v, _ = coordinates(model)
    old = base.state_dict()
    for name, value in model.state_dict().items():
        expected = old[name]
        if name == "q0.loc":
            expected = expected.clone()
            expected[v] = value[v]
        if not torch.equal(value, expected):
            raise AssertionError("Unintended transfer to " + name)
    np.testing.assert_allclose(opening(model)[0], target, atol=5e-8, rtol=0.)
    # The IAF must reproduce the independent Gaussian base at the start.
    z = torch.stack((model.q0.loc, model.q0.loc+model.q0.raw_log_scale.exp()))
    xi, ld = model.flow(z, return_logdet=True)
    if not torch.equal(xi, z) or ld.count_nonzero().item():
        raise AssertionError("Initial IAF is not the identity")
    return (model.q0.loc[v] != base.q0.loc[v]).sum().item()


def clock(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def clone_start(base, score, cfg):
    device = base.X.device
    start = clock(device)
    model = deepcopy(base)
    copied = clock(device)
    init = transfer(model, score, cfg["mapping"])
    end = clock(device)
    init.update(changed=check_start(base, model, init["target"]),
                copy_s=copied-start, transfer_s=end-copied,
                init_hash=fingerprint(*(p.detach().cpu().numpy() for p in model.parameters())))
    return model, init


@torch.no_grad()
def readout(model, X_test, cfg):
    xi, logq = diagnostic_draws(model, cfg)
    if not torch.isfinite(xi).all() or not torch.isfinite(logq).all():
        raise FloatingPointError("Nonfinite posterior")
    decoder = model.decoder
    e = decoder.events(xi)
    paths = decoder.paths(xi)
    pred = decoder(X_test, xi).mean(0)
    ll = model.log_likelihood(xi)
    kl = logq-model.log_prior(xi)
    return dict(pred=pred.cpu().numpy(), group_pip=e["active"].float().mean(0).cpu().numpy(),
                group_gate=e["gate"].mean(0).cpu().numpy(), no_path=(paths == 0).float().mean().item(),
                path_density=paths.mean().item(), ll=ll.mean().item(), kl=kl.mean().item(),
                elbo=(ll-kl).mean().item()), xi


def assess(data, raw, exact_pip=None):
    test = data["test"]
    signal = data["signal"][test].astype(float)
    pred = raw["pred"].astype(float)
    if not np.isfinite(pred).all():
        raise FloatingPointError("Nonfinite predictions")
    p = data["X"].shape[1]
    truth = np.isin(np.arange(p), data["active"])
    pip = raw["group_pip"][:p] if exact_pip is None else exact_pip
    metrics = selection(pip, truth)
    del metrics["selected"]
    sse, sst = np.sum((signal-pred)**2), np.sum((signal-signal.mean())**2)
    score = recovery(signal, pred)
    if sst <= len(test)*1e-12:
        score["r2"] = np.nan if sst == 0 else 1-sse/sst
    return dict(**raw, **metrics, **score, pip=pip, sse=sse, sst=sst,
                y_mse=np.mean((data["y"][test].astype(float)-pred)**2),
                pred_sd=pred.std(), exact=np.array_equal(pip > .5, truth),
                empty=not (pip > .5).any(), full=(pip > .5).all())


def flow_graph(model, budget):
    if budget["graphs"]:
        base = model.X.new_zeros(budget["train_draws"], model.layout.dim, requires_grad=True)
        return torch.cuda.make_graphed_callables(_FlowForward(model.flow), (base,))


def updates(model, opt, budget, transform, count):
    if budget["warmup"] != 0:
        raise ValueError("This experiment never forces gates open")
    trace = model.X.new_empty(count, 2)
    for i in range(count):
        opt.zero_grad(set_to_none=True)
        xi, logq = model.sample_posterior(budget["train_draws"], transform)
        obj = (model.log_likelihood(xi) + model.log_prior(xi) - logq).mean()
        (-obj).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), budget["grad_clip"])
        opt.step()
        trace[i, 0], trace[i, 1] = obj.detach(), norm.detach()
    return trace


def train(model, data, cfg):
    device, budget = model.X.device, cfg["train"]
    X_test = torch.as_tensor(data["X"][data["test"]], device=device)
    if cfg["checkpoints"][-1] != budget["epochs"] or cfg["checkpoints"][0] != 0:
        raise ValueError("The final update must be the primary readout")
    model.train()
    exact = opening(model)[0]
    start = clock(device)
    opt = torch.optim.Adam(model.parameters(), lr=budget["lr"])
    transform = flow_graph(model, budget)
    torch.manual_seed(cfg["train_seed"])
    capture_s = clock(device)-start
    rng = torch.cuda.get_rng_state if model.X.is_cuda else torch.get_rng_state
    start_rng = fingerprint(rng().numpy())
    times, results, traces, cost = [], [], [], []
    prev = 0
    for step in cfg["checkpoints"]:
        if step > prev:
            start = clock(device)
            traces.append(updates(model, opt, budget, transform, step-prev))
            cost.append(clock(device)-start)
        start = clock(device)
        raw, xi = readout(model, X_test, cfg)
        times.append(clock(device)-start)
        results.append(assess(data, raw, exact if step == 0 else None))
        prev = step
    trace = torch.cat(traces).cpu().numpy()
    if not np.isfinite(trace).all():
        raise FloatingPointError("Nonfinite trace")
    record = {k: np.stack([row[k] for row in results]) for k in results[0]}
    record.update(trace=trace, xi=xi.cpu().numpy(), steps=cfg["checkpoints"],
                  capture_s=capture_s, updates_s=sum(cost), train_s=capture_s+sum(cost),
                  diagnostic_s=sum(times[:-1]), readout_s=times[-1], intervals_s=cost,
                  start_rng=start_rng, end_rng=fingerprint(rng().numpy()))
    return record, opt
