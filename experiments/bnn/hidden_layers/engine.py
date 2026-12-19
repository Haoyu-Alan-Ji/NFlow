"""NFlow hidden-layer study. The unmodified small_n fit supplies the paired data and seeds."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import torch
import numpy as np

from Python.bnn.model import BNN, Layout
from ..fit import ROOT, fingerprint
from ..run import read, save
from ..small_n import design, engine as small
from . import starts
from .interventions import Intervention, forward, latent
from .measure import measure

OLD = ROOT / "data/bnn/small_n/A2"
DATA = ROOT / "data/bnn/hidden_layers"
RESULTS = ROOT / "results/bnn/hidden_layers"
FIGURES = ROOT / "figures/bnn/hidden_layers"
SHAPES = ("linear", "square", "sine", "product", "sin_product")
SEEDS = (811, 812, 813)
FORKS = ("Open1", "Open2", "Open12", "Hold40", "Cap40")
BRANCHES = ("D", "P90", "P99", "M50", "P95A", "P95B", "Layer", "Node", "SmallW", *FORKS, "N2000")
STEPS = (0, 20, 40, 50, 60, 70, 80, 90, 100, 120, 121, 150, 200, 300, 500, 1000)
DENSE = sorted(set(STEPS) | set(range(0, 151, 5)))
ABLATE = (20, 40, 50, 60, 80, 100, 120, 200, 1000)
GRAD = ABLATE[:-2]
TRACE = ("step", "elbo", "norm", "ll", "kl", "connected", "natural_connected", "c1", "c2", "c3")
clock = small.clock


def version():
    runtime = small.runtime("cuda")
    for name in ("engine", "measure", "interventions", "starts", "run"):
        f = Path(__file__).parent/(name+".py")
        runtime["source_sha256"][f.relative_to(ROOT).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    return runtime


def old_case(shape, seed):
    path = OLD/shape/str(seed)
    data = read(path/"data.npz")
    for k, v in design.generate("A2", shape, seed).items():
        np.testing.assert_array_equal(v, data[k])
    old = read(path/"Default/fit.npz")
    cfg = json.loads(old["config"])
    assert cfg["train_hash"] == fingerprint(data["X"][data["train"]], data["y"][data["train"]])
    return data, old, cfg


def save_data(path, data):
    if not path.exists():
        save(path, **data)
    stored = read(path)
    for k, v in data.items():
        np.testing.assert_array_equal(v, stored[k])


def configuration(cfg, runtime, branch, data):
    seed = cfg["seed"]
    spec = {k: cfg[k] for k in ("shape", "seed", "model", "optimizer", "train", "train_seed",
                               "diagnostic_seed", "fit_seed", "jitter_seed", "slab", "prior", "dgp")}
    spec.update(branch=branch, runtime=runtime, train_hash=fingerprint(data["X"][data["train"]],
                data["y"][data["train"]]), common_dim=Layout(**cfg["layout"]).dim,
                cap_seed=seed+730000, extra_train_seed=seed+740000, extra_diag_seed=seed+750000,
                gate="Smooth Step width 1, outgoing", intervention_updates=[41, 120],
                cap_reference_size=128, source="small_n/A2/Default", role_order=cfg["roles"],
                input_threshold=1, checkpoints=[40, 120, 1000], readouts=DENSE if branch=="D" else STEPS,
                diagnostic_rows=100, paired_draws=500, timing="synchronized seconds, IO excluded")
    if branch == "N2000":
        spec["dgp"] = dict(cfg["dgp"], n=2025, n_train=2000, extra_x_seed=seed+710000,
                           extra_noise_seed=seed+720000)
    return spec


def source_noise(model, n, shared_dim, main=None, extra=None):
    """Keep U, V and both old threshold coordinates paired, append independent normals."""
    kwargs = dict(device=model.X.device, dtype=model.X.dtype)
    eps = torch.randn(n, shared_dim, generator=main, **kwargs)
    if model.layout.dim != shared_dim:
        more = torch.randn(n, model.layout.dim-shared_dim, generator=extra, **kwargs)
        eps = torch.cat((eps, more), 1)
    return eps


def generator(model, seed):
    return torch.Generator(device=model.X.device).manual_seed(seed)


def eval_noise(model, cfg):
    return source_noise(model, 500, cfg["common_dim"], generator(model, cfg["diagnostic_seed"]),
                        generator(model, cfg["extra_diag_seed"]))


def sample(model, eps, graph=None):
    base = model.q0
    z = base.loc[None, :] + torch.exp(base.raw_log_scale.clamp(-5., 2.))[None, :] * eps
    xi, ld = model.flow(z, return_logdet=True) if graph is None else graph(z)
    return xi, base.log_prob(z) - ld


def save_state(path, model, opt, extra, step, config):
    state = np.random.get_state()
    payload = dict(layout=asdict(model.layout), options=model.options, state=model.state_dict(),
                   custom_slab=False, optimizer=opt.state_dict(), step=step, config=config,
                   cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), extra=extra.get_state(),
                   python_rng=random.getstate(), numpy_rng=(state[0], state[1].tolist(), *state[2:]))
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def restore(path, model, opt, extra, step):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["step"] == step and payload["options"] == model.options
    assert Layout(**payload["layout"]) == model.layout
    model.load_state_dict(payload["state"])
    opt.load_state_dict(payload["optimizer"])
    assert all(st["step"].item() == step for st in opt.state.values())
    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    torch.set_rng_state(payload["cpu"])
    torch.cuda.set_rng_state(payload["cuda"])
    extra.set_state(payload["extra"])
    return payload["config"]


def count(active):
    return torch.stack([a.any(1) for a in active.split(20, dim=1)]).all(0).sum()


def update(model, opt, graph, cfg, extra, step, intervention=None):
    b = cfg["train"]
    opt.zero_grad(set_to_none=True)
    eps = source_noise(model, b["train_draws"], cfg["common_dim"], extra=extra)
    xi, q = sample(model, eps, graph)
    natural = model.decoder.events(xi.detach())["active"]
    if intervention is None:
        active, c = natural, xi.new_ones(3)
        ll = model.log_likelihood(xi)
    else:
        xi, q, gate, active, c = intervention.apply(model, eps, xi, q)
        pred = forward(model, model.X, xi, gate)
        ll = -.5*((model.y[None, :]-pred).square().sum(1)/model.sigma2 +
                  model.y.numel()*torch.log(2*torch.pi*model.sigma2))
    prior = model.log_prior(xi)
    obj = (ll + prior - q).mean()
    (-obj).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), b["grad_clip"])
    opt.step()
    with torch.no_grad():
        n = count(natural)
        k = n if active is natural else count(active)
        return torch.stack((obj.new_tensor(step), obj.detach(), norm.detach(), ll.mean(),
                            (q-prior).mean(), k, n, *c.unbind())).detach()


def as_array(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def gradients(model, eps):
    """Maximization direction on the same independent draws. Never write parameter.grad."""
    xi, q = sample(model, eps)
    vals = (model.log_likelihood(xi).mean(), (model.log_prior(xi)-q).mean())
    result = {}
    for name, val in zip(("ll", "negkl"), vals):
        g = torch.autograd.grad(val, model.q0.loc, retain_graph=name=="ll")[0]
        result[name+"_v"] = as_array(g[model.layout.J+20:model.layout.J+60])
        result[name+"_tau"] = g[-1].item()
    return result


@torch.no_grad()
def diagnostic(model, data, cfg, eps, step, intervention=None, ablate=False):
    xi, q = sample(model, eps)
    ref = None
    if intervention is None:
        ev = model.decoder.events(xi)
        gate, active, c = ev["gate"], ev["active"], xi.new_ones(3)
        ll = model.log_likelihood(xi)
    else:
        xi, q, gate, active, c = intervention.apply(model, eps, xi, q)
        if cfg["branch"] == "Hold40":
            ref = latent(intervention.reference_model, eps)
        train_pred = forward(model, model.X, xi, gate)
        ll = -.5*((model.y[None, :]-train_pred).square().sum(1)/model.sigma2 +
                  model.y.numel()*torch.log(2*torch.pi*model.sigma2))
    kl = q-model.log_prior(xi)
    test = torch.as_tensor(data["X"][data["test"]], device=model.X.device)
    pred = (model.decoder(test, xi) if intervention is None else forward(model, test, xi, gate))
    signal = torch.as_tensor(data["signal"][data["train"][:100]], device=model.X.device)
    metrics = measure(model, xi, model.X[:100], model.y[:100], signal, gate=gate, active=active,
                      ablate=ablate, gate_xi=ref)
    raw = dict(pred=as_array(pred.mean(0)), group_pip=as_array(active.float().mean(0)),
               group_gate=as_array(gate.mean(0)), ll=ll.mean().item(), ll_row=ll.mean().item()/len(model.y),
               kl=kl.mean().item(), elbo=(ll-kl).mean().item(), c=as_array(c))
    exact = small.opening(model)[0] if step==0 else None
    row = small.assess(data, raw, exact)
    row.update({k: as_array(v) for k,v in metrics.items()})
    row.update(step=step, applied=intervention is not None)
    if not all(np.isfinite(row[k]).all() for k in ("elbo", "group_pip", "group_gate", "pred", "R")):
        raise FloatingPointError(f"nonfinite readout at {step}")
    return row, xi
