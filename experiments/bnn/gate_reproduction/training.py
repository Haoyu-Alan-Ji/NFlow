"""Use the original training clock and draw stream, branching at the end of update 300."""
import time

import torch

from Python.bnn.train import initialize, _FlowForward
from ..fit import LAYOUT, fingerprint
from . import base as b


def digest(tensors):
    return fingerprint(*(x.detach().cpu().numpy() for x in tensors))


def state_hashes(net, opt, prefix):
    state = opt.state
    return {prefix+"_param_hash": digest(net.parameters()),
            prefix+"_rng_hash": fingerprint(torch.cuda.get_rng_state().numpy()),
            prefix+"_adam_hash": digest(state[p][k] for p in net.parameters()
                                       for k in ("step", "exp_avg", "exp_avg_sq"))}


def check_gate(net, cfg):
    kind, scale = (cfg["model"][k] for k in ("gate_type", "gate_scale"))
    assert net.decoder.gate_type == net.options["gate_type"] == kind
    assert net.decoder.gate_scale == net.options["gate_scale"] == scale
    m = net.X.new_tensor([-1., 0., .25*scale, .5*scale, 1., scale, 1.5*scale])
    probe = net.X.new_zeros(len(m), net.layout.dim)
    probe[:, net.layout.J] = m
    events = net.decoder.events(probe)
    if kind == b.REQU:
        a = m.clamp_min(0.).square()
        g = a/(scale**2+a)
    else:
        g = (m >= scale).float()
        inside = (m > 0.) & (m < scale)
        w = m[inside] / scale
        g[inside] = torch.sigmoid(1./(1.-w)-1./w)
    torch.testing.assert_close(events["gate"][:, 0], g, rtol=1e-6, atol=1e-7)
    assert torch.equal(events["active"][:, 0], m > 0.)


def prepare(x, y, cfg):
    x, y = (torch.as_tensor(v, device="cuda") for v in (x, y))
    net = initialize(x, y, LAYOUT, cfg["fit_seed"], **cfg["model"])
    check_gate(net, cfg)
    init = dict(train_hash=digest([x, y]), init_hash=digest(net.parameters()),
                order_hash=digest([net.flow.orderings]), rng_hash=fingerprint(torch.cuda.get_rng_state().numpy()))
    return net, torch.optim.Adam(net.parameters(), lr=cfg["train"]["lr"]), init


def capture(net, budget):
    base = net.X.new_zeros(budget["train_draws"], net.layout.dim, requires_grad=True)
    return torch.cuda.make_graphed_callables(_FlowForward(net.flow), (base,))


def updates(net, opt, transform, budget, trace, start, end):
    """Same primitives and order as Python.bnn.train.train. The likelihood alone is forced."""
    for i in range(start, end):
        opt.zero_grad(set_to_none=True)
        xi, logq = net.sample_posterior(budget["train_draws"], transform)
        ll = net.log_likelihood(xi, force_all_on=i < budget["warmup"])
        objective = (ll + net.log_prior(xi) - logq).mean()
        (-objective).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), budget["grad_clip"])
        opt.step()
        trace[i].copy_(objective.detach())


def mark():
    torch.cuda.synchronize()
    return time.perf_counter()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def warm(net, opt, cfg, init, path=None):
    budget = cfg["train"]
    trace = net.X.new_empty(budget["epochs"])
    start = mark()
    graph = capture(net, budget)
    updates(net, opt, graph, budget, trace, 0, budget["warmup"])
    secs = mark()-start
    info = state_hashes(net, opt, "warm")
    if path:
        assert cfg["model"]["gate_type"] == b.REQU and not path.exists()
        dump(path, dict(init=init, step=budget["warmup"], state=net.state_dict(), opt=opt.state_dict(),
                        cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), hashes=info,
                        seconds=secs, trace=trace[:budget["warmup"]].cpu(), protocol=b.PROTOCOL))
    return graph, trace, secs, info


def restore(net, opt, cfg, init, path):
    w = torch.load(path, map_location="cpu", weights_only=True)
    assert w["step"] == cfg["train"]["warmup"] == 300 and w["protocol"] == b.PROTOCOL
    assert w["init"] == init
    net.load_state_dict(w["state"])
    check_gate(net, cfg)
    opt.load_state_dict(w["opt"])
    torch.set_rng_state(w["cpu"])
    torch.cuda.set_rng_state(w["cuda"])
    assert all(float(d["step"]) == 300 for d in opt.state.values())
    info = state_hashes(net, opt, "warm")
    assert info == w["hashes"]
    trace = net.X.new_empty(cfg["train"]["epochs"])
    trace[:300].copy_(w["trace"])
    start = mark()
    graph = capture(net, cfg["train"])
    assert torch.equal(torch.cuda.get_rng_state(), w["cuda"])
    return graph, trace, w["seconds"], info, mark()-start


def finish(net, opt, cfg, graph, trace, seconds, info, recapture=0.):
    budget = cfg["train"]
    start = mark()
    updates(net, opt, graph, budget, trace, budget["warmup"], budget["epochs"])
    elapsed = mark()-start
    info.update(state_hashes(net, opt, "final"))
    final_rng = torch.cuda.get_rng_state()
    info.update(train_s=seconds+elapsed, warm_s=seconds, natural_s=elapsed,
                recapture_s=recapture, steps=int(opt.state[next(net.parameters())]["step"].item()))
    assert info["steps"] == 2000
    net.eval()
    with torch.no_grad():
        xi, _ = net.sample_posterior(budget["final_draws"])
    info.update(end_rng_hash=fingerprint(torch.cuda.get_rng_state().numpy()), draws=len(xi))
    return xi, trace.cpu().numpy(), info, final_rng


def reload_final(net, cfg, path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["gate_type"] == cfg["model"]["gate_type"]
    assert saved["gate_scale"] == cfg["model"]["gate_scale"]
    assert saved["step"] == cfg["train"]["epochs"]
    net.load_state_dict(saved["state"])
    check_gate(net, cfg)
    net.eval()
    torch.cuda.set_rng_state(saved["rng"])
    with torch.no_grad():
        return net.sample_posterior(cfg["train"]["final_draws"])[0]
