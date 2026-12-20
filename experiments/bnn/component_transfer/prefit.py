"""Temporary multi-output heads optimized under the initial joint law only."""
import numpy as np
import torch

from . import base as c, network
from ..poly_transfer import starts
from ..hidden_layers.engine import as_array


def moments(features, target, protected, variance):
    """All moments normalized by S*M. Never form the S*M*K residual array."""
    count = features.shape[0] * features.shape[1]
    h = features[..., :protected].double()
    h = torch.cat((h, torch.ones_like(h[..., :1])), -1)
    flat = h.reshape(count, -1)
    gram = flat.T @ flat / count
    mean = h.mean(0)
    rhs = torch.cat([mean.T @ col for col in target.split(256, dim=1)], 1) / len(target)
    energy = target.square().sum() / len(target)
    total_energy = target.sum(1).square().mean()
    v = (features.double().square().mean((0, 1)) @ variance[:-1]) + variance[-1]
    return gram, rhs, energy, total_energy, v


def solve(gram, rhs, ridge=.001):
    penalty = gram.new_ones(len(gram))
    penalty[-1] = 0
    chol = torch.linalg.cholesky(gram + torch.diag(penalty * ridge))
    return torch.cat([torch.cholesky_solve(b, chol) for b in rhs.split(256, dim=1)], 1)


def errors(stats, a):
    g, b, e, t, v = stats
    residual = g @ a - 2*b
    return (a*residual).sum()+e, a.sum(1) @ residual.sum(1)+t, v


def objective(stats, multi, ridge=.001, eta=1.):
    # Envelope theorem: at this solution both the individual and summed
    # normal equations vanish, including both corresponding penalties.
    with torch.no_grad():
        a = solve(*stats[:2], ridge)
    component, total, v = errors(stats, a)
    head = component + ridge*a[:-1].square().sum()
    if multi:
        return head + eta*(total + ridge*a[:-1].sum(1).square().sum()+v)
    return head + v  # target is already the single sum


def eligible(layout):
    w1, b1 = layout.blocks[0]
    w2, b2 = layout.blocks[1]
    width = layout.widths[1]
    p = 3*width//4
    return (w1, b1, slice(w2.start, w2.start+p*width), slice(b2.start,b2.start+p))


def output_variance(model):
    scale2 = (2*model.q0.raw_log_scale.detach().clamp(-5., 2.).double()).exp()
    w, b = model.layout.blocks[-1]
    return torch.cat((scale2[w], scale2[b]))


def uniform(seed, n, device):
    return torch.as_tensor(np.random.default_rng(seed).uniform(-2.5,2.5,(n,20)),
                           device=device, dtype=torch.float32)


@torch.no_grad()
def initial(x, y, seed, width, comp, strategy):
    from . import structure
    start = c.clock()
    model = network.m50(x, y, seed, width)
    streams = c.streams(seed)
    noise = starts._fixed_bases(model, streams["bases"])
    pts = uniform(streams["structure"], c.PARAMS["structure"], model.X.device)
    detail = structure.initialize(model, comp, pts, strategy, noise=noise)
    return dict(detail, loc=as_array(model.q0.loc).copy(), structure_s=c.clock()-start)


def labels(comp, x, multi):
    y = comp.values(x)
    return y if multi else y.sum(1, keepdim=True)


@torch.no_grad()
def accumulate(dec, x, xi, protected, target, variance):
    result = None
    for points, y in zip(x.split(256), target.split(256), strict=True):
        m = moments(network.features(dec, points, xi), y, protected, variance)
        if result is None:
            result = [a.new_zeros(a.shape) for a in m]
        for out, a in zip(result, m, strict=True):
            out.add_(a, alpha=len(y)/len(x))
    return tuple(result)


@torch.no_grad()
def merge(loc, layout, heads, intercept):
    """Layout puts the scalar bias first. In the design it is last."""
    out = loc.clone()
    w, b = layout.blocks[-1]
    p = heads.shape[0]-1
    combined = heads.sum(1)
    out[w].zero_()
    out[w][:p].copy_(combined[:-1])
    out[b].fill_(float(combined[-1]) + float(intercept))
    return out


@torch.no_grad()
def validate(model, comp, loc, heads, streams, multi, variance):
    dec = model.decoder
    p = len(heads)-1
    w, b = model.layout.blocks[-1]
    x = uniform(streams["validation"], c.PARAMS["check"], loc.device)
    noise = starts._noise(model, c.PARAMS["validation_draws"], streams["validation_bases"])
    y = labels(comp, x, multi)
    stats = accumulate(dec, x, loc+noise, p, y, variance)
    col, total, v = errors(stats, heads)
    # Match heads and the stored, single-precision output locations draw by draw.
    feature = network.features(dec, x[:32], loc+noise).double()
    temporary = (feature[:, :, :p] @ heads[:-1].sum(1) + heads[-1].sum()
                 + float(comp.intercept))
    merged = feature @ loc[w].double() + loc[b].double()
    torch.testing.assert_close(temporary, merged, atol=2e-5, rtol=2e-5)
    return dict(component_mse=float(col), total_mse=float(total),
                output_variance=float(v), merge_error=float((temporary-merged).abs().max()),
                selection_loss=float((col+total)/max(float(comp.energy.sum()), c.DEV_RULE["floor"]))
                if multi else np.nan)


def prepare(x, y, seed, width, comp, location, multi):
    """Optimize hidden locations, then solve fresh on disjoint auxiliary inputs."""
    t = c.clock()
    s = c.streams(seed)
    model = network.m50(x, y, seed, width)
    initial = model.X.new_tensor(location)
    loc = torch.nn.Parameter(initial.clone())
    mask = torch.zeros_like(initial)
    for block in eligible(model.layout):
        mask[block] = 1
    opt = torch.optim.Adam([loc], lr=c.PARAMS["lr"])
    noise = starts._fixed_bases(model, s["bases"])
    variance = output_variance(model)
    batches = uniform(s["batches"], 100*256, loc.device).reshape(100,256,20)
    losses = loc.new_empty(100, dtype=torch.double)
    p = 3*width//4
    for i, points in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        f = network.features(model.decoder, points, loc+noise)
        stats = moments(f, labels(comp, points, multi), p, variance)
        loss = objective(stats, multi, c.PARAMS["ridge"], c.PARAMS["eta"])
        loss.backward()
        loc.grad.mul_(mask)
        opt.step()
        losses[i] = loss.detach()
    if not torch.isfinite(losses).all() or not torch.equal(loc[mask==0], initial[mask==0]):
        raise ValueError("Failed or moved a frozen location")
    prefit_s = c.clock()-t
    with torch.no_grad():
        t = c.clock()
        pts = uniform(s["final_solve"], c.PARAMS["solve"], loc.device)
        target = labels(comp, pts, multi)
        g, rhs, *_ = accumulate(model.decoder, pts, loc+noise, p, target, variance)
        a = solve(g, rhs, c.PARAMS["ridge"])
        final = merge(loc, model.layout, a, comp.intercept)
        solve_s = c.clock()-t
        t = c.clock()
        torch.testing.assert_close(a.sum(1), solve(g, rhs.sum(1, keepdim=True)).flatten(),
                                   atol=1e-9, rtol=1e-9)
        detail = validate(model, comp, final, a, s, multi, variance)
        return dict(detail, loc=as_array(final), initial=location, heads=as_array(a),
                    losses=as_array(losses), prefit_s=prefit_s, solve_s=solve_s,
                    condition=float(torch.linalg.cond(g+torch.diag(g.new_tensor([.001]*p+[0.])))),
                    diagnostic_s=c.clock()-t)
