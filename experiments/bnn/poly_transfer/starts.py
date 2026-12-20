"""Transfer only raw Gaussian locations into a fresh M50 network.

Inputs are training rows and a frozen estimator. Neither the structure search nor
the short function fit can access simulation metadata or evaluation points.
"""
import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc
from types import SimpleNamespace

from ..hidden_layers import starts as original, engine as h
from ..recovery import conditional

NODES, GROUPS, OMP_ROWS, READ_DRAWS = 16, 24, 4096, 256
KNOTS = (.025, .17, .33, .5, .67, .83, .975)
UPDATES, BATCH, BASES, LR = 100, 256, 256, .01
CHECK_ROWS, RIDGE = 2048, 1e-3
STREAMS = ("structure", "readout", "batches", "bases", "check", "check_bases",
           "guide", "guide_check")


def streams(seed):
    return {name: int(seed) + 2_100_000 + i*100_000 for i, name in enumerate(STREAMS)}


def settings(seed, device):
    cfg = h.small.settings("A2", None, int(seed), dict(device=str(device)))
    return {k: cfg[k] for k in ("seed", "runtime", "model", "layout", "fit_seed",
                                "train_seed", "jitter_seed", "diagnostic_seed", "train",
                                "roles", "slab", "optimizer", "prior")}


def m50(x, y, seed, device):
    cfg = settings(seed, device)
    base = h.small.start_model(np.asarray(x, np.float32), np.asarray(y, np.float32), cfg)
    return original.build(base, "M50", cfg)


def auxiliary(teacher, size, rng_seed):
    x = np.random.default_rng(rng_seed).uniform(-2.5, 2.5, (size, 20)).astype(np.float32)
    target = np.asarray(teacher(x), np.float64)
    if target.shape != (size,) or not np.isfinite(target).all():
        raise ValueError("Expected one finite teacher prediction per auxiliary row")
    return x, target


def _directions(energy):
    """Consider the largest nonzero mean-function components, without a PIP cutoff."""
    values = np.asarray(energy, float)
    order = np.argsort(-values.ravel(), kind="stable")[:GROUPS]
    angles = np.pi*np.arange(1, 16)/8
    angles = angles[np.arange(1, 16) % 4 != 0]  # axes are separate 1-D candidates
    eye = np.eye(20)
    dirs = []
    for idx in order:
        j, k = divmod(idx, 20)
        if values[j, k] <= 0:
            break
        if j == k:
            dirs.extend((eye[j], -eye[j]))
        else:
            dirs.extend(np.cos(angles)[:, None]*eye[j] + np.sin(angles)[:, None]*eye[k])
    if not dirs:
        raise ValueError("No nonzero energy in nonconstant teacher")
    return np.asarray(dirs)


def greedy(x, y, energy):
    """Orthogonal least squares on standardized hinge columns.

    At each step compare the residual decrease *after* a joint refit. Track
    orthogonalized lengths to reject duplicates and use a reorthogonalized
    basis to refit the projection stably. The intercept is projected out.
    """
    axes = _directions(energy)
    projections = axes @ np.asarray(x, float).T
    cuts = np.quantile(projections, KNOTS, axis=1).T
    a = np.maximum(projections[:, None, :] - cuts[:, :, None], 0).reshape(-1, len(x))
    a -= a.mean(1, keepdims=True)
    scale = np.linalg.norm(a, axis=1)
    valid = scale > 1.e-9
    a /= np.where(valid, scale, 1.)[:, None]
    residual = y - y.mean()
    initial = residual @ residual
    length2 = valid.astype(float)
    chosen, gains = [], []
    orth = np.empty((NODES, len(x)))
    for i in range(NODES):
        gain = (a @ residual)**2 / np.where(length2 > 1.e-6, length2, np.inf)
        best = int(np.argmax(gain))
        if gain[best] <= 1.e-10 * initial:
            break
        q = a[best].copy()
        for _ in range(2):
            q -= (orth[:i] @ q) @ orth[:i]
        q /= np.linalg.norm(q)
        orth[i] = q
        length2 -= (a @ q)**2
        length2[best] = 0.
        residual -= q * (q @ residual)
        chosen.append(divmod(best, len(KNOTS)))
        gains.append(gain[best]/len(y))
    idx, knot = np.asarray(chosen, int).reshape(-1, 2).T
    return axes[idx], cuts[idx, knot], np.asarray(gains)


@torch.no_grad()
def _noise(model, count, seed):
    """The initial IAF is exactly the identity."""
    eps = h.source_noise(model, count, model.layout.dim, h.generator(model, seed))
    return model.q0.raw_log_scale.clamp(-5., 2.).exp() * eps


@torch.no_grad()
def route_(model, direction, knots):
    """W1 rows receive unit directions, W2 rows pass them through diagonally.

    Positive scale factors compensate part of the initial attenuation. A
    fixed 0.75 knot multiplier allows for the partially open input gate.
    Non-directed rows, every scale and every gate retain their M50 values.
    """
    k = len(direction)
    loc = model.q0.loc
    (w1, b1), (w2, b2), _ = model.layout.blocks
    loc[w1].view(20, 20)[:k].copy_(loc.new_tensor(direction)*1.5)
    loc[b1][:k].copy_(loc.new_tensor(knots)*(-1.5*.75))
    loc[w2].view(20, 20)[:k].zero_().diagonal().fill_(2.)
    loc[b2][:k].zero_()


@torch.no_grad()
def _readout(model, x, y, rng_seed):
    """Regress the teacher on Monte Carlo mean gated features, with free intercept."""
    loc = model.q0.loc
    w, b = model.layout.blocks[-1]
    noise = _noise(model, READ_DRAWS, rng_seed)
    data = loc.new_tensor(x)
    # An alternate X view for the existing conditional.design (same decoder).
    view = SimpleNamespace(X=data, decoder=model.decoder, layout=model.layout, family=model.family)
    h_bar = data.new_zeros((len(x), 20))
    offset = data.new_zeros(len(x))
    for z in noise.split(32):
        mat = conditional.design(view, loc + z)[:, :, :-1]
        h_bar.add_(mat.sum(0))
        offset.add_(((mat @ z[:, w, None]).squeeze(2) + z[:, b]).sum(0))
    h_bar = h.as_array(h_bar).astype(float)/len(noise)
    target = y - h.as_array(offset).astype(float)/len(noise)
    a = h_bar - h_bar.mean(0)
    coeff = np.linalg.solve(a.T @ a + RIDGE * len(y)*np.eye(20), a.T @ (target-target.mean()))
    loc[w].copy_(loc.new_tensor(coeff))
    loc[b].fill_(float(target.mean()-h_bar.mean(0) @ coeff))


@torch.no_grad()
def _fixed_bases(model, seed):
    """One independent scramble, assigning the first two columns to thresholds."""
    u = qmc.Sobol(model.layout.dim, scramble=True, seed=seed).random_base2(8)
    if len(u) != BASES:
        raise ValueError("Unexpected draw count")
    eps = ndtri(np.clip(u[:, ::-1], 1.e-12, 1.-1.e-12))
    scale = model.q0.raw_log_scale.clamp(-5., 2.).exp()
    return scale * scale.new_tensor(eps)


def _function(model, start, teacher, seeds):
    """Only slab means move. The loss squares the error AFTER averaging draws."""
    x, y = auxiliary(teacher, UPDATES*BATCH, seeds["batches"])
    q, j = model.q0, model.layout.J
    slab = torch.nn.Parameter(q.loc.new_tensor(start[:j]))
    other = q.loc[j:].detach()
    opt = torch.optim.Adam([slab], lr=LR)
    noise = _fixed_bases(model, seeds["bases"])
    gate = model.decoder.events(q.loc.detach()+noise)["gate"]
    x = slab.new_tensor(x).view(UPDATES, BATCH, 20)
    y = slab.new_tensor(y).view(UPDATES, BATCH)
    losses = slab.new_empty(UPDATES)
    for i in range(UPDATES):
        opt.zero_grad(set_to_none=True)
        xi = torch.cat((slab, other)) + noise
        loss = (h.forward(model, x[i], xi, gate).mean(0)-y[i]).square().mean()
        loss.backward()
        opt.step()
        losses[i] = loss.detach()
    return h.as_array(torch.cat((slab, other))), h.as_array(losses)


@torch.no_grad()
def _check(model, teacher, seeds, out, keys):
    x, y = auxiliary(teacher, CHECK_ROWS, seeds["check"])
    out.update(check_x=x, check_y=y)
    noise = _noise(model, 500, seeds["check_bases"])
    for key in keys:
        xi = noise + noise.new_tensor(out[key])
        draws = model.decoder(noise.new_tensor(x), xi)
        mu = h.as_array(draws.mean(0))
        out[key+"_pred"] = mu
        out[key+"_mse"] = float(np.mean((mu-y)**2))
        out[key+"_draw_mse"] = float((draws.double()-draws.new_tensor(y, dtype=torch.float64))
                                      .square().mean().item())
        if not np.isfinite(out[key+"_draw_mse"]):
            raise FloatingPointError("Nonfinite transfer: "+key)


def prepare(x, y, seed, teacher, ablate=False, device="cuda"):
    """Return location snapshots only. Checks never change the selected start."""
    clock = lambda: h.clock(device)
    begin = clock()
    seeds = streams(seed)
    model = m50(x, y, seed, device)
    loc = model.q0.loc
    b0 = h.as_array(loc).copy()
    out = dict(B0=b0, fallback=bool(teacher.constant), nodes=0, B2_s=0., B3_s=0.,
               structure_s=0., setup_s=clock()-begin)
    if not out["fallback"]:
        t = clock()
        xx, yy = auxiliary(teacher, OMP_ROWS, seeds["structure"])
        vec, knot, gain = greedy(xx, yy, teacher.energy)
        route_(model, vec, knot)
        _readout(model, xx, yy, seeds["readout"])
        out.update(nodes=len(knot), direction=vec, knot=knot, gain=gain, B1=h.as_array(loc).copy())
        out["structure_s"] = clock()-t
        for key, source in (("B3", "B1"), ("B2", "B0")):
            if key == "B2" and not ablate:
                continue
            t = clock()
            out[key], out[key+"_loss"] = _function(model, out[source], teacher, seeds)
            out[key+"_s"] = clock()-t
    keys = ("B0", "B1", "B3") + (("B2",) if ablate else ())
    for key in keys:
        out.setdefault(key, b0.copy())
        np.testing.assert_array_equal(out[key][model.layout.J:], b0[model.layout.J:])
    t = clock()
    _check(model, teacher, seeds, out, keys)
    out["check_s"] = clock()-t
    return out
