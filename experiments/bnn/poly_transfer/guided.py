"""Auxiliary conditional objectives, with the original CP recovered at lambda=0."""
from types import SimpleNamespace

import torch

from ..recovery import conditional
from .starts import auxiliary, streams, BATCH

MODES = ("natural", "cp", "train", "function")


def schedule(mode, step):
    if mode not in MODES or step < 0:
        raise ValueError((mode, step))
    t = 1. if mode == "natural" else conditional.progress(step)
    lam = min(1., max(0., (40-step)/20)) if mode in ("train", "function") else 0.
    return t, lam


def labels(model, teacher, mode, seed):
    """Precompute exactly 39 batches. Auxiliary draws do not touch the training RNG."""
    if mode == "train":
        g = model.X.new_tensor(teacher(model.X.cpu().numpy()))
        return [(None, g)]*39, (None, g)
    if mode != "function":
        raise ValueError(mode)
    rng = streams(seed)
    x, y = auxiliary(teacher, 39*BATCH, rng["guide"])
    xs, ys = (model.X.new_tensor(a).split(BATCH) for a in (x, y))
    check = auxiliary(teacher, BATCH, rng["guide_check"])
    return list(zip(xs, ys)), tuple(model.X.new_tensor(a) for a in check)


def _conditional(model, xi, logq, t, precision, rhs):
    """Double precision triangular solves for m + R^-1 u and the joint density."""
    r, info = torch.linalg.cholesky_ex(precision, upper=True)
    r = r.masked_fill((info != 0)[:, None, None], float("nan"))
    center = torch.linalg.solve_triangular(r.transpose(1, 2), rhs, upper=False)
    w, b = model.layout.blocks[-1]
    raw = torch.cat((xi[:, w], xi[:, b]), dim=1).double().unsqueeze(-1)
    v = (1.-t)*torch.linalg.solve_triangular(r, center+raw, upper=True) + t*raw
    diag = r.diagonal(dim1=-2, dim2=-1)
    logdet = (t + (1.-t)/diag).log().sum(1)
    out = xi.clone()
    out[:, w] = v[:, :-1, 0].to(xi.dtype)
    out[:, b] = v[:, -1:, 0].to(xi.dtype)
    return out, logq-logdet.to(logq.dtype)


def terms(model, xi, logq, t, lam=0., aux=None):
    """Return latent, joint log density and observation term per draw.

    A scalar zero calls the exact original CP path (including its Gaussian
    constant). Graph replay with tensor lambda is used only for updates 1..39,
    when the objective is auxiliary and the common constant is omitted.
    """
    if not torch.is_tensor(lam) and lam == 0.:
        value, density = conditional.transform(model, xi, logq, t)
        return value, density, model.log_likelihood(value)
    x, g = aux
    n, y = len(model.y), model.y
    # H and H_tilde are formed together for each joint Z. Reuse this matrix
    # for the conditional solve AND the prediction, without another gate.
    if x is None:
        design = conditional.design(model, xi)
        weights = model.y.new_ones(n)
        target = (1.-lam)*y + lam*g
    else:
        view = SimpleNamespace(X=torch.cat((model.X, x)), decoder=model.decoder,
                               layout=model.layout, family=model.family)
        design = conditional.design(view, xi)
        weights = torch.cat((torch.ones_like(y)*(1.-lam), torch.ones_like(g)*(lam*n/len(g))))
        target = torch.cat((y, g))
    a = design.double()
    wt = a.transpose(1, 2) * (weights.double()/model.sigma2.double())
    eye = torch.eye(a.size(-1), device=a.device, dtype=a.dtype)
    precision = eye + wt @ a
    rhs = wt @ target.double().view(-1, 1)
    value, density = _conditional(model, xi, logq, t, precision, rhs)
    w, b = model.layout.blocks[-1]
    pred = torch.bmm(design[:, :, :-1], value[:, w, None]).squeeze(-1) + value[:, b]
    loss = ((pred-target).square()*weights).sum(1)/(2*model.sigma2)
    return value, density, -loss
