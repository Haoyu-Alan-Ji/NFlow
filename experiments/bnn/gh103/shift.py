"""2A is a unit-Jacobian translation of the final Flow output, never of the base."""
import math

import torch

from ..depth_tuning.models import transform
from . import latent
from .gates import HIDDEN_NATURAL


def vector(spec, c, like):
    p = spec.widths[0]
    d = like.new_zeros(spec.dim)
    d[spec.J:spec.J+p] = -2.*float(c)/(p+1)
    d[-2] = 2.*float(c)*p/(p+1)
    return d.detach()


def _translate(flow, args, out):
    if isinstance(out, tuple):
        xi, ld = out
        return xi + flow.translation, ld
    return out + flow.translation


def install(net, c):
    if hasattr(net.flow, "translation") or hasattr(net.decoder, "offset"):
        raise ValueError("Interventions are exclusive")
    d = vector(net.layout, c, net.q0.loc)
    net.flow.register_buffer("translation", d)
    net.flow.register_forward_hook(_translate)
    return d


def _z(net, xi):
    j, p = net.layout.J, net.layout.widths[0]
    return torch.cat((xi[:, j:j+p], xi[:, -2:-1]), 1).double()


def _common(z):
    return z[:, :-1].mean(1)-z[:, -1]


def _se(z):
    return float(z.std()/math.sqrt(len(z)))


@torch.no_grad()
def intervene(net, run_seed):
    seeds = latent.extra_seeds(run_seed)
    values = torch.cat([_common(_z(net, transform(net, e)[0]))
                        for e in latent.normals(net, seeds["estimate"], latent.ESTIMATE)])
    c, se = float(values.mean()), _se(values)
    if not math.isfinite(c+se):
        raise FloatingPointError("nonfinite_translation_estimate")

    # Separate validation stream, regenerated identically after installation.
    # Keep only the translated subvector, logq and a small forced-prediction panel.
    before, logq, predictions = [], [], []
    x = net.X[:16]
    for eps in latent.normals(net, seeds["check"], latent.CHECK):
        xi, q = transform(net, eps)
        before.append(_z(net, xi))
        logq.append(q)
        predictions.append(net.decoder(x, xi, policy=HIDDEN_NATURAL))
    d = install(net, c)
    after = []
    forced_error = 0.
    for i, eps in enumerate(latent.normals(net, seeds["check"], latent.CHECK)):
        xi, q = transform(net, eps)
        after.append(_z(net, xi))
        if not torch.equal(q, logq[i]):
            raise ValueError("Changed variational density under translation")
        pred = net.decoder(x, xi, policy=HIDDEN_NATURAL)
        forced_error = max(forced_error, float((pred-predictions[i]).abs().max()))
    z, post = torch.cat(before), torch.cat(after)
    local = lambda a: a[:, :-1] - a[:, :-1].mean(1, keepdim=True)
    u, v = z-z.mean(0), post-post.mean(0)
    local_error = float((local(z)-local(post)).abs().max())
    centered_error = float((u-v).abs().max())
    covariance_error = float((u.T@u-v.T@v).abs().max()/(len(z)-1))
    if forced_error or max(local_error, centered_error, covariance_error) > 5.e-6:
        raise ValueError("Translation changed a forced prediction or centered variation")
    a, b = _common(z), _common(post)
    # Independent N(0,1) prior, unchanged coordinates cancel analytically.
    prior = -.5*(post.square()-z.square()).sum(1)
    dv, dtau = float(d[net.layout.J]), float(d[-2])
    return dict(c_hat=c, c_se=se, seed=seeds["estimate"], draws=len(values), block=latent.BLOCK,
                dv=dv, dtau=dtau, shift_c=dv-dtau, near_zero=abs(c) <= 2*se,
                check_seed=seeds["check"], check_draws=len(z), forced_rows=len(x),
                before_c=float(a.mean()), after_c=float(b.mean()), before_se=_se(a), after_se=_se(b),
                flip_residual=float((a+b).mean()), flip_se=math.hypot(_se(a+b), 2*se),
                local_error=local_error, centered_error=centered_error, covariance_error=covariance_error,
                forced_error=forced_error, prior_delta=float(prior.mean()), prior_se=_se(prior))
