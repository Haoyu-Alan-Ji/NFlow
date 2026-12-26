"""Scalar readout of joint DSS-LVR draws. No predictive arrays are written to disk."""
import math

import numpy as np
import torch

from ..msi_bnn import evaluation
from ..msi_bnn.engine import transform


def structure(active, widths):
    """PIP-selected topology and joint-draw topology both exclude intercepts.

    For pure source-node groups, a hidden-to-hidden edge needs both endpoints.
    A source being open is not sufficient to prove dependence of f on that source.
    """
    active = np.asarray(active, dtype=bool)
    dims = np.asarray(widths[:-1], dtype=np.int64)
    if (widths[-1] != 1 or len(dims) not in (3, 4) or dims[0] < 10
            or active.ndim != 2 or not len(active) or active.shape[1] != sum(dims)):
        raise ValueError("Expected one active event per source node")
    groups = np.split(active, dims.cumsum()[:-1], axis=1)
    counts = np.stack([g.sum(axis=1) for g in groups], axis=1)
    selected = [g.mean(axis=0) > .5 for g in groups]
    chosen = np.array([g.sum() for g in selected], dtype=np.int64)
    p, k = int(dims[0]), int(chosen[0])
    tp = int(selected[0][:10].sum())
    fp = k - tp

    def edges(n):
        return (n[..., :-1] * n[..., 1:]).sum(axis=-1) + n[..., -1]

    full = int(edges(dims))
    paths = (counts / dims).prod(axis=1)
    info = dict(tp=tp, fp=fp, tn=p-10-fp, fn=10-tp, tpr=tp/10, fpr=fp/(p-10),
                fdp=fp/max(1, k), n_selected=k, all_selected=k == p, empty=k == 0,
                exact=tp == 10 and fp == 0, first4_recall=float(selected[0][:4].mean()),
                last6_recall=float(selected[0][4:10].mean()), x_open=float(counts[:, 0].mean()),
                x_rate=float(counts[:, 0].mean()/p), hidden_open=float(counts[:, 1:].sum(1).mean()),
                hidden_selected=int(chosen[1:].sum()), hidden_rate=float(counts[:, 1:].sum(1).mean()/dims[1:].sum()),
                dparam=float(edges(chosen)/full), network_density=float(edges(counts).mean()/full),
                path_density=float(paths.mean()), no_path=float((paths == 0).mean()))
    for j in (1, 2, 3):
        info[f"h{j}"] = float(counts[:, j].mean()) if j < len(dims) else None
        info[f"h{j}_selected"] = int(chosen[j]) if j < len(dims) else None
        info[f"h{j}_rate"] = float(counts[:, j].mean()/dims[j]) if j < len(dims) else None
        info[f"h{j}_selected_rate"] = float(chosen[j]/dims[j]) if j < len(dims) else None
    return info


def scale_stats(values):
    # numpy.quantile is not limited by CUDA's 2^24 element exact-index bound.
    q05, q50, q95 = np.quantile(values, [.05, .5, .95])
    return dict(log_scale_q05=float(q05), log_scale_q50=float(q50), log_scale_q95=float(q95),
                final_bound_fraction=float(np.mean(np.abs(values) >= .95*3.)))


@torch.no_grad()
def readout(net, unit, data, chunk, *, final, forced):
    """Evaluate *after* the indicated update, always using natural gates for A/B.

    A dedicated seed is shared across intermediate snapshots. Only the terminal
    snapshot uses the frozen final seed. The ELBO matches the training phase,
    with the natural-gate version also shown at forced-open time points.
    """
    n = 500 if final else 256
    device = net.X.device
    seed = int(unit["final_seed"]) + (0 if final else 2**40 + 17_988_431)
    rng = torch.Generator(device=device).manual_seed(seed)
    eps = torch.randn(n, net.layout.dim, device=device, dtype=torch.float32, generator=rng)
    draws, scales, likelihood, natural, kl = [], [], [], [], []
    for e in eps.split(chunk):
        xi, logq, a = transform(net, e)
        draws.append(xi)
        scales.append(a.flatten().cpu().numpy())
        kl.append((logq - net.log_prior(xi)).double())
        natural.append(net.log_likelihood(xi).double())
        likelihood.append(net.log_likelihood(xi, force_all_on=True).double() if forced else natural[-1])
    xi = torch.cat(draws)
    scales = np.concatenate(scales)
    ll, ll_nat, k = [float(torch.cat(v).mean()) for v in (likelihood, natural, kl)]
    if (not torch.isfinite(xi).all() or not np.isfinite(scales).all()
            or not all(math.isfinite(v) for v in (ll, ll_nat, k))):
        return dict(nonfinite=True, success=False, reason="nonfinite_posterior_or_elbo",
                    draws=n, forced=forced)
    info = structure(net.decoder.events(xi)["active"].cpu().numpy(), net.layout.widths)
    info.update(elbo=ll-k, loglik=ll, kl=k, natural_elbo=ll_nat-k, natural_loglik=ll_nat,
                draws=n, forced=forced, **scale_stats(scales))

    def predict(x):
        features = torch.as_tensor(x, device=device, dtype=net.X.dtype)
        p = torch.cat([net.decoder(features, draw) for draw in xi.split(min(chunk, 50))])
        return p.mean(0).cpu().numpy()

    a = predict(data["ax"])
    info.update(evaluation.judge(a, data["ay"], data["y"]))
    baseline = info["a_baseline"]
    if not math.isfinite(baseline) or baseline <= 0:
        raise ValueError("Invalid A baseline")
    info["a_mean"] = float(a.mean(dtype=np.float64)) if not info["nonfinite"] else None
    info["q_a"] = 1-info["a_sse"]/baseline if not info["nonfinite"] else None
    if final:
        b = predict(data["bx"])
        info.update(evaluation.test_b(b, data["bf"]))
        info["b_mean"] = float(b.mean(dtype=np.float64)) if not info["b_error"] else None
        info["b_sd"] = float(b.std(dtype=np.float64)) if not info["b_error"] else None
    return info
