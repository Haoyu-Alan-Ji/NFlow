"""Read-only, common-draw probes on the complete training and noisy A sets."""
import math

import numpy as np
import torch

from .models import DenseBNN, noise, transform


CHECKPOINTS = (0, 50, 100, 200, 225, 226, 250, 300, 500, 750, 1000, 1500, 1750, 2000)
PROBE_DRAWS = 64
SATURATION = 2.85


def _parts(net):
    for i, (w, b) in enumerate(net.layout.blocks, 1):
        yield f"w{i}", w
        yield f"b{i}", b
    if not isinstance(net, DenseBNN):
        for name in ("V", "tau"):
            indices = net.layout.roles()[name]
            yield name.lower(), slice(indices.start, indices.stop)


def _groups(net, tensors):
    loc, scale, *made = tensors
    j = net.layout.J
    w = net.layout.blocks[0][0]
    groups = {"": tensors, "u_": (loc[:j], scale[:j]),
              "w1_loc_": (loc[w],), "w1_logsd_": (scale[w],),
              "other_u_": (loc[:w.start], loc[w.stop:j], scale[:w.start], scale[w.stop:j]),
              "made_": made}
    if not isinstance(net, DenseBNN):
        groups.update(v_=(loc[j:-2], scale[j:-2]), tau_=(loc[-2:], scale[-2:]))
    return groups


def _sumsq(tensors):
    # Accumulate small and large parameter blocks without concatenating the MADE matrices.
    return torch.stack([torch.linalg.vector_norm(x, dtype=torch.float64).square()
                        for x in tensors]).sum()


def _ratio(numerator, denominator):
    return torch.where(denominator > 0, numerator/denominator, math.nan)


@torch.no_grad()
def before_step(net):
    """Actual training gradient before clipping, and parameters immediately before Adam."""
    params = tuple(net.parameters())
    norms = {k+"grad_pre": _sumsq(v).sqrt() for k, v in
             _groups(net, tuple(p.grad for p in params)).items()}
    for key, sl in _parts(net):
        norms[key+"_logsd_grad_rms"] = _rms(net.q0.raw_log_scale.grad[sl])
    return tuple(p.clone() for p in params), norms


@torch.no_grad()
def after_step(net, before, norms):
    """Use the real parameter differences, including the optimizer's moment history."""
    post = _groups(net, tuple(net.parameters()))
    for key, prev in _groups(net, before).items():
        change = _sumsq(a-b for a, b in zip(post[key], prev, strict=True))
        norms[key+"update_rms"] = (change/sum(p.numel() for p in prev)).sqrt()
        norms[key+"relative_update"] = _ratio(change.sqrt(), _sumsq(prev).sqrt())
    return norms


def _gradient_check(out, net, xi, logq, forced):
    """Use autograd.grad, never .backward() or the optimizer, for the three probes."""
    kwargs = {} if isinstance(net, DenseBNN) else dict(force_all_on=forced)
    ll = net.log_likelihood(xi, **kwargs)
    prior = net.log_prior(xi)
    loss = -ll.mean()
    kl = (logq-prior).mean()
    elbo = (ll+prior-logq).mean()
    n = len(net.y)
    out.update(ell_per_n=-loss.detach()/n, kl_per_n=kl.detach()/n,
               elbo_per_n=elbo.detach()/n, probe_forced=forced)
    params = tuple(net.parameters())
    gl = torch.autograd.grad(loss, params, retain_graph=True)
    gk = torch.autograd.grad(kl, params, retain_graph=True)
    ge = torch.autograd.grad(-elbo, params)
    discrepancy = _sumsq(l+k-e for l, k, e in zip(gl, gk, ge, strict=True))
    out["grad_check_rel"] = _ratio(discrepancy.sqrt(), _sumsq(ge).sqrt())
    del ge
    k_groups = _groups(net, gk)
    for key, g in _groups(net, gl).items():
        k = k_groups[key]
        dim = sum(t.numel() for t in g)
        nl, nk = _sumsq(g).sqrt(), _sumsq(k).sqrt()
        inner = torch.stack([(a*b).sum(dtype=torch.float64)
                             for a, b in zip(g, k, strict=True)]).sum()
        out.update({key+"grad_l_l2": nl, key+"grad_k_l2": nk,
                    key+"grad_l_rms": nl/math.sqrt(dim), key+"grad_k_rms": nk/math.sqrt(dim),
                    key+"grad_k_over_l": _ratio(nk, nl), key+"grad_cos": _ratio(inner, nl*nk)})
    for key, sl in _parts(net):
        out[key+"_probe_logsd_grad_rms"] = _rms(gl[1][sl]+gk[1][sl])


def _rms(x):
    return x.square().mean().sqrt()


def _summary(out, key, values, quantiles=False):
    out[key+"_mean"] = values.mean()
    out[key+"_sd"] = values.std(unbiased=False)
    if quantiles:
        out[key+"_min"], out[key+"_max"] = torch.aminmax(values)
        q = torch.quantile(values.flatten(), values.new_tensor([.05, .5, .95]))
        for label, v in zip(("_q05", "_q50", "_q95"), q):
            out[key+label] = v


def effective_rank(x):
    """Mean entropy rank across batches. Rows are samples for MLP, draws for MADE."""
    z = x.double()
    z = z - z.mean(dim=-2, keepdim=True)
    gram = (z.transpose(-1, -2) @ z).cpu().numpy()
    if not np.isfinite(gram).all():
        return None
    eigen = np.maximum(0., np.linalg.eigvalsh(gram))
    mass = eigen.sum(axis=-1, keepdims=True)
    w = eigen / np.where(mass > 0, mass, 1.)
    entropy = -(w*np.log(np.where(w > 0, w, 1.))).sum(axis=-1)
    return float(np.where(mass[..., 0] > 0, np.exp(entropy), 0.).mean())


def _base(out, net, xi, eps, initial):
    loc, raw = net.q0.loc, net.q0.raw_log_scale
    logsd = raw.clamp(-5., 2.)
    w, b = net.layout.blocks[0]
    p, hidden = net.layout.widths[:2]
    for key, sl in _parts(net):
        out[key+"_loc_rms"] = _rms(loc[sl])
        out[key+"_nominal_sd"] = raw[sl].exp().mean()
        out[key+"_sd"] = logsd[sl].exp().mean()
        out[key+"_sd_le_floor"] = (raw[sl] <= -5).float().mean()
        out[key+"_sd_lt_floor"] = (raw[sl] < -5).float().mean()
    out["w1_flow_sd"] = xi[:, w].std(unbiased=False)
    out["w1_flow_draw_sd"] = xi[:, w].std(0, unbiased=False).mean()
    if not initial:
        return
    n = len(net.X)
    target = .1*math.sqrt(2/p)
    sigma = max(target, math.exp(-5.))
    xmu = net.X @ loc[w].view(hidden, p).T
    node_var = xmu.var(0, unbiased=False)
    sample_var = logsd[w].exp().square().reshape(hidden, p) @ net.X.var(0, unbiased=False)
    analytic = .5*(loc.double().square() + (2*logsd.double()).exp()-1-2*logsd.double())
    mc1 = .5*(xi[:, w].double().square() - eps[:, w].double().square()-2*logsd[w].double())
    out.update(init_target_sd=target, init_effective_sd=sigma,
               init_jitter_var=.05**2*p*2.5**2/3,
               init_expected_kl1_per_n=hidden*p/(2*n)*(sigma**2+.05**2-1-2*math.log(sigma)),
               init_kl1_per_n=analytic[w].sum()/n, init_kl1_mc_per_n=mc1.sum(1).mean()/n,
               init_kl_per_n=analytic.sum()/n, init_xmu_var=node_var.mean(),
               init_sampling_var=sample_var.mean(), init_bias_loc_rms=_rms(loc[b]),
               init_bias_var=xi[:, b].var(0, unbiased=False).mean())
    for j in range(hidden):
        out[f"init_xmu_var_{j+1}"] = node_var[j]
        out[f"init_sampling_var_{j+1}"] = sample_var[j]
        out[f"init_bias_loc_{j+1}"] = loc[b][j]
    _summary(out, "init_xmu", xmu, True)
    _summary(out, "init_bias", xi[:, b], True)


def _gates(out, net, xi):
    if isinstance(net, DenseBNN):
        return None
    dec = net.decoder
    events = dec.events(xi)
    active = events["active"]
    gate = dec.by_layer(events["gate"])
    counts = []
    for key, m, a in zip(("x", "h1", "h2"), dec.by_layer(events["margin"]), gate):
        pip = (m > 0).float().mean(0)
        count = (m > 0).sum(1).float()
        counts.append(count)
        out[key+"_closed"] = (m <= 0).float().mean()
        out[key+"_transition"] = ((m > 0) & (m < dec.gate_scale)).float().mean()
        out[key+"_saturated"] = (m >= dec.gate_scale).float().mean()
        out[key+"_amp"] = a.mean()
        out[key+"_amp_open"] = _ratio(a.sum(), (m > 0).sum())
        out[key+"_pip_count"] = (pip > .5).sum()
        _summary(out, key+"_pip", pip, True)
        _summary(out, key+"_open", count, True)
    for key, t in zip(("tau_x", "tau_h"), xi[:, -2:].T):
        _summary(out, key, t, True)
    x, h1, h2 = counts
    out.update(path_rate=(x*h1*h2 > 0).float().mean(), no_path_rate=(x*h1*h2 == 0).float().mean(),
               all_open_rate=active.all(1).float().mean(), hidden_paths=(h1*h2).mean(),
               all_selected=bool((active.float().mean(0) > .5).all()))
    return gate


def _prediction(out, key, pred, y):
    mean = pred.mean(0).double()
    mse = (mean-y.double()).square().mean()
    out[key+"_pred_sd"] = mean.std(unbiased=False)
    out[key+"_mse"] = mse
    out[key+"_r2"] = 1-_ratio(mse, y.double().var(unbiased=False))


def _mlp(out, net, xi, xa, ya, gates, forced, initial):
    """Replay the original source-gating decoder, exposing intermediate activations."""
    tag = "forced_" if forced else ""
    h = net.X[None].expand(len(xi), -1, -1)
    for i, (sl, bias) in enumerate(net.layout.blocks):
        src, dst = net.layout.widths[i:i+2]
        if gates is not None and not forced:
            h = h * gates[i][:, None, :]
        w = xi[:, sl].reshape(len(xi), dst, src)
        z = torch.bmm(h, w.transpose(1, 2)) + xi[:, None, bias]
        _summary(out, tag+f"pre{i+1}", z, initial)
        if i == 2:
            break
        h = torch.relu(z)
        key = tag+f"relu{i+1}"
        _summary(out, key, h, initial)
        out[key+"_active"] = (h > 0).float().mean()
        out[key+"_dead"] = (h == 0).all(1).float().mean()
        out[key+"_rank"] = effective_rank(h)
        if i == 0 and initial:
            # Removing the draw's intercept isolates the weight contribution.
            for j, v in enumerate(z.var(1, unbiased=False).mean(0)):
                out[tag+f"init_pre1_var_{j+1}"] = v
            if forced or gates is None:
                xmu = net.X @ net.q0.loc[sl].reshape(dst, src).T
                residual = z - xi[:, None, bias] - xmu
                out["init_sampling_var_mc"] = residual.var(1, unbiased=False).mean()
    _prediction(out, tag+"train", z[..., 0], net.y)
    kwargs = {} if gates is None else dict(force_all_on=forced)
    _prediction(out, tag+"a", net.decoder(xa, xi, **kwargs), ya)


def _made(out, net, audit, captures):
    ranks, dead, boundary, saturation = [], [], [], []
    for i, (layer, description) in enumerate(zip(net.flow.layers, audit["layers"]), 1):
        tag = f"made{i}_"
        out[tag+"connections"] = description["effective_connections"]
        for j, degrees in enumerate(description["hidden_degrees"], 1):
            key = tag+f"h{j}"
            h = torch.relu(captures[i, j])
            out[key+"_rank"] = effective_rank(h)
            out[key+"_dead"] = (h == 0).all(0).float().mean()
            out[key+"_zero"] = (h == 0).float().mean()
            ranks.append(out[key+"_rank"])
            dead.append(out[key+"_dead"])
            for k, cut in enumerate(description["boundaries"], 1):
                if cut in degrees:
                    unit = h[:, degrees.index(cut)]
                    active = (unit > 0).float().mean()
                    out[key+f"_boundary{k}_active"] = active
                    out[key+f"_boundary{k}_mean"] = unit.mean()
                    boundary.append(active)
        raw, shift = captures[i, 3].chunk(2, dim=-1)
        scale = layer.scale_clip*torch.tanh(raw/layer.scale_clip)
        sat = (scale.abs() >= SATURATION).float()
        saturation.append(sat.mean())
        _summary(out, tag+"logdet", scale.sum(-1))
        roles = {"U": range(net.layout.J)} if isinstance(net, DenseBNN) else net.layout.roles()
        # The conditioner emits coordinates in layer order, not original U, V, tau order.
        for name, idx in roles.items():
            key = tag+name.lower()+"_"
            cols = layer.inverse_permutation[idx.start:idx.stop]
            for label, tensor in (("shift", shift), ("raw", raw), ("scale", scale)):
                _summary(out, key+label, tensor.index_select(1, cols))
            out[key+"saturation"] = sat.index_select(1, cols).mean()
    out["made_rank"] = None if None in ranks else sum(ranks)/len(ranks)
    out["made_dead"] = torch.stack(dead).mean()
    out["made_boundary_active"] = torch.stack(boundary).mean() if boundary else None
    out["made_saturation"] = torch.stack(saturation).mean()


def _scalars(out):
    keys = [k for k, v in out.items() if torch.is_tensor(v)]
    values = torch.stack([out[k].double() for k in keys]).tolist()
    for k, v in zip(keys, values):
        out[k] = v if math.isfinite(v) else None
    return out


def checkpoint(net, unit, audit, xa, ya, step, warmup, updates=None):
    """No A labels enter the graph. There is no B argument or truth metadata."""
    eps = noise(net, unit, "diagnostic", PROBE_DRAWS)
    captures, hooks = {}, []
    for i, layer in enumerate(net.flow.layers, 1):
        made = layer.conditioner
        for j, mod in enumerate((*made.hidden, made.output), 1):
            def capture(module, inputs, value, key=(i, j)):
                captures[key] = value.detach()
            hooks.append(mod.register_forward_hook(capture))
    try:
        xi, logq = transform(net, eps)
    finally:
        for hook in hooks:
            hook.remove()
    out = dict(step=step, train_n=len(net.X), a_n=len(xa), probe_draws=PROBE_DRAWS,
               probe_block=PROBE_DRAWS, **(updates or {}))
    forced = not isinstance(net, DenseBNN) and step <= warmup
    _gradient_check(out, net, xi, logq, forced)
    with torch.no_grad():
        _base(out, net, xi, eps, step == 0)
        gates = _gates(out, net, xi)
        _mlp(out, net, xi, xa, ya, gates, False, step == 0)
        if gates is not None:
            _mlp(out, net, xi, xa, ya, gates, True, step == 0)
        _made(out, net, audit, captures)
    return _scalars(out)
