"""Fixed 64-draw probes. No truth, B inputs, model updates or training RNG here."""
import math

import torch

from ..multistart550.diagnostics import (
    PROBE_DRAWS, _gradient_check, _groups, _parts, _prediction, _ratio, _rms, _scalars,
    _summary, _sumsq, after_step, before_step, effective_rank,
)
from .models import noise, transform


def _base(out, net, xi, eps, initial):
    loc, raw = net.q0.loc, net.q0.raw_log_scale
    logsd = raw.clamp(-5., 2.)
    for key, sl in _parts(net):
        out[key+"_loc_rms"] = _rms(loc[sl])
        out[key+"_nominal_sd"] = raw[sl].exp().mean()
        out[key+"_sd"] = logsd[sl].exp().mean()
        out[key+"_sd_le_floor"] = (raw[sl] <= -5).float().mean()
        out[key+"_sd_lt_floor"] = (raw[sl] < -5).float().mean()
        out[key+"_sd_ge_ceiling"] = (raw[sl] >= 2).float().mean()
        out[key+"_sd_gt_ceiling"] = (raw[sl] > 2).float().mean()
    w, b = net.layout.blocks[0]
    p, hidden = net.layout.widths[:2]
    xmu = net.X @ loc[w].view(hidden, p).T
    node_var = xmu.var(0, unbiased=False)
    sample_var = logsd[w].exp().square().view(hidden, p) @ net.X.var(0, unbiased=False)
    out.update(w1_flow_sd=xi[:, w].std(unbiased=False),
               w1_flow_draw_sd=xi[:, w].std(0, unbiased=False).mean(),
               w1_xmu_var=node_var.mean(), w1_sampling_var=sample_var.mean())
    if not initial:
        return
    n = len(net.X)
    target = .1 * math.sqrt(2/p)
    sd = max(target, math.exp(-5.))
    analytic = .5*(loc.double().square() + (2*logsd.double()).exp()-1-2*logsd.double())
    mc = .5*(xi[:, w].double().square() - eps[:, w].double().square()-2*logsd[w].double())
    out.update(init_target_sd=target, init_effective_sd=sd, init_jitter=net.jitter,
               init_jitter_var=net.jitter**2*p*2.5**2/3, init_sampling_theory=sd**2*p*2.5**2/3,
               init_expected_kl1_per_n=hidden*p/(2*n)*(sd**2+net.jitter**2-1-2*math.log(sd)),
               init_kl1_per_n=analytic[w].sum()/n, init_kl1_mc_per_n=mc.sum(1).mean()/n,
               init_kl_per_n=analytic.sum()/n, init_xmu_var=node_var.mean(),
               init_sampling_var=sample_var.mean(), init_bias_loc_rms=_rms(loc[b]),
               init_bias_var=xi[:, b].var(0, unbiased=False).mean())
    _summary(out, "init_xmu", xmu, True)
    _summary(out, "init_bias", xi[:, b], True)


def _gates(out, net, xi):
    dec = net.decoder
    events = dec.events(xi)
    active = events["active"]
    gates = dec.by_layer(events["gate"])
    counts = []
    for i, (m, a) in enumerate(zip(dec.by_layer(events["margin"]), gates, strict=True)):
        name = f"h{i}" if i else "x"
        pip = (m > 0).float().mean(0)
        count = (m > 0).sum(1).float()
        counts.append(count)
        out[name+"_closed"] = (m <= 0).float().mean()
        out[name+"_transition"] = ((m > 0) & (m < dec.gate_scale)).float().mean()
        out[name+"_saturated"] = (m >= dec.gate_scale).float().mean()
        out[name+"_amp"] = a.mean()
        out[name+"_amp_open"] = _ratio(a.sum(), (m > 0).sum())
        out[name+"_pip_count"] = (pip > .5).sum()
        out[name+"_retained"] = pip.mean()
        _summary(out, name+"_pip", pip, True)
        _summary(out, name+"_open", count, True)
    for key, t in zip(("tau_x", "tau_h"), xi[:, -2:].T):
        _summary(out, key, t, True)
    paths = torch.stack(counts[1:]).prod(0)
    path = (paths > 0) & (counts[0] > 0)
    edges = sum(a*b for a, b in zip(counts, counts[1:])) + counts[-1]
    out.update(path_rate=path.float().mean(), no_path_rate=(~path).float().mean(),
               all_open_rate=active.all(1).float().mean(), hidden_paths=paths.mean(),
               hidden_sparsity=100*(1-paths.mean()/math.prod(net.layout.widths[1:-1])),
               edges=edges.mean(), all_selected=bool((active.float().mean(0) > .5).all()))
    return gates


def _mlp(out, net, xi, xa, ya, gates, forced, initial):
    """Replay each decoder layer and expose its activations without aligning node IDs."""
    tag = "forced_" if forced else ""
    h = net.X[None].expand(len(xi), -1, -1)
    for i, (sl, bias) in enumerate(net.layout.blocks):
        src, dst = net.layout.widths[i:i+2]
        gate = torch.ones_like(gates[i]) if forced else gates[i]
        w = xi[:, sl].reshape(len(xi), dst, src)
        z = torch.bmm(h*gate[:, None, :], w.transpose(1, 2)) + xi[:, None, bias]
        _summary(out, tag+f"pre{i+1}", z)
        if i == len(net.layout.blocks)-1:
            break
        h = torch.relu(z)
        key = tag+f"relu{i+1}"
        _summary(out, key, h)
        out[key+"_active"] = (h > 0).float().mean()
        out[key+"_dead"] = (h == 0).all(1).float().mean()
        out[key+"_rank"] = effective_rank(h)
        if i == 0 and forced:
            # Posterior variation conditional on X, distinct from the diagonal
            # base contribution and from the total across rows and draws.
            without_bias = z - xi[:, None, bias]
            out["w1_sampling_var_mc"] = without_bias.var(0, unbiased=False).mean()
            if initial:
                xmu = net.X @ net.q0.loc[sl].reshape(dst, src).T
                out["init_sampling_var_mc"] = (without_bias-xmu).var(1, unbiased=False).mean()
    _prediction(out, tag+"train", z[..., 0], net.y)
    _prediction(out, tag+"a", net.decoder(xa, xi, force_all_on=forced), ya)
    return z[..., 0]


def _made(out, net, audit, captures):
    ranks, dead, boundary, saturation = [], [], [], []
    for i, (layer, info) in enumerate(zip(net.flow.layers, audit["layers"], strict=True), 1):
        tag = f"made{i}_"
        out[tag+"connections"] = info["effective_connections"]
        for j, degrees in enumerate(info["hidden_degrees"], 1):
            key = tag+f"h{j}"
            h = torch.relu(captures[i, j])
            # Singular values are shared by the centered matrix and its transpose.
            out[key+"_rank"] = effective_rank(h)
            out[key+"_dead"] = (h == 0).all(0).float().mean()
            out[key+"_zero"] = (h == 0).float().mean()
            ranks.append(out[key+"_rank"])
            dead.append(out[key+"_dead"])
            for k, cut in enumerate(info["boundaries"], 1):
                unit = h[:, degrees.index(cut)]
                active = (unit > 0).float().mean()
                out[key+f"_boundary{k}_active"] = active
                out[key+f"_boundary{k}_mean"] = unit.mean()
                boundary.append(active)
        raw, shift = captures[i, 3].chunk(2, dim=-1)
        c = layer.scale_clip
        scale = c*torch.tanh(raw/c)
        sat = (scale.abs() >= .95*c).float()
        saturation.append(sat.mean())
        _summary(out, tag+"logdet", scale.sum(-1))
        for name, r in net.layout.roles().items():
            key = tag+name.lower()+"_"
            cols = layer.inverse_permutation[r.start:r.stop]
            for label, tensor in (("shift", shift), ("raw", raw), ("scale", scale)):
                values = tensor.index_select(1, cols)
                _summary(out, key+label, values)
            _summary(out, key+"logdet", values.sum(1))
            out[key+"saturation"] = sat.index_select(1, cols).mean()
    out["made_rank"] = None if None in ranks else sum(ranks)/len(ranks)
    out["made_dead"] = torch.stack(dead).mean()
    out["made_boundary_active"] = torch.stack(boundary).mean()
    out["made_saturation"] = torch.stack(saturation).mean()


def _large_gradient(out, net, xi, logq, forced, block):
    """Do not hold all 64 copies of the 4000x4000 likelihood input for three backwards."""
    loglik, scores = [], []
    for part in xi.detach().split(block):
        part.requires_grad_()
        ll = net.log_likelihood(part, force_all_on=forced)
        scores.append(torch.autograd.grad(-ll.sum()/len(xi), part)[0])
        loglik.append(ll.detach())
    score = torch.cat(scores)
    ll = torch.cat(loglik)
    kl = logq - net.log_prior(xi)
    n = len(net.y)
    out.update(ell_per_n=ll.mean()/n, kl_per_n=kl.detach().mean()/n,
               elbo_per_n=(ll-kl.detach()).mean()/n, probe_forced=forced)
    params = tuple(net.parameters())
    gl = torch.autograd.grad(xi, params, score, retain_graph=True)
    gk = torch.autograd.grad(kl.mean(), params, retain_graph=True)
    ge = torch.autograd.grad((xi, kl.mean()), params, (score, None))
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


def checkpoint(net, unit, audit, xa, ya, step, warmup, updates=None):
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
    block = 16 if net.layout.widths[0] == 4000 else PROBE_DRAWS
    out = dict(step=step, train_n=len(net.X), a_n=len(xa), probe_draws=PROBE_DRAWS,
               probe_block=block, **(updates or {}))
    if block == PROBE_DRAWS:
        _gradient_check(out, net, xi, logq, step <= warmup)
    else:
        _large_gradient(out, net, xi, logq, step <= warmup, block)
    with torch.no_grad():
        _base(out, net, xi, eps, step == 0)
        gates = _gates(out, net, xi)
        for forced in (False, True):
            _mlp(out, net, xi, xa, ya, gates, forced, step == 0)
        _made(out, net, audit, captures)
    return _scalars(out)
