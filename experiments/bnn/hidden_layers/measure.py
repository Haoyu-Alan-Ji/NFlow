"""Paired structural, hidden-response and leave-one-node-out diagnostics.

Layer vectors are in source order (inputs, H1, H2). Hidden node vectors are
in H1 then H2 order. All variances have a population denominator. None of
these calculations consumes random numbers or touches training gradients.
"""
import math

import numpy as np
import torch


LOW_COUNT = 20  # Descriptive flag only. Every observed contribution is retained.


def structure(counts, widths):
    """Compute intersections on aligned draws, never from marginal rates."""
    i, a, b = (counts == 0).T
    paths = counts.prod(axis=1)
    both = (a & b).mean()
    return dict(draws=len(paths), draw_open=counts, draw_paths=paths,
                layer_open=counts.mean(0), no_input=i.mean(), no_hidden1=a.mean(),
                no_hidden2=b.mean(), both=both, excess=both-a.mean()*b.mean(),
                no_path=(paths == 0).mean(), hidden_only=((paths == 0) & ~i).mean(),
                path_density=paths.mean()/math.prod(widths))


def _structure(decoder, xi, gate, active, gate_xi):
    """Open interventions replace multipliers and activity, not latent margins."""
    widths = decoder.layout.widths[:-1]
    p = widths[0]

    def latent(sample):
        _, v, tau = sample.split((decoder.layout.J, sum(widths), decoder.layout.R), dim=1)
        return torch.stack((v, tau.index_select(1, decoder.thresholds)))

    vals = latent(xi)
    if gate_xi is not None:  # Hold40 takes hidden variables only from the frozen reference.
        vals[:, :, p:] = latent(gate_xi)[:, :, p:]
    v, tau, gates, opened = torch.cat((vals, gate[None], active[None]), 0).cpu().numpy()
    m = v-tau
    cuts = np.cumsum(widths)[:-1]

    def blocks(x):
        return np.split(x, cuts, axis=1)

    def means(x):
        return np.array([part.mean(dtype=float) for part in blocks(x)])

    counts = np.column_stack([part.sum(1, dtype=np.int32) for part in blocks(opened)])
    out = structure(counts, widths)
    for key, x in (("v", v), ("tau", tau), ("margin", m)):
        out["layer_"+key+"_mean"] = means(x)
        out["layer_"+key+"_sd"] = np.array([part.std(dtype=float) for part in blocks(x)])
        for q, vec in zip(("q05", "q50", "q95"), np.column_stack([
                np.quantile(part, [.05, .5, .95]) for part in blocks(x)])):
            out["layer_"+key+"_"+q] = vec
    top = np.column_stack([part.max(1) for part in blocks(m)])
    delta = decoder.gate_scale
    out.update(draw_max_margin=top, layer_max_margin=top.mean(0, dtype=float),
               layer_closed=means(m <= 0), layer_transition=means((m > 0) & (m < delta)),
               layer_above=means(m >= delta), layer_gate=means(gates),
               layer_gate_zero=means(gates == 0), layer_gate_mid=means((gates > 0) & (gates < 1)),
               layer_gate_one=means(gates == 1),
               node_pip=opened[:, p:].mean(0, dtype=float),
               node_gate=gates[:, p:].mean(0, dtype=float),
               node_margin=m[:, p:].mean(0, dtype=float))
    return out


def _train_stats(f, y, signal):
    mean = f.mean(0)
    centered = mean-mean.mean()
    b = (y-mean).square().mean()
    v = (f-mean).square().mean()
    mse = (signal-mean).square().mean()

    def corr(x):
        x = x-x.mean()
        denom = x.norm()*centered.norm()
        return (x @ centered)/denom.masked_fill(denom == 0, torch.nan)

    keys = ("B", "V", "R", "train_signal_mse", "train_pred_sd", "train_corr_y",
            "train_corr_signal", "train_signal_r2")
    stats = torch.stack((b, v, b+v, mse, mean.std(correction=0), corr(y), corr(signal),
                         1-mse/signal.var(correction=0)))
    return dict(zip(keys, stats.cpu().numpy()))


def _leave_out(gh1, z2, h2, g2, w2, w3):
    """Compute f - f_minus for every node on every original draw and row."""
    # Remove one H1 contribution from each H2 preactivation, then rerun
    # ReLU. Chunk the removed-node axis to bound peak GPU memory.
    out = g2*w3[:, 0]
    first = []
    for j in range(0, gh1.shape[-1], 5):
        block = slice(j, j+5)
        diff = gh1[:, :, block, None] * w2.transpose(1, 2)[:, None, block, :]
        diff = (z2[:, :, None, :] - diff).relu_()
        diff = h2[:, :, None, :] - diff
        first.append((diff * out[:, None, None, :]).sum(-1, dtype=torch.float64))
    z = h2.double()*w3[:, 0, None, :].double()
    return torch.cat(first + [z*g2[:, None, :].double()], dim=-1), z


def _contributions(f, y, signal, delta, z, g2, mask, sigma2):
    """Subset re-centering matters for both B and V of each leave-out fit."""
    f = f[:, :, None]
    y, signal = y[:, None], signal[:, None]
    minus = f-delta
    # Independent formula for the H2 increment to the Gaussian log likelihood.
    g = g2.double()
    h2_ll = (g*((y-minus[:, :, -g.size(1):])*z).sum(1) -
             .5*g.square()*z.square().sum(1))/sigma2
    n = len(y)
    result = {}
    for suffix, eligible in (("", torch.ones_like(mask)), ("_cond", mask)):
        counts = eligible.sum(0)
        denom = counts.clamp_min(1)
        weights = eligible[:, None, :]

        def moments(pred):
            avg = (weights*pred).sum(0)/denom
            b = (avg-y).square().mean(0)
            v = (weights*(pred-avg).square()).sum((0, 1))/(n*denom)
            r = (weights*(pred-y).square()).sum((0, 1))/(n*denom)
            return b, v, r, (avg-signal).square().mean(0)

        b, v, r, s = moments(f)
        bm, vm, rm, sm = moments(minus)
        gain, cost, net = bm-b, v-vm, rm-r
        ll = n*net/(2*sigma2)
        ll_check = (eligible[:, -g.size(1):]*h2_ll).sum(0)/denom[-g.size(1):]
        arrays = torch.stack((gain, cost, net, ll, sm-s))
        arrays = arrays.masked_fill(counts[None] == 0, torch.nan)
        arrays, check = arrays.cpu().numpy(), ll_check.cpu().numpy()
        for key, a in zip(("G", "C", "N", "ll", "signal_G"), arrays):
            result["node_"+key+suffix] = a
        h2 = arrays[3, -g.size(1):]
        chk = np.where(np.isnan(h2), np.nan, check)
        result["h2_ll_check"+suffix] = chk
        np.testing.assert_allclose(arrays[0]-arrays[1], arrays[2], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(h2, chk, rtol=1e-8, atol=1e-9)
    counts = counts.cpu().numpy()
    result.update(node_cond_count=counts, node_low_count=counts < LOW_COUNT,
                  node_single=counts == 1)
    # A singleton's empirical C is exactly zero by definition, not evidence
    # of negligible variance. Its indicator must accompany that value.
    return result


@torch.no_grad()
def measure(model, xi, X, y, signal, *, gate=None, active=None, gate_xi=None, ablate=False):
    """Measure a matched 100-row training subset at fixed posterior draws.

    Override both gate and active for interventions. In Hold40 pass the
    reference xi as gate_xi to describe the corresponding hidden margins.
    """
    dec = model.decoder
    widths = dec.layout.widths[:-1]
    if len(widths) != 3 or not dec.dense_nodes or dec.layout.groups or dec.layout.widths[-1] != 1:
        raise ValueError("Expected two hidden layers, dense source gates and scalar output")
    if gate is None and active is None:
        events = dec.events(xi)
        gate, active = events["gate"], events["active"]
    elif gate is None or active is None:
        raise ValueError("Multipliers and activity must be supplied together")
    result = _structure(dec, xi, gate, active, gate_xi)
    s = dec._slabs(xi)
    w1, w2, w3 = weights = [dec._weights(s, k) for k in range(3)]
    b1, b2, b3 = [s[:, None, b] for _, b in dec.layout.blocks]
    g0, g1, g2 = gates = dec.by_layer(gate)
    # Use the same multiplication and summation order as Decoder.forward.
    h1 = (torch.bmm(X[None]*g0[:, None], w1.transpose(1, 2))+b1).relu_()
    gh1 = h1*g1[:, None]
    z2 = torch.bmm(gh1, w2.transpose(1, 2))+b2
    h2 = z2.relu()
    gh2 = h2*g2[:, None]
    f = (torch.bmm(gh2, w3.transpose(1, 2))+b3)[..., 0].double()
    y, signal = y.reshape(-1).double(), signal.reshape(-1).double()
    result.update(_train_stats(f, y, signal))

    for name, hs in (("h", (h1, h2)), ("gh", (gh1, gh2))):
        h = torch.cat(hs, 2)
        spread = h.std(1, correction=0).cpu().numpy()
        result["draw_"+name+"_sd"] = spread
        result["node_"+name+"_sd"] = spread.mean(0, dtype=float)
        result["node_"+name+"_mean_sd"] = h.mean(0).std(0, correction=0).cpu().numpy()
        if name == "h":
            zero = (h.amax(1) == 0).cpu().numpy()
            result["draw_relu_zero"] = zero
            result["node_relu_zero"] = zero.mean(0)
    for name in ("h_sd", "gh_sd", "h_mean_sd", "gh_mean_sd", "relu_zero"):
        result["hidden_"+name] = np.array([
            a.mean() for a in np.split(result["node_"+name], [widths[1]])])

    for key, ws in (("w_sd", weights), ("w_eff_sd", [w*g[:, None] for w, g in zip(weights, gates)])):
        marginal = torch.cat([w.flatten(1).std(0, correction=0) for w in ws]).cpu().numpy()
        result[key] = marginal
        blocks = np.split(marginal, np.cumsum([w.size(1)*w.size(2) for w in ws])[:-1])
        result["layer_"+key] = np.array([np.sqrt(np.mean(a**2, dtype=float)) for a in blocks])
        result["layer_"+key+"_mean"] = np.array([a.mean(dtype=float) for a in blocks])

    if ablate:
        eligible = active[:, widths[0]:].bool() & torch.stack(
            [a.bool().any(1) for a in dec.by_layer(active)]).all(0)[:, None]
        delta, z = _leave_out(gh1, z2, h2, g2, w2, w3)
        result.update(_contributions(f, y, signal, delta, z, g2, eligible, model.sigma2.double()))
    return result
