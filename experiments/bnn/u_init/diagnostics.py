"""Additional fixed 64-draw diagnostics. No new draws, truth or held-out inputs."""
import math
import torch

from ..depth_tuning import diagnostics as depth


ARCHIVE = ("probe_gates", "probe_amplitudes", "probe_loc", "probe_flow_mean", "probe_flow_sd")


def _projection(w, init, idx):
    """Average energy fraction over the ten designated rows and, if present, draws."""
    rows = init["rows"]
    signs = w.new_tensor(init["signs"])
    assigned = w[..., rows, :]
    flat = w[..., rows, idx[:, 0]]
    partner = w[..., rows, idx[:, 1]]
    along = (flat*signs[:, 0] + partner*signs[:, 1])/math.sqrt(2.)
    norm2 = assigned.square().sum(-1)
    ratio = depth._ratio(along.square(), norm2)
    # Maximize over nodes separately for each unordered edge.
    values = w[..., idx]
    common = values.abs().amin(-1).amax(-2)
    return ratio.nanmean(), common.mean()


def _directions(out, weights, initial, init, active, gate):
    width = weights.shape[-1]
    matrices = {"loc": weights[0], "flow": weights[1], "flow_draw": weights[2:]}
    for name, w in matrices.items():
        old = initial[init["rows"]]
        cur = w[..., init["rows"], :]
        similarity = depth._ratio((old*cur).sum(-1).square(),
                                  old.square().sum(-1)*cur.square().sum(-1))
        out[name+"_initial_cos2"] = similarity.nanmean()
    for graph, key in (("edges", "candidate"), ("random", "random"), ("shuffled", "shuffled")):
        edges = torch.as_tensor(init[graph], device=weights.device, dtype=torch.long)
        for name, w in matrices.items():
            tag = name+"_" if graph == "edges" else name+"_"+graph+"_"
            out[tag+"energy"], out[tag+"load"] = _projection(w, init, edges)
        out[key+"_joint"] = active[:, :width][:, edges].all(-1).float().mean()
        out[key+"_gate_product"] = gate[:, :width][:, edges].prod(-1).mean()


def _head_stats(out, net, captured):
    w = net.layout.blocks[0][0]
    for i, layer in enumerate(net.flow.layers, 1):
        # Layer I/O are in original order, but MADE outputs are in layer order.
        before, after = captured[i, "io"]
        raw, shift = captured[i, "head"].chunk(2, dim=-1)
        cols = layer.inverse_permutation[w]
        scale = layer.scale_clip*torch.tanh(raw.index_select(1, cols)/layer.scale_clip)
        tag = f"flow{i}_w1_"
        out[tag+"in_sd"] = before[:, w].std(0, unbiased=False).mean()
        out[tag+"out_sd"] = after[:, w].std(0, unbiased=False).mean()
        depth._summary(out, tag+"scale", scale)
        depth._summary(out, tag+"shift", shift.index_select(1, cols))
        out[tag+"saturation"] = (scale.abs() >= .95*layer.scale_clip).float().mean()


def _conditional_variance(out, net, weights, bias, gate):
    """Var across joint draws per fixed X row, averaged over rows for each neuron."""
    for tag, w in (("xw1_var", weights), ("natural_pre1_var", weights*gate[:, None, :])):
        z = torch.matmul(net.X, w.transpose(1, 2))
        if tag == "natural_pre1_var":
            z.add_(bias[:, None, :])
        var = z.var(0, unbiased=False).mean(0)
        out[tag] = var.mean()
        for j, value in enumerate(var, 1):
            out[tag+"_"+str(j)] = value


@torch.no_grad()
def _extras(net, audit, captured, initial):
    out = {}
    xi = captured[len(net.flow.layers), "io"][1]
    w, b = net.layout.blocks[0]
    p, h = net.layout.widths[:2]
    weights = xi[:, w].reshape(len(xi), h, p)
    loc = net.q0.loc[w].reshape(h, p)
    mean = weights.mean(0)
    sd = weights.std(0, unbiased=False)
    events = net.decoder.events(xi)
    gate = events["gate"][:, :p]
    active = events["active"]
    out["w1_mean_rms"] = depth._rms(mean)
    out["w1_mean_minus_loc_rms"] = depth._rms(mean-loc)
    _head_stats(out, net, captured)
    _conditional_variance(out, net, weights, xi[:, b], gate)
    if p == 200:
        _directions(out, torch.cat((loc[None], mean[None], weights)), initial,
                    audit["initialization"], active, gate)
    arrays = {k: v.cpu().numpy().copy() for k, v in zip(ARCHIVE, (active, gate, loc, mean, sd), strict=True)}
    return depth._scalars(out), arrays


def checkpoint(net, unit, audit, xa, ya, step, warmup, updates, initial):
    """Read the original diagnostic forward via temporary, detached hooks."""
    captured, hooks = {}, []
    for i, layer in enumerate(net.flow.layers, 1):
        def io(module, args, output, i=i):
            captured[i, "io"] = (args[0].detach(), output[0].detach())

        def head(module, args, output, i=i):
            captured[i, "head"] = output.detach()

        hooks.extend((layer.register_forward_hook(io), layer.conditioner.output.register_forward_hook(head)))
    try:
        record = depth.checkpoint(net, unit, audit, xa, ya, step, warmup, updates)
    finally:
        for hook in hooks:
            hook.remove()
    more, arrays = _extras(net, audit, captured, initial)
    record.update(more)
    return record, arrays
