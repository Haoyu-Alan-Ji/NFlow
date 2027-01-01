"""Record pre-clip gradients, realized displacements and the C release contrast."""
import torch

from ..gh103.diagnostics import ARCHIVE, checkpoint, readout
from ..gh500.diagnostics import indices
from ..u_init import heads
from .gates import LayerDecoder


def _rms(tensors):
    squares, n = [], 0
    for t in tensors:
        squares.append(t.double().square().sum())
        n += t.numel()
    return (torch.stack(squares).sum()/n).sqrt()


@torch.no_grad()
def before_clip(opt):
    before = {}
    updates = {}
    for name, group in zip(("base", "made"), opt.param_groups, strict=True):
        params = group["params"]
        before.update({p: p.detach().clone() for p in params})
        updates[name+"_grad_rms"] = _rms(p.grad for p in params)
    return before, updates


@torch.no_grad()
def after_step(net, opt, before, updates, step):
    if any(int(opt.state[p]["step"]) != step for p in net.parameters()):
        raise RuntimeError("Missing or reset Adam moments")
    for name, group in zip(("base", "made"), opt.param_groups, strict=True):
        params = group["params"]
        updates[name+"_update_rms"] = _rms(p-before[p] for p in params)
    outputs = [layer.conditioner.output for layer in net.flow.layers]
    heads._record_changes(net, [(before[o.weight], before[o.bias]) for o in outputs], updates)
    loc = net.q0.loc
    w = net.layout.blocks[0][0]
    updates["loc_step_rms"] = (loc[w]-before[loc][w]).square().mean().sqrt()


@torch.no_grad()
def original_readout(dec, xi, xb):
    """Same posterior draws as the signed branch, evaluated with unchanged L1 gates."""
    zero = LayerDecoder(dec.layout, dec.gate_scale, dec.activation)
    event = zero.events(xi)
    active = event["active"]
    inputs = active[:, :dec.layout.widths[0]].double()
    pip = inputs.mean(0)
    amps = event["gate"]
    x, h1, h2 = [m.sum(1) for m in zero.by_layer(active)]
    details = dict(x_pip=pip.tolist(), x_retained=float(pip.mean()),
                   x_amp=float(amps[:, :dec.layout.widths[0]].double().mean()),
                   x_pip_count=int((pip > .5).sum()), hidden_paths=float((h1*h2).double().mean()),
                   path_density=float(zero.paths(xi).mean()), no_path_rate=float((x*h1*h2 == 0).double().mean()))
    arrays = dict(original_gates=active.numpy(), original_amplitudes=amps.numpy(),
                  original_b=zero.decode(xb, xi, amps).mean(0).numpy())
    return details, arrays
