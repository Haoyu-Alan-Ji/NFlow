"""Latent diagnostics with auxiliary RNGs, no gradients, no labels, no fitted decisions."""
import math
from contextlib import contextmanager

import torch

from ..depth_tuning.models import transform


BLOCK = 256
HIGH = 4096
ESTIMATE = 16384
CHECK = 4096


def extra_seeds(run_seed):
    # Common across paired checkpoints and branches, separate from every GH500 stream.
    b = 3_800_000_000 + 10 * run_seed
    return dict(high=b, estimate=b+1, check=b+2)


def normals(net, seed, n):
    gen = torch.Generator(device=net.X.device).manual_seed(seed)
    for i in range(0, n, BLOCK):
        yield torch.randn(min(BLOCK, n-i), net.layout.dim, generator=gen,
                          dtype=net.X.dtype, device=net.X.device)


@contextmanager
def before_translation(net):
    """Capture the actual final Flow output prior to the fixed additive hook."""
    rows = []

    def observe(flow, args, out):
        xi = out[0] if isinstance(out, tuple) else out
        rows.append(xi[:, net.layout.J:].detach().clone())

    hook = net.flow.register_forward_hook(observe, prepend=True)
    try:
        yield rows
    finally:
        hook.remove()


def summarize(net, tail, raw, active, amplitudes, seed):
    """tail/raw comprise V and both thresholds after/before the 2A translation."""
    n = len(tail)
    result = dict(seed=seed, draws=n)
    base = net.q0.loc[net.layout.J:].detach().double()
    tail, raw = tail.double(), raw.double()
    begin = 0
    for i, width in enumerate(net.layout.widths[:-1]):
        name = f"h{i}" if i else "x"
        cols = slice(begin, begin+width)
        begin += width
        ix = -1 if i else -2
        v, tau = tail[:, cols], tail[:, ix]
        vbar = v.mean(1)
        common = vbar - tau
        flow_c = (raw[:, cols].mean(1)-raw[:, ix]).mean()
        base_tau = base[ix]
        base_vbar = base[cols].mean()
        base_c = base_vbar - base_tau
        offset = 0. if i else getattr(net.decoder, "offset", 0.)
        opened = active[:, cols].double()
        amp = amplitudes[:, cols].double()
        counts = opened.sum(1)
        pip = opened.mean(0)
        c, sd = common.mean(), common.std(unbiased=False)
        se = lambda a: a.std(0)/math.sqrt(n)
        result[name] = dict(
            base_tau=float(base_tau), base_vbar=float(base_vbar), base_c=float(base_c),
            flow_c=float(flow_c), flow_drift=float(flow_c-base_c), shift_c=float(c-flow_c),
            tau=float(tau.mean()), tau_se=float(se(tau)), vbar=float(vbar.mean()), vbar_se=float(se(vbar)),
            c=float(c), c_sd=float(sd), c_se=float(se(common)), c_z=float(c/sd) if sd > 0 else None,
            local_sd=float((v-vbar[:, None]).mean(0).std(unbiased=False)), cutoff=offset,
            effective_c=float(c-offset), effective_c_z=float((c-offset)/sd) if sd > 0 else None,
            pip_mean=float(pip.mean()), pip_mean_se=float(se(opened.mean(1))),
            amp_mean=float(amp.mean()), amp_mean_se=float(se(amp.mean(1))),
            selected=int((pip > .5).sum()), open_mean=float(counts.mean()),
            pip=pip.tolist(), pip_se=se(opened).tolist(), amp=amp.mean(0).tolist(),
            amp_se=se(amp).tolist(), open_counts=counts.long().tolist())
    return result


@torch.no_grad()
def high(net, seed):
    tails, active, amps = [], [], []
    with before_translation(net) as raw:
        for eps in normals(net, seed, HIGH):
            xi, _ = transform(net, eps)
            event = net.decoder.events(xi)
            tails.append(xi[:, net.layout.J:].clone())
            active.append(event["active"])
            amps.append(event["gate"])
    return summarize(net, torch.cat(tails), torch.cat(raw), torch.cat(active), torch.cat(amps), seed)
