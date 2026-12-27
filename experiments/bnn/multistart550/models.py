"""The ablation4 family, with dimensions determined before sampling a joint base."""
import torch

from Python.bnn.model import Layout
from Python.bnn.train import initialize
from ..ablation4 import models as ab4
from ..ablation4.models import DenseBNN, OPTIONS, objective, transform
from ..msi_bnn import conditioners


WIDTHS = (200, 500, 1000, 4000)


def streams(run_seed, p):
    """Allocate non-overlapping 32-bit seed bands by width, purpose and start.

    initialize() adds 99173 for location (odd vs even seed). StackedIAF adds
    100003*(layer+1)+role_code. For six layers and three roles all 18 residues
    mod 1000 differ. The two ordinary rows retain the original interleaving.
    No parameter/noise coupling across different p is assumed.
    """
    s = int(run_seed)
    if not 0 <= s < 100_000 or s != run_seed:
        raise ValueError("Run seed out of range")
    base = 200_000_000 + 400_000_000 * WIDTHS.index(p)
    return dict(init_seed=base+2*s, jitter_seed=base+2*s+99173,
                final_seed=base+400_000+s, diagnostic_seed=base+500_000+s,
                mix_seed=base+1_000_000+8*s, flow_seed=base+10_000_000+1000*s,
                mc_seed=base+120_000_000+2048*s)


def layout(p):
    if p not in WIDTHS:
        raise ValueError("Unknown input width")
    return Layout((p, 20, 20, 1), R=2, r=(1,)*p+(2,)*40)


def prepare(method, unit, x, y):
    p = x.shape[1]
    if method in (1, 2, 3) and p == WIDTHS[0]:
        return ab4.prepare(method, unit, x, y)
    if method != 4:
        raise ValueError("Only Full is defined outside the Smooth ablation")
    net = initialize(x, y, layout(p), unit["init_seed"], jitter=.05,
                     flow_seed=unit["flow_seed"], **OPTIONS)
    conditioners.configure(net.flow, "boundary")
    return net


def noise(net, unit, step, draws):
    """Materialize all noise once, before batching. Dense uses the same U columns."""
    if step is None:
        seed = unit["final_seed"]
    elif step == "diagnostic":
        seed = unit["diagnostic_seed"]
    else:
        seed = unit["mc_seed"] + step
    gen = torch.Generator(device=net.X.device).manual_seed(seed)
    dim = ab4.JOINT if isinstance(net, DenseBNN) else net.layout.dim
    eps = torch.randn(draws, dim, dtype=net.X.dtype, device=net.X.device, generator=gen)
    return eps[:, :net.layout.dim].contiguous()


def backward(net, eps, forced, block):
    """Unclipped negative ELBO gradient, accumulated on one fixed set of draws."""
    total = eps.new_zeros(())
    for part in eps.split(block):
        elbo = objective(net, part, forced) * (len(part) / len(eps))
        (-elbo).backward()
        total.add_(elbo.detach())
    return total
