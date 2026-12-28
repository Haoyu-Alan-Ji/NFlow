"""Full DSS-LVR, with one shared random template per input dimension and start."""
import hashlib
import math

import torch

from Python.bnn.model import Layout
from Python.bnn.train import initialize
from ..ablation4.models import OPTIONS, objective, transform
from ..msi_bnn import conditioners
from ..multistart550.models import backward


WIDTHS = (200, 1000, 4000)
HIDDEN = ((20, 20), (20, 40), (20, 20, 20), (40, 40), (40, 40, 40), (64, 64))
PAIRING = (
    "Within p and start, common normal coordinates by map/source/destination, "
    "gate layer/node and threshold, including the scalar output and bias. "
    "All endpoints share the independent readout stream. Hidden MADE uniform "
    "templates by flow layer, hidden layer and position in layer order, rescaled "
    "by actual fan-in. Role permutations share layer/role seeds and are identical "
    "only at equal role size. Unequal widths change masks, scale, coordinates "
    "and connectivity. No elementwise pairing of transformed weights or across p."
)


def streams(run_seed, p):
    """32-bit seeds. The 18 internal permutation offsets have distinct residues mod 1000."""
    s = int(run_seed)
    if not 0 <= s < 10000 or s != run_seed:
        raise ValueError("Run seed out of range")
    b = 2_000_000_000 + 400_000_000 * WIDTHS.index(p)
    seeds = dict(init_seed=b+2*s, jitter_seed=b+2*s+99173,
                 flow_seed=b+10_000_000+1000*s, diagnostic_seed=b+4_000_000+s,
                 final_seed=b+5_000_000+s, mc_seed=b+100_000_000+8192*s)
    for i in range(6):
        for j in range(2):
            seeds[f"made{i+1}_h{j+1}_seed"] = b+1_000_000+32*s+2*i+j
    return seeds


def layout(p, hidden):
    if (p not in WIDTHS or tuple(hidden) not in HIDDEN or
            (p != 200 and max(hidden) > 40)):
        raise ValueError("Unknown combination of input and hidden widths")
    return Layout((p, *hidden, 1), R=2, r=(1,)*p+(2,)*sum(hidden))


def _template(spec):
    """Select common coordinates *after* sampling, so changing depth never shifts a row."""
    p = spec.widths[0]
    cap = 64 if p == 200 else 40
    large = Layout((p, cap, cap, cap, 1), R=2, r=(1,)*p+(2,)*(3*cap))
    c = torch.arange(large.dim)
    indices = torch.empty(spec.dim, dtype=torch.long)
    for i, (w, bias) in enumerate(spec.blocks):
        j = i if i < len(spec.blocks)-1 else len(large.blocks)-1
        src, dst = spec.widths[i:i+2]
        wc, bc = large.blocks[j]
        # The 64x64 case needs 64 distinct output coefficients.
        indices[w] = c[wc].reshape(-1, large.widths[j])[:dst, :src].reshape(-1)
        indices[bias] = c[bc][:dst]
    v = indices[spec.J:-2].split(spec.widths[:-1])
    for actual, ambient in zip(v, c[large.J:-2].split(large.widths[:-1])):
        actual.copy_(ambient[:len(actual)])
    indices[-2:] = c[-2:]
    return indices, large.dim


def noise(net, unit, step, draws):
    if step is None:
        seed = unit["final_seed"]
    elif step == "diagnostic":
        seed = unit["diagnostic_seed"]
    elif step == "jitter":
        seed = unit["jitter_seed"]
    elif 1 <= step <= 8000:
        seed = unit["mc_seed"] + step
    else:
        raise ValueError("MC step must be between 1 and 8000")
    gen = torch.Generator(device=net.X.device).manual_seed(seed)
    z = torch.randn(draws, net.template_dim, generator=gen, device=net.X.device,
                    dtype=net.X.dtype)
    return z.index_select(1, net.template_index)


@torch.no_grad()
def prepare(cfg, unit, x, y):
    p, width = cfg["p"], cfg["made"]
    if width not in (64, 128, 256) or (p == 200 and width == 256):
        raise ValueError("Invalid conditioner width")
    spec = layout(p, cfg["hidden"])
    options = dict(OPTIONS, flow_hidden_units=width, gate_scale=cfg["delta"],
                   scale_clip=cfg["scale_clip"])
    net = initialize(x, y, spec, unit["init_seed"], jitter=0.,
                     flow_seed=unit["flow_seed"], **options)
    index, net.template_dim = _template(spec)
    net.register_buffer("template_index", index.to(x.device), persistent=False)
    net.jitter = cfg["jitter"]
    z = noise(net, unit, "jitter", 1)[0]
    net.q0.loc.copy_(.05 * z)
    w = spec.blocks[0][0]
    net.q0.loc[w].copy_(net.jitter * z[w])
    # Preserve nn.Linear's iid uniform law and zero output heads. A common
    # template keeps the second hidden layer paired even when dim changes.
    cap = 128 if p == 200 else 256
    for i, layer in enumerate(net.flow.layers, 1):
        for j, hidden in enumerate(layer.conditioner.hidden, 1):
            gen = torch.Generator(device=x.device).manual_seed(unit[f"made{i}_h{j}_seed"])
            cols = net.template_dim if j == 1 else cap
            bound = 1 / math.sqrt(hidden.in_features)
            t = x.new_empty((cap, cols+1)).uniform_(-bound, bound, generator=gen)
            hidden.weight.copy_(t[:width, :hidden.in_features])
            hidden.bias.copy_(t[:width, -1])
            del t
    conditioners.configure(net.flow, "boundary")
    return net


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(memoryview(t.detach().contiguous().cpu().numpy()).cast("B"))
    return h.hexdigest()


@torch.no_grad()
def describe(net):
    """Verify masks on device, without materializing a second flow on the host."""
    spec = net.layout
    layers = []
    roles = spec.roles()
    for i, layer in enumerate(net.flow.layers):
        made = layer.conditioner
        p = layer.permutation
        idx = torch.arange(spec.dim, device=p.device)
        order = net.flow.ROLE_CYCLE_3[i % 3]
        cuts = list(conditioners.boundaries(net.flow, i))
        if (not torch.equal(net.flow.orderings[i], p) or
                not torch.equal(p[layer.inverse_permutation], idx)):
            raise ValueError("Invalid permutation or inverse")
        for name, part in zip(order, torch.tensor_split(p, cuts)):
            r = roles[name]
            if not ((part >= r.start) & (part < r.stop)).all():
                raise ValueError("Role order mismatch")
        degrees = conditioners.degrees(spec.dim, made.hidden_units, cuts, "boundary")
        if any(degrees.count(c) != 1 for c in cuts):
            raise ValueError("Role boundaries require exactly one channel")
        d = torch.tensor(degrees, device=p.device)
        pos = idx + 1
        count = 0
        for k, mod in enumerate((*made.hidden, made.output)):
            if k == 2:
                ref = d[None, :] < pos.repeat(2)[:, None]
            else:
                ref = (pos if k == 0 else d)[None, :] <= d[:, None]
            if not torch.equal(mod.mask, ref):
                raise ValueError("Incorrect autoregressive mask")
            count += int(ref.sum())
            del ref
        layers.append(dict(layer=i+1, boundaries=cuts, role_order=list(order),
                           hidden_degrees=[degrees, degrees], effective_connections=count,
                           permutation_sha256=digest([p])))
    return dict(dim=spec.dim, J=spec.J, V=spec.G, layers=layers, pairing=PAIRING,
                flow_parameters=sum(t.numel() for t in net.flow.parameters()),
                init_sha256=digest(net.parameters()), **conditioners.counts(net, layers))
