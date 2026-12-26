"""Conditioners for the fixed six-layer affine IAF. Network choice changes only the conditioner."""
import torch
from torch import nn
from torch.nn import functional as F


NETWORKS = ("uniform", "boundary", "multi", "nade")


def boundaries(flow, i):
    order = flow.ROLE_CYCLE_3[i % len(flow.ROLE_CYCLE_3)]
    a, b, _ = [len(flow.role_indices[k]) for k in order]
    return a, a + b


def degrees(dim, width, cuts, network):
    """One-based hidden degrees, applied identically in both layers."""
    if network not in NETWORKS[:3]:
        raise ValueError("Expected a MADE network")
    size = width - 16 if network == "multi" else width
    if size < 2:
        raise ValueError("Insufficient width for the protected points")
    grid = torch.linspace(1, dim - 1, size, dtype=torch.float32).round().long().tolist()
    protected = {1, dim - 1, *cuts}
    if network == "boundary":
        for point in cuts:
            if point not in grid:
                # Lower role boundary first. Choose the lower degree on a tie.
                nearest = min((x for x in grid if x not in protected), key=lambda x: (abs(x-point), x))
                grid[grid.index(nearest)] = point
    if network == "multi":
        if not (1 < cuts[0] < cuts[1] < dim - 1) or dim - 3 < size:
            raise ValueError("Need two interior role boundaries and room for a uniform backbone")
        for i, x in enumerate(grid):
            if x in cuts:
                candidates = set(range(2, dim - 1)) - protected - set(grid)
                grid[i] = min(candidates, key=lambda d: (abs(x-d), d))
        grid.extend(list(cuts)*8)
    return sorted(grid)


class PrefixNADE(nn.Module):
    """Two-level strict parallel prefix sum with BLAS and deterministic backward.

    A direct CUDA cumsum of floats cannot be used in deterministic mode in Torch 2.2.
    The two strictly lower triangular matrices act on coordinates in each block
    and then on block totals. No output includes its own term, even inside block 0.
    """
    def __init__(self, made):
        super().__init__()
        self.dim = made.dim
        self.units = made.hidden_units
        # Share the original first hidden layer's input weights and bias.
        w = made.hidden[0].weight.detach().T.contiguous()
        self.W = nn.Parameter(w)
        self.bias = nn.Parameter(made.hidden[0].bias.detach().clone())
        self.C = nn.Parameter(w.new_zeros(self.dim, self.units, 2))
        self.d = nn.Parameter(w.new_zeros(self.dim, 2))
        self.block = min(self.dim, 64)
        self.blocks = (self.dim + self.block - 1)//self.block
        for name, n in (("local", self.block), ("total", self.blocks)):
            self.register_buffer(name, w.new_ones(n, n).tril(-1), persistent=False)

    def prefix(self, x):
        w = x[:, :, None] * self.W[None, :, :]
        w = F.pad(w, (0, 0, 0, self.blocks*self.block - self.dim))
        blocks = w.reshape(len(x), self.blocks, self.block, self.units)
        within = self.local @ blocks
        preceding = self.total @ blocks.sum(dim=2)
        return (within + preceding[:, :, None, :]).flatten(1, 2)[:, :self.dim]

    def forward(self, x):
        h = F.relu(self.bias + self.prefix(x))
        out = torch.bmm(h.transpose(0, 1), self.C).transpose(0, 1) + self.d
        return out[..., 0], out[..., 1]


def configure(flow, network):
    """Modify the freshly initialized flow without drawing any extra random numbers."""
    if network not in NETWORKS:
        raise ValueError(f"Unknown conditioner {network}")
    details = []
    for i, layer in enumerate(flow.layers):
        made = layer.conditioner
        cuts = boundaries(flow, i)
        info = dict(index=i, role_order=list(flow.ROLE_CYCLE_3[i % 3]), boundaries=list(cuts))
        if network == "nade":
            layer.conditioner = PrefixNADE(made)
            # The last coordinate's input vector can never reach a later output.
            info["effective_connections"] = (3*made.dim-1)*made.hidden_units
        else:
            grid = degrees(made.dim, made.hidden_units, cuts, network)
            d = torch.tensor(grid, dtype=torch.long)
            coord = torch.arange(1, made.dim+1)
            previous = coord
            count = 0
            for linear in made.hidden:
                mask = previous[None, :] <= d[:, None]
                if network == "uniform":
                    assert torch.equal(linear.mask.cpu().bool(), mask)
                else:
                    linear.set_mask(mask)
                count += int(mask.sum())
                previous = d
            mask = d[None, :] < coord.repeat(2)[:, None]
            if network == "uniform":
                assert torch.equal(made.output.mask.cpu().bool(), mask)
            else:
                made.output.set_mask(mask)
            info.update(degrees=grid, effective_connections=count + int(mask.sum()))
            # Compute the reachable input prefix for the two boundary successors.
            info["reachable"] = [dict(output=k+1, last_input=max((v for v in grid if v <= k), default=0),
                                     channels=sum(v <= k for v in grid)) for k in cuts]
        details.append(info)
    return details


def counts(net, details):
    """Effective connections exclude biases, and effective parameters include them."""
    total = sum(p.numel() for p in net.parameters() if p.requires_grad)
    nonweights = sum(p.numel() for p in net.parameters() if p.requires_grad and p.ndim == 1)
    nonweights += sum(layer.conditioner.d.numel() for layer in net.flow.layers
                      if isinstance(layer.conditioner, PrefixNADE))
    active = sum(item["effective_connections"] for item in details)
    return dict(trainable_parameters=total, effective_connections=active,
                effective_parameters=active+nonweights)
