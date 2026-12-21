"""Exact structural zeros in the six original MADEs, in strips of 16 units.

The original masks are monotone along the ordered latent axis. For the
input map accumulate the products of disjoint input slices. For the output
map concatenate disjoint output slices. Only all-zero rectangles disappear.
Diagonal tiles retain the original elementwise masks. No latent truncation.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Tile(nn.Module):
    def __init__(self, weight, mask):
        super().__init__()
        self.register_buffer("mask", mask.bool().contiguous(), persistent=False)
        self.weight = nn.Parameter((weight * mask).contiguous())

    def forward(self, x):
        return F.linear(x, self.weight * self.mask)


class Strips(nn.Module):
    def __init__(self, layer, output, size=16):
        super().__init__()
        self.bias = layer.bias
        self.output = output
        self.tiles = nn.ModuleList()
        self.spans = []
        w, mask = layer.weight.detach(), layer.mask
        if output:
            # Adjacent columns of each row contain log scale and shift.
            w = torch.stack(w.chunk(2), dim=1)
            mask = torch.stack(mask.chunk(2), dim=1)
            d, _, h = w.shape
        else:
            h, d = w.shape
        left = 0
        for start in range(0, h, size):
            stop = min(start + size, h)
            if output:
                end = d if stop == h else d - int(mask[:, 0, stop].sum())
                a = w[left:end, :, :stop].reshape(-1, stop)
                b = mask[left:end, :, :stop].reshape(-1, stop)
            else:
                end = d if stop == h else int(mask[stop-1].sum())
                a, b = w[start:, left:end], mask[start:, left:end]
            self.tiles.append(Tile(a, b))
            self.spans.append(end-left)
            left = end
        if sum(int(tile.mask.sum()) for tile in self.tiles) != int(mask.sum()):
            raise AssertionError("An active connection was lost")

    def forward(self, x):
        if self.output:
            a = [tile(x[:, :tile.weight.shape[1]]) for tile in self.tiles]
            logits = torch.cat(a, dim=1).view(len(x), -1, 2).transpose(1, 2)
            return logits.flatten(1) + self.bias
        parts = x.split(self.spans, dim=1)
        out = self.tiles[0](parts[0])
        for tile, part in zip(self.tiles[1:], parts[1:]):
            out = out + F.pad(tile(part), (out.shape[1]-tile.weight.shape[0], 0))
        return out + self.bias


@torch.no_grad()
def pack(flow):
    """Run on CPU before device transfer. The untouched 128x128 mask stays dense."""
    for layer in flow.layers:
        net = layer.conditioner
        net.hidden[0] = Strips(net.hidden[0], False)
        net.output = Strips(net.output, True)
    return flow
