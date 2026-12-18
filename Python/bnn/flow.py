from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class NBase(nn.Module):
    """Diagonal Gaussian base distribution with trainable location/scale."""

    def __init__(self, dim, init_sd=0.5):
        super().__init__()
        self.dim = int(dim)
        self.init_sd = float(init_sd)
        self.loc = nn.Parameter(torch.zeros(self.dim))
        self.raw_log_scale = nn.Parameter(
            torch.full((self.dim,), math.log(self.init_sd))
        )

    def sample(self, R):
        eps = torch.randn(
            int(R), self.dim, device=self.loc.device, dtype=self.loc.dtype
        )
        log_scale = self.raw_log_scale.clamp(-5.0, 2.0)
        return self.loc[None, :] + torch.exp(log_scale)[None, :] * eps

    def log_prob(self, z):
        log_scale = self.raw_log_scale.clamp(-5.0, 2.0)[None, :]
        var = torch.exp(2.0 * log_scale)
        return -0.5 * (
            (z - self.loc[None, :]).pow(2) / var
            + 2.0 * log_scale
            + math.log(2.0 * math.pi)
        ).sum(dim=1)


class MaskedLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(int(in_features), int(out_features), bias=bias)
        self.register_buffer("mask", torch.ones(self.out_features, self.in_features))

    def set_mask(self, mask):
        mask = torch.as_tensor(mask, dtype=self.weight.dtype, device=self.mask.device)
        if mask.shape != self.weight.shape:
            raise ValueError("MADE mask shape does not match the linear layer.")
        self.mask.copy_(mask)

    def forward(self, x):
        return F.linear(x, self.weight * self.mask, self.bias)


class MADE(nn.Module):
    """Masked MLP returning one affine shift and log-scale per coordinate."""

    def __init__(self, dim, hidden_units=128, num_hidden_layers=2):
        super().__init__()
        self.dim = int(dim)
        self.hidden_units = int(hidden_units)
        self.num_hidden_layers = int(num_hidden_layers)
        if self.dim < 1 or self.hidden_units < 1 or self.num_hidden_layers < 1:
            raise ValueError("MADE dimensions must be positive.")

        layers = []
        previous = self.dim
        for _ in range(self.num_hidden_layers):
            layers.append(MaskedLinear(previous, self.hidden_units))
            previous = self.hidden_units
        self.hidden = nn.ModuleList(layers)
        self.output = MaskedLinear(previous, 2 * self.dim)
        self._set_masks()
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _hidden_degrees(self):
        if self.dim == 1:
            return torch.ones(self.hidden_units, dtype=torch.long)
        positions = torch.linspace(1, self.dim - 1, steps=self.hidden_units)
        return positions.round().long().clamp_(1, self.dim - 1)

    def _set_masks(self):
        previous_degree = torch.arange(1, self.dim + 1, dtype=torch.long)
        for layer in self.hidden:
            hidden_degree = self._hidden_degrees()
            layer.set_mask((previous_degree[None, :] <= hidden_degree[:, None]).float())
            previous_degree = hidden_degree

        output_degree = torch.arange(1, self.dim + 1, dtype=torch.long).repeat(2)
        self.output.set_mask((previous_degree[None, :] < output_degree[:, None]).float())

    def forward(self, x):
        h = x
        for layer in self.hidden:
            h = F.relu(layer(h))
        return self.output(h).chunk(2, dim=-1)


class _Reorder(torch.autograd.Function):
    """A permutation's adjoint is its inverse. No scatter or sorting is needed."""
    @staticmethod
    def forward(ctx, x, order, inverse):
        ctx.save_for_backward(inverse)
        return x.index_select(1, order)

    @staticmethod
    def backward(ctx, grad):
        return grad.index_select(1, ctx.saved_tensors[0]), None, None


class AffineIAFLayer(nn.Module):
    """One affine IAF transformation under one fixed coordinate ordering."""

    def __init__(self, dim, permutation, hidden_units=128, num_hidden_layers=2, scale_clip=2.0):
        super().__init__()
        self.dim = int(dim)
        self.scale_clip = float(scale_clip)
        if self.scale_clip <= 0:
            raise ValueError("scale_clip must be positive.")
        permutation = torch.as_tensor(permutation, dtype=torch.long)
        if permutation.numel() != self.dim or sorted(permutation.tolist()) != list(range(self.dim)):
            raise ValueError("permutation must contain every coordinate exactly once.")
        self.register_buffer("permutation", permutation)
        self.register_buffer("inverse_permutation", torch.argsort(permutation))
        self.conditioner = MADE(self.dim, hidden_units=hidden_units, num_hidden_layers=num_hidden_layers)

    def _params(self, x_permuted):
        raw_log_scale, shift = self.conditioner(x_permuted)
        log_scale = self.scale_clip * torch.tanh(raw_log_scale / self.scale_clip)
        return log_scale, shift

    def forward(self, x, return_logdet=False):
        xp = _Reorder.apply(x, self.permutation, self.inverse_permutation)
        log_scale, shift = self._params(xp)
        yp = xp * torch.exp(log_scale) + shift
        y = _Reorder.apply(yp, self.inverse_permutation, self.permutation)
        logdet = log_scale.sum(dim=1)
        return (y, logdet) if return_logdet else y

    def inverse(self, y, return_logdet=False):
        yp = y.index_select(1, self.permutation)
        xp = torch.zeros_like(yp)
        inverse_logdet = y.new_zeros(y.shape[0])
        for j in range(self.dim):
            log_scale, shift = self._params(xp)
            xp = xp.clone()
            xp[:, j] = (yp[:, j] - shift[:, j]) * torch.exp(-log_scale[:, j])
            inverse_logdet = inverse_logdet - log_scale[:, j]
        x = xp.index_select(1, self.inverse_permutation)
        return (x, inverse_logdet) if return_logdet else x


class StackedIAF(nn.Module):
    """One composite affine IAF. Cycle the three roles and permute within each."""
    ROLE_CYCLE_3 = (
        ("U", "V", "tau"),
        ("V", "tau", "U"),
        ("tau", "U", "V"),
    )

    def __init__(
        self,
        dim,
        role_indices,
        K=6,
        hidden_units=128,
        num_hidden_layers=2,
        scale_clip=2.0,
        seed=123,
        shuffle_within_role=True,
    ):
        super().__init__()
        self.dim = int(dim)
        self.K = int(K)
        self.scale_clip = float(scale_clip)
        self.seed = int(seed)
        self.shuffle_within_role = bool(shuffle_within_role)
        self.flow_type = "iaf"
        if self.dim < 1 or self.K < 1:
            raise ValueError("StackedIAF requires dim >= 1 and K >= 1.")

        self.role_indices = {
            str(role): tuple(int(i) for i in indices)
            for role, indices in role_indices.items()
        }
        self._validate_roles()
        orderings = self._make_orderings()
        self.register_buffer("orderings", torch.stack(orderings, dim=0))
        self.layers = nn.ModuleList([
            AffineIAFLayer(
                self.dim,
                permutation=order,
                hidden_units=hidden_units,
                num_hidden_layers=num_hidden_layers,
                scale_clip=self.scale_clip,
            )
            for order in orderings
        ])

    def _validate_roles(self):
        required = {"U", "V", "tau"}
        if set(self.role_indices) != required:
            raise ValueError("role_indices must contain exactly U, V, and tau.")
        all_indices = [i for role in ("U", "V", "tau") for i in self.role_indices[role]]
        if sorted(all_indices) != list(range(self.dim)):
            raise ValueError("role_indices must cover 0,...,dim-1 exactly once.")

    @staticmethod
    def _stable_role_code(role):
        return sum((i + 1) * ord(ch) for i, ch in enumerate(role))

    def _role_block(self, role, layer_id):
        indices = torch.as_tensor(self.role_indices[role], dtype=torch.long)
        if not self.shuffle_within_role or indices.numel() <= 1:
            return indices
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed + 100003 * (layer_id + 1) + self._stable_role_code(role))
        return indices.index_select(0, torch.randperm(indices.numel(), generator=generator))

    def _make_orderings(self):
        orderings = []
        for layer_id in range(self.K):
            role_order = self.ROLE_CYCLE_3[layer_id % len(self.ROLE_CYCLE_3)]
            orderings.append(torch.cat([self._role_block(role, layer_id) for role in role_order]))
        return orderings

    def forward(self, x, return_logdet=False):
        z = x
        total = x.new_zeros(x.shape[0])
        for layer in self.layers:
            z, logdet = layer(z, return_logdet=True)
            total = total + logdet
        return (z, total) if return_logdet else z

    def inverse(self, z, return_logdet=False):
        x = z
        total = z.new_zeros(z.shape[0])
        for layer in reversed(self.layers):
            x, logdet = layer.inverse(x, return_logdet=True)
            total = total + logdet
        return (x, total) if return_logdet else x
