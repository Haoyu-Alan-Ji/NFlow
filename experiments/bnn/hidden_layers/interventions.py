"""Short interventions applied only to updates 41–120 and their paired readouts."""
from copy import deepcopy

import torch


OPEN = {"Open1": (1,), "Open2": (2,), "Open12": (1, 2)}


def latent(model, eps):
    """Replay known standard normals through q0 and the entire IAF."""
    q = model.q0
    z = q.loc[None] + q.raw_log_scale.clamp(-5., 2.).exp()[None] * eps
    return model.flow(z)


def forward(model, X, xi, gate):
    """Same multiplication order as Decoder.forward, with specified outgoing gates."""
    decoder = model.decoder
    if not decoder.dense_nodes or model.layout.groups:
        raise ValueError("Expected only the dense outgoing node groups")
    layers = decoder.by_layer(gate)
    s = decoder._slabs(xi)
    h = X[None].expand(len(xi), -1, -1)
    for l, (_, bias) in enumerate(model.layout.blocks):
        h = h * layers[l][:, None, :]
        h = torch.bmm(h, decoder._weights(s, l).transpose(1, 2)) + s[:, None, bias]
        if l < len(layers)-1:
            h = h.relu()
    return h[..., 0]


class Intervention:
    """Construct after step 40. The caller decides when to apply and release it."""

    def __init__(self, model, branch, seed):
        if model.layout.widths[-1] != 1 or len(model.layout.blocks) != 3:
            raise ValueError("Expected two hidden layers and scalar output")
        self.branch = branch
        if branch == "Hold40":
            self.reference_model = deepcopy(model).eval().requires_grad_(False)
            self.reference_model.zero_grad(set_to_none=True)
        elif branch == "Cap40":
            gen = torch.Generator(device=model.X.device).manual_seed(seed)
            self.reference = torch.randn(128, model.layout.dim, generator=gen,
                                         dtype=model.X.dtype, device=model.X.device)
            self.weights = tuple(w for w, _ in model.layout.blocks)
            self.counts = model.X.new_tensor([w.stop-w.start for w in self.weights])
            with torch.no_grad():
                _, self.anchor = self.moments(model)
                if (self.anchor <= 0).any():
                    raise FloatingPointError(f"Invalid step-40 Cap40 anchor {self.anchor}")
        elif branch not in OPEN:
            raise ValueError(branch)

    def moments(self, model):
        """Fixed reference noise, current differentiable post-IAF means and RMS SDs."""
        ref = latent(model, self.reference)
        stats = [torch.var_mean(ref[:, w], dim=0, correction=0) for w in self.weights]
        scales = torch.stack([var.mean() for var, _ in stats]).sqrt()
        if not torch.isfinite(scales).all():
            raise FloatingPointError(f"Nonfinite Cap40 reference scales {scales}")
        return tuple(mu for _, mu in stats), scales

    def _cap(self, model, xi, logq):
        means, scales = self.moments(model)
        ratio = self.anchor / scales.clamp_min(torch.finfo(scales.dtype).tiny)
        # At equality choose the identity branch, including its gradient.
        c = torch.where(ratio < 1, ratio, torch.ones_like(ratio))
        used = xi.clone()
        for w, mu, a in zip(self.weights, means, c.unbind()):
            used[:, w] = torch.where(a < 1, mu + a * (xi[:, w]-mu), xi[:, w])
        # Given the fixed reference sample this affine map has a diagonal
        # Jacobian in xi. Biases, V and tau have unit Jacobian entries.
        return used, logq - (self.counts * c.log()).sum(), c

    def apply(self, model, eps, xi, logq):
        """Return latents, log density, continuous gates, structural events and scales."""
        events = model.decoder.events(xi)
        gate, active = events["gate"], events["active"]
        c = xi.new_ones(3)
        if self.branch == "Cap40":
            xi, logq, c = self._cap(model, xi, logq)
        elif self.branch == "Hold40":
            with torch.no_grad():
                ref = self.reference_model
                old = ref.decoder.events(latent(ref, eps))
            p = model.layout.widths[0]
            gate = torch.cat((gate[:, :p], old["gate"][:, p:]), dim=1)
            active = torch.cat((active[:, :p], old["active"][:, p:]), dim=1)
        else:
            gate, active = gate.clone(), active.clone()
            for layer in OPEN[self.branch]:
                start = sum(model.layout.widths[:layer])
                stop = start + model.layout.widths[layer]
                gate[:, start:stop] = 1.
                active[:, start:stop] = True
        return xi, logq, gate, active, c
