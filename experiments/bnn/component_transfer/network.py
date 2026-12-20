"""Width-aware M50 starts, decoder and single-network reconstruction."""
from dataclasses import asdict
from functools import lru_cache

import numpy as np
import torch

from Python.bnn.model import Decoder, Layout
from ..hidden_layers import engine as h
from ..poly_transfer import starts


@lru_cache(None)
def layout(width):
    if width not in (20, 64):
        raise ValueError("Expected 20 or 64 hidden units per layer")
    return Layout((20, width, width, 1), R=2, r=(1,)*20 + (2,)*(2*width))


def settings(seed, width=20, device="cuda"):
    return dict(starts.settings(seed, device), layout=asdict(layout(width)))


@torch.no_grad()
def m50(x, y, seed, width=20, device="cuda"):
    """Initialize on the old streams, with a fan-in scale for each new block."""
    cfg = settings(seed, width, device)
    model = h.small.start_model(np.asarray(x, np.float32), np.asarray(y, np.float32), cfg)
    # Match the old M50 double-precision margin average and float32 subtraction.
    loc = model.q0.loc
    a = loc.detach().cpu().double().numpy()
    t = model.layout.J + model.layout.G
    shift = .5 - (a[model.layout.J+20:t] - a[t+1]).mean()
    loc[t+1].sub_(float(shift))
    return model


@lru_cache(None)
def decoder(width=20, device="cuda"):
    return Decoder(layout(width), gate_type="smooth_step").to(device)


def features(dec, x, xi):
    """S by M by width, including the outgoing gate on the second layer."""
    gates = dec.by_layer(dec.events(xi)["gate"])
    z = x.unsqueeze(0)
    for i, (_, b) in enumerate(dec.layout.blocks[:-1]):
        z = torch.bmm(z * gates[i][:, None, :], dec._weights(xi, i).transpose(1, 2))
        z = torch.relu(z + xi[:, None, b])
    return z * gates[-1][:, None, :]


def contributions(dec, x, xi):
    """Protected and free contributions. The unique intercept belongs to the first."""
    h2 = features(dec, x, xi)
    w, b = dec.layout.blocks[-1]
    p = h2.shape[-1] * 3 // 4
    terms = h2 * xi[:, None, w]
    return terms[:, :, :p].sum(-1) + xi[:, b], terms[:, :, p:].sum(-1)


@torch.no_grad()
def restore(x, y, seed, archive, width=20, device="cuda"):
    """Rebuild immutable buffers, then restore every trainable Gaussian and IAF tensor."""
    model = m50(x, y, seed, width, device)
    if h.fingerprint(h.as_array(model.flow.orderings)) != str(archive["order_hash"]):
        raise ValueError("Wrong flow order")
    for key, param in model.named_parameters():
        value = torch.as_tensor(archive["param." + key])
        if value.shape != param.shape:
            raise ValueError("Wrong shape for " + key)
        param.copy_(value)
    return model.eval()
