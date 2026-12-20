"""Conditional posterior guided warm-up of the raw Gaussian output layer.

The flow still samples (Z, u) jointly. Only at initialization (t=0 and
standard normal u independent of Z) is w|Z the exact conditional draw.
"""
import torch


def progress(step):
    """Use the same clock at update s and on its post-update readout."""
    if step < 0:
        raise ValueError("Negative step")
    return min(1., max(0., (step - 40) / 80))


@torch.no_grad()
def unit_(model):
    """Identical initialization for Unit and CP, including the intercept."""
    for sl in model.layout.blocks[-1]:
        model.q0.loc[sl].zero_()
        model.q0.raw_log_scale[sl].zero_()
    return model


def design(model, xi):
    """Training design H(Z), in raw output-weight order with intercept last."""
    decoder = model.decoder
    layout = model.layout
    if (model.family != "gaussian" or layout.widths[-1] != 1 or layout.groups or
            not isinstance(decoder.slab, torch.nn.Identity)):
        raise ValueError("Expected Gaussian scalar output, identity slab and outgoing gates")
    gates = decoder.by_layer(decoder.events(xi)["gate"])
    h = model.X[None].expand(len(xi), -1, -1)
    for layer, (_, bias) in enumerate(layout.blocks[:-1]):
        w = decoder._weights(xi, layer)
        h = torch.bmm(h * gates[layer][:, None, :], w.transpose(1, 2)) + xi[:, None, bias]
        h = torch.relu(h)
    h = h * gates[-1][:, None, :]
    return torch.cat((h, torch.ones_like(h[..., :1])), -1)


def _factors(model, xi):
    # Double precision here also handles nearly collinear hidden responses.
    # Only the 21 x 21 precision needs factorization. No n x n matrices.
    h = design(model, xi).double()
    ht = h.transpose(1, 2)
    eye = torch.eye(h.size(-1), device=h.device, dtype=h.dtype)
    variance = model.sigma2.double()
    precision = eye + torch.bmm(ht, h) / variance
    rhs = ht @ model.y.double().reshape(-1, 1) / variance
    r, info = torch.linalg.cholesky_ex(precision, upper=True)
    # Let the runner's nonfinite guard report a failed fit without modifying
    # its target or forcing a host synchronization at each CUDA update.
    r = r.masked_fill((info != 0)[:, None, None], float("nan"))
    center = torch.linalg.solve_triangular(r.transpose(1, 2), rhs, upper=False)
    return r, center


def _change(model, xi, logq, t, reverse):
    if torch.is_tensor(t):
        # The CUDA graph runner supplies a scalar without a host readback
        # during steps 1..119. Step 120 onward bypasses the transform.
        t = t.double()
    else:
        if not 0. <= t <= 1.:
            raise ValueError("Progress outside [0,1]")
        if t == 1.:
            return xi, logq
    w, bias = model.layout.blocks[-1]
    x = torch.cat((xi[:, w], xi[:, bias]), dim=1).double().unsqueeze(-1)
    r, center = _factors(model, xi)
    # Given Z, center = R m and T = (1-t) R^{-1} + t I is upper triangular.
    # H does not depend on x, so the full determinant equals det(T).
    diag = r.diagonal(dim1=-2, dim2=-1)
    logdet = (t + (1.-t) / diag).log().sum(1).to(logq.dtype)
    if reverse:
        eye = torch.eye(r.size(-1), device=r.device, dtype=r.dtype)
        target = torch.bmm(r, x) - (1.-t)*center
        y = torch.linalg.solve_triangular(t*r + (1.-t)*eye, target, upper=True)
        density = logq + logdet
    else:
        # Compute m + L u with one additional triangular solve.
        y = (1.-t)*torch.linalg.solve_triangular(r, center+x, upper=True) + t*x
        density = logq - logdet
    out = xi.clone()
    out[:, w] = y[:, :-1, 0].to(xi.dtype)
    out[:, bias] = y[:, -1:, 0].to(xi.dtype)
    return out, density


def transform(model, xi, logq, t):
    """Map IAF samples to model coordinates and correct the full joint density."""
    return _change(model, xi, logq, t, False)


def inverse(model, xi, logq, t):
    """Recover the IAF samples and density for numerical verification."""
    return _change(model, xi, logq, t, True)
