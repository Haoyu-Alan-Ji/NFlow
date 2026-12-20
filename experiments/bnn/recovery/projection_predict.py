"""Integrate a *fixed* 500-draw posterior mean over all input columns.

For draws without a path, x=0 gives the identical contribution at every
integration point. Also use mu(0) as a fixed control for nonconstant
coefficients, whose basis functions have zero population mean. No slice
enters the population measure. The paired scramble sets are reused by all
fits of the same width.
"""
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch

from Python.bnn.model import Decoder, Layout
from . import projection_math as pm

BATCH = 2048


@lru_cache(None)
def decoder(p, device):
    layout = Layout((p, 20, 20, 1), R=2, r=(1,)*p+(2,)*40)
    return Decoder(layout, gate_type="smooth_step").to(device)


@torch.no_grad()
def mean_function(x, xi, dec, batch=BATCH):
    if xi.ndim != 2 or xi.shape[1] != dec.layout.dim:
        raise ValueError("Bad joint samples")
    keep = dec.paths(xi) > 0
    origin = dec(x.new_zeros(1, x.size(1)), xi)[:, 0]
    fixed = origin[~keep].double().sum()
    live = xi[keep]
    if len(live):
        gates = dec.by_layer(dec.events(live)["gate"])
        weights = [dec._weights(live, j).transpose(1, 2) for j in range(3)]
        pieces = []
        for block in x.split(batch):
            h = block.unsqueeze(0)
            for j, (_, bias) in enumerate(dec.layout.blocks):
                h = torch.bmm(h*gates[j][:, None, :], weights[j])
                h.add_(live[:, None, bias])
                if j < 2:
                    h.relu_()
            pieces.append((h[..., 0].sum(0, dtype=torch.float64)+fixed)/len(xi))
        out = torch.cat(pieces)
    else:
        out = fixed.expand(len(x))/len(xi)
    direct = dec(x[:25], xi).double().mean(0)
    torch.testing.assert_close(out[:25], direct, atol=2e-5, rtol=2e-5)
    return out, origin.double().mean()


def basis_gpu(psi, alpha, width=512):
    """Yield contiguous blocks of nonconstant Legendre products on one scramble."""
    p = psi.size(1)
    if p == 6:
        # Evaluate shared first and last three-dimensional factors just once.
        parts = []
        rows = torch.arange(3, device=psi.device)
        for j in (0, 3):
            powers, ix = np.unique(alpha[:, j:j+3], axis=0, return_inverse=True)
            ids = torch.as_tensor(powers, dtype=torch.long, device=psi.device)
            vals = psi[:, rows+j, ids].prod(2)
            parts.append((vals, torch.as_tensor(ix.reshape(-1), dtype=torch.long, device=psi.device)))
        (left, li), (right, ri) = parts
        for l, r in zip(li.split(width), ri.split(width)):
            yield left.index_select(1, l)*right.index_select(1, r)
    else:
        # basis_indices orders main terms by raw column, then by degree.
        yield psi[:, :, 1:].reshape(len(psi), -1)
        if len(alpha) > 10*p:
            terms = alpha[10*p:]
            i, j = np.where(terms)
            cols = torch.as_tensor(j.reshape(-1, 2), device=psi.device)
            powers = torch.as_tensor(terms[i, j].reshape(-1, 2), dtype=torch.long, device=psi.device)
            yield psi[:, cols[:, 0], powers[:, 0]]*psi[:, cols[:, 1], powers[:, 1]]


class Integral:
    def __init__(self, p, device, extend=False):
        self.p = p
        self.device = device
        self.dec = decoder(p, device)
        self.inputs = np.stack([pm.sobol(p, r) for r in range(pm.SCRAMBLES)])
        self.extend = extend
        if self.extend:
            # Continue the same eight Sobol nets from 2^14 up to 2^16 points.
            self.inputs = self.inputs[:, 2**14:]
        self.x = torch.as_tensor(self.inputs.reshape(-1, p), dtype=torch.float32, device=device)
        self.psi = torch.as_tensor(pm.orthonormal(self.inputs.reshape(-1, p)), device=device)
        self.precomputed = {}

    @torch.no_grad()
    def evaluate(self, pending):
        """All trajectories in one batch use the identical basis, ordered by column."""
        start = perf_counter()
        alpha = pending[0][0].alpha
        means, controls, truths = [], [], []
        for job, xi in pending:
            assert np.array_equal(alpha, job.alpha)
            if (job.shape, job.seed) not in self.precomputed:
                z = pm.target(job.shape, job.groups, self.inputs.reshape(-1, self.p))
                self.precomputed[(job.shape, job.seed)] = z.reshape(pm.SCRAMBLES, -1)
            truths.append(self.precomputed[job.shape, job.seed])
            draws = torch.as_tensor(xi, dtype=torch.float32, device=self.device)
            mu, origin = mean_function(self.x, draws, self.dec)
            means.append(mu.reshape(pm.SCRAMBLES, -1))
            controls.append(origin)
        means = torch.stack(means)
        controls = torch.stack(controls).reshape(-1, 1)
        coefs = []
        for r, psi in enumerate(self.psi.chunk(pm.SCRAMBLES)):
            y = means[:, r]-controls
            row = [means[:, r].mean(1, keepdim=True)]
            parts = []
            for blk, bmean in zip(psi.split(16384), y.split(16384, dim=1)):
                parts.append(torch.cat([bmean @ b for b in basis_gpu(blk, alpha)], dim=1))
            row.append(sum(parts)/len(psi))
            coefs.append(torch.cat(row, dim=1))
        coefs = torch.stack(coefs, dim=1).cpu().numpy()
        mu = means.cpu().numpy()
        err = np.square(mu-np.asarray(truths)).mean(2)
        elapsed = perf_counter()-start
        if not np.isfinite(coefs).all() or not np.isfinite(err).all():
            raise FloatingPointError("Nonfinite Legendre estimates")
        for i, (job, xi) in enumerate(pending):
            prior = 0.
            if self.extend:
                with np.load(job.path.with_name("1000.npz")) as smaller:
                    import json
                    cfg = json.loads(str(smaller["config"]))
                    assert cfg == dict(cfg, **{**job.signature, "power": 14})
                    prior = float(smaller["seconds"])
                    coefs[i] = .25*smaller["a"]+.75*coefs[i]
                    err[i] = .25*smaller["loss"]+.75*err[i]
            job.save(coefs[i], err[i], elapsed, len(pending), self.device, prior)
        print(f"{len(pending)} new projections p={self.p} in {elapsed:.2f}s", flush=True)
