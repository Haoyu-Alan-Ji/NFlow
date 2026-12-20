"""Frozen MFVB components and soft ReLU hinge starts for the first layer.

Only the estimated polynomial and independent auxiliary inputs enter the search.
A hinge's score is its gain after a joint refit on that support's separate
degree columns. All selected features are subsequently shared across heads.
"""
from functools import lru_cache
from math import comb

import numpy as np
import torch

from ..poly_transfer import basis


class Components:
    """A column for each (j, k, total degree), k=-1 for main effects.

    Keep every group with nonzero *mean* coefficients. term_group maps the
    original freeze() arrays (including active means/SDs and PIPs) into the
    grouped design; -1 labels identically zero groups. No PIP filtering.
    """

    def __init__(self, teacher):
        self.teacher = teacher
        self.intercept = float(teacher.intercept)
        self.constant = teacher.constant
        j, r, k, s = teacher.terms.T
        keys, index = np.unique(np.column_stack((j, k, r+s)), axis=0, return_inverse=True)
        index = index.ravel()
        # Sort by group size for contiguous, deterministic GPU reductions.
        count = np.bincount(index)
        active = np.unique(index[teacher.beta != 0])
        order = active[np.argsort(count[active], kind="stable")]
        self.keys = keys[order]
        ids = np.full(len(keys), -1, dtype=np.int64)
        ids[order] = np.arange(len(order))
        self.term_group = ids[index]
        self.energy = np.bincount(index, weights=teacher.beta**2)[order]
        self._idx = np.argsort(self.term_group, kind="stable")
        self._idx = self._idx[self.term_group[self._idx] >= 0]
        size, n = np.unique(count[order], return_counts=True)
        self._blocks = list(zip(size.tolist(), n.tolist()))
        self._offsets = np.cumsum(count[order]) - count[order]
        self._cache = {}

    def archive(self):
        return dict(estimated_keys=self.keys, term_group=self.term_group,
                    estimated_energy=self.energy)

    def _tensor(self, x):
        if x.device not in self._cache:
            j, r, k, s = self.teacher.terms[self._idx].T
            self._cache[x.device] = tuple(torch.as_tensor(v, device=x.device) for v in
                (j+20*r, np.maximum(k, 0)+20*s, self.teacher.beta[self._idx],
                 np.sqrt(2*np.arange(7)+1)))
        left, right, beta, scale = self._cache[x.device]
        z = x.double()/2.5
        leg = [torch.ones_like(z), z]
        for i in range(2, 7):
            leg.append(((2*i-1)*z*leg[-1] - (i-1)*leg[-2])/i)
        psi = (torch.stack(leg, 1)*scale[None, :, None]).flatten(1)
        v = psi.index_select(1, left) * psi.index_select(1, right) * beta
        parts = v.split([m*n for m, n in self._blocks], dim=1)
        return torch.cat([a.reshape(len(z), n, m).sum(-1) if m > 1 else a
                          for a, (m, n) in zip(parts, self._blocks)], dim=1)

    def values(self, x):
        """Return the raw-scale, intercept-free component matrix in float64."""
        if x.ndim != 2 or x.shape[1] != 20:
            raise ValueError("Expected the original 20 inputs")
        if self.constant:
            if torch.is_tensor(x):
                return x.new_empty((len(x), 0), dtype=torch.float64)
            return np.empty((len(x), 0))
        if torch.is_tensor(x):
            if len(x) > 2048:
                return torch.cat([self._tensor(b) for b in x.split(2048)])
            return self._tensor(x)
        idx = self._idx
        v = basis.dictionary(x, self.teacher.terms[idx]) * self.teacher.beta[idx]
        return np.add.reduceat(v, self._offsets, axis=1)


ANGLES = np.pi*np.array([1, 2, 3, 4, 5, 7, 8, 9, 10, 11])/12
DIRECTIONS = np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=1)
QUANTILES = (.025, .17, .33, .5, .67, .83, .975)
GAIN_SCALE, INPUT_SCALE = 1.5, .75
MIN_PIVOT = 1e-6  # squared residual norm of a centered, unit-norm hinge


@lru_cache(None)
def legendre_powers():
    """Coefficients in z=x/2.5 of all normalized one-variable basis functions."""
    leg = np.zeros((7, 7))
    for r in range(7):
        p = np.polynomial.legendre.leg2poly(np.eye(7)[r])
        leg[r, :len(p)] = p*np.sqrt(2*r+1)
    return leg


def homogeneous(mono):
    """Resolve pair monomials into ridge polynomials by degree, using SVD.

    mono[b,r,s] multiplies z_j**r z_k**s. Keep the constant separately.
    The minimum-norm solution uses all ten unoriented lines for each power.
    """
    ridge = np.zeros((len(mono), len(DIRECTIONS), 7))
    a, b = DIRECTIONS.T
    worst, error = 0., 0.
    for d in range(1, 7):
        rows = np.arange(d+1)
        design = np.stack([comb(d, i)*a**i*b**(d-i) for i in rows])
        target = mono[:, rows, d-rows].T
        powers, _, rank, sv = np.linalg.lstsq(design, target, rcond=None)
        if rank != d+1:
            raise ValueError("Projection powers do not span homogeneous block")
        worst = max(worst, sv[0]/sv[-1])
        error = max(error, abs(design @ powers - target).max(initial=0.))
        ridge[:, :, d] = powers.T
    if error > 1e-11*max(1., np.abs(mono).max(initial=0.)):
        raise ArithmeticError("Inexact ridge expansion")
    return ridge, mono[:, 0, 0].copy(), worst, error


def spline(poly, radius):
    """Adaptive knots on each signed ridge, in normalized projection units.

    Greedily split the interval with the largest weighted interpolation error.
    Favor sharp curvature and local extrema, retaining both affine endpoints.
    """
    grid = np.linspace(-1., 1., 129)
    values = np.polynomial.polynomial.polyval(grid, (poly * radius[:, None]**np.arange(7)).T)
    slope = np.diff(values, axis=1)
    curve = abs(np.diff(slope, axis=1))
    weight = np.ones_like(values)
    weight[:, 1:-1] += curve / np.maximum(1.e-300, curve.max(1, keepdims=True))
    weight[:, 1:-1] += (slope[:, 1:]*slope[:, :-1] < 0)
    left, right = values[:, :1], values[:, -1:]
    fit = left + (right-left)*(grid+1.)/2
    row = np.arange(len(values))
    chosen = np.zeros_like(values, dtype=bool)
    chosen[:, [0, -1]] = True
    knots = []
    for _ in QUANTILES:
        gain = abs(values-fit)*weight
        gain[chosen] = -np.inf
        ix = gain.argmax(1)
        # A numerically affine ridge needs just the exact endpoint hinge.
        # Use evenly spaced interior candidates there to avoid tied tiny gaps.
        flat = gain[row, ix] <= 1e-12*np.ptp(values, axis=1)
        if flat.any():
            alt = -abs(grid[None, :] - (len(knots)-3)/4)
            ix[flat] = np.where(chosen[flat], -np.inf, alt).argmax(1)
        knots.append(grid[ix]*radius)
        lo = np.where(chosen & (grid < grid[ix, None]), grid, -np.inf).max(1)
        hi = np.where(chosen & (grid > grid[ix, None]), grid, np.inf).min(1)
        tent = np.minimum((grid-lo[:, None])/(grid[ix]-lo)[:, None],
                          (hi[:, None]-grid)/(hi-grid[ix])[:, None]).clip(min=0.)
        fit += tent*(values[row, ix]-fit[row, ix])[:, None]
        chosen[row, ix] = True
    orientation = np.where(right[:, 0] < left[:, 0], -1., 1.)
    return np.stack(knots, 1), orientation, np.mean((values-fit)**2, axis=1)


def _curves(comp, support, strategy):
    """Construct signed main curves and pair ridge polynomials on [-1,1]^2."""
    t = comp.teacher
    j, r, k, s = t.terms.T
    term = (t.beta != 0)
    lookup = {tuple(pair): i for i, pair in enumerate(support)}
    ids = np.array([lookup[pair] for pair in zip(j[term], k[term])], dtype=int)
    leg = legendre_powers()
    mono = np.zeros((len(support), 7, 7))
    np.add.at(mono, ids, leg[r[term], :, None]*leg[s[term], None, :]*t.beta[term, None, None])
    main = np.flatnonzero(support[:, 1] < 0)
    pairs = np.flatnonzero(support[:, 1] >= 0)
    curves = {}
    diag = dict(projection_condition=0., projection_error=0.)
    if len(main):
        slopes = np.eye(20)[support[main, 0]][:, None]
        curves.update(_knots(main, slopes, mono[main, :, 0]))
    if len(pairs):
        axes = np.eye(20)[support[pairs]]
        slopes = DIRECTIONS[None, :, :] @ axes
        if strategy == "algebra":
            ridges, _, condition, err = homogeneous(mono[pairs])
            diag.update(projection_condition=condition, projection_error=err)
            curves.update(_knots(pairs, slopes, ridges.reshape(-1, 7)))
        else:
            curves.update({i: (d, None, np.ones(len(d)), np.nan)
                           for i, d in zip(pairs, slopes)})
    return curves, diag


def _knots(ids, slopes, poly):
    count = slopes.shape[1]
    radius = np.abs(slopes).sum(2).ravel()
    knots, sign, mse = spline(poly, radius)
    # Convert normalized projected cuts back to raw input units.
    return {i: (d, cut*2.5, orient, float(err.mean()))
            for i, d, cut, orient, err in zip(ids, slopes, knots.reshape(len(ids), count, -1),
                sign.reshape(-1, count), mse.reshape(-1, count))}


def _moments(x, labels, ids, curves):
    """Compute local multi-response Gram and cross-products in small batches."""
    vectors, cuts, signs, _ = zip(*(curves[i] for i in ids))
    axes = x.new_tensor(np.stack(vectors))
    proj = axes @ x.T
    if cuts[0] is None:
        knots = torch.quantile(proj, x.new_tensor(QUANTILES), dim=2).permute(1, 2, 0)
    else:
        knots = x.new_tensor(np.stack(cuts))
    # One affine hinge (with signed orientation) and +/- per interior knot.
    both = torch.ones_like(knots)
    sign = torch.cat((x.new_tensor(np.stack(signs))[:, :, None], both, -both), dim=2)
    bound = -2.5*axes.abs().sum(2, keepdim=True)
    bias = torch.cat((bound, knots, -knots), dim=2)
    directions = (axes[:, :, None, :]*sign[..., None]).flatten(1, 2)
    z = (proj[:, :, None, :]*sign[..., None] - bias[..., None]).flatten(1, 2).relu_()
    z.sub_(z.mean(2, keepdim=True))
    norm = z.norm(dim=2, keepdim=True)
    z.div_(norm.clamp_min(1e-10))
    gram = torch.bmm(z, z.transpose(1, 2))
    targets = labels.index_select(0, torch.as_tensor(ids, device=x.device))
    cross = torch.bmm(z, targets)
    return zip(gram.cpu().numpy(), cross.cpu().numpy(),
               directions.cpu().numpy(), bias.flatten(1).cpu().numpy())


def _gains(gram, cross):
    # Residualized column lengths are Schur complements of the active Gram.
    # Sum over signed degree columns on their original response scale.
    d = gram.diagonal()
    return (cross*cross).sum(1) / np.where(d > MIN_PIVOT, d, np.inf)


def select(comp, x, width, strategy):
    """Allocate hinges by maximum remaining refitted SSE reduction.

    An unvisited support's entire centered sum of squares bounds its gain.
    Only materialize its candidates if that bound can still win. A second,
    global rank check removes duplicates shared between distinct supports.
    """
    if strategy not in ("algebra", "greedy") or comp.constant:
        raise ValueError("Need a nonconstant component search")
    x = torch.as_tensor(x, dtype=torch.float64)
    support, inv = np.unique(comp.keys[:, :2], axis=0, return_inverse=True)
    inv = inv.ravel()
    curves, diag = _curves(comp, support, strategy)
    y = comp.values(x)
    y = torch.cat((y-y.mean(0), y.new_zeros(len(x), 1)), 1)
    col = np.full((len(support), 6), -1, dtype=int)
    col[inv, comp.keys[:, 2]-1] = np.arange(len(inv))
    labels = y[:, torch.as_tensor(col, device=x.device)].transpose(0, 1).contiguous()
    best = labels.square().sum((1, 2)).cpu().numpy()
    initial = best.sum()
    unvisited = np.ones(len(support), dtype=bool)
    moments, scores = {}, {}
    axes, cuts, gains, groups, pivots, rms = [], [], [], [], [], []
    orth = np.empty((width, len(x)))
    raw = x.cpu().numpy()
    while len(axes) < width:
        i = int(best.argmax())
        if best[i] <= initial*1.e-12:
            break
        if unvisited[i]:
            same = (support[:, 1] < 0) == (support[i, 1] < 0)
            ids = np.flatnonzero(same & unvisited)
            ids = ids[np.argsort(-best[ids], kind="stable")[:12]]
            for j, moment in zip(ids, _moments(x, labels, ids, curves), strict=True):
                moments[j] = moment
                scores[j] = _gains(*moment[:2])
                best[j] = scores[j].max()
                unvisited[j] = False
            continue
        gram, cross, directions, bias = moments[i]
        pick = int(scores[i].argmax())
        a = np.maximum(raw @ directions[pick] - bias[pick], 0.)
        a -= a.mean()
        q = orth[:len(axes)]
        b = a.copy()
        for _ in range(2):
            b -= (q @ b) @ q
        length = np.linalg.norm(b)
        if length**2 > MIN_PIVOT*(a @ a):
            orth[len(axes)] = b/length
            axes.append(directions[pick])
            cuts.append(bias[pick])
            gains.append(best[i]/len(x))
            groups.append(support[i])
            pivots.append(gram[pick, pick])
            rms.append(curves[i][3])
            v = gram[:, pick].copy()/gram[pick, pick]
            cross -= np.outer(v, cross[pick])
            gram -= np.outer(v, gram[pick])
            scores[i] = _gains(gram, cross)
        # Remove both selected directions and global duplicate candidates.
        gram[pick, :] = gram[:, pick] = 0.
        scores[i][pick] = 0.
        best[i] = scores[i].max()
    return dict(**diag, direction=np.asarray(axes).reshape(-1, 20), knot=np.asarray(cuts),
                gain=np.asarray(gains), support=np.asarray(groups).reshape(-1, 2),
                pivot=np.asarray(pivots), spline_mse=np.asarray(rms), nodes=len(axes),
                initial_component_mse=initial/len(x), supports_scored=len(moments))


@torch.no_grad()
def initialize(model, comp, x, strategy, noise=None):
    """Set first-layer locations only. No mask is retained for pretraining."""
    if strategy not in ("algebra", "greedy", "plain"):
        raise ValueError(strategy)
    if strategy == "plain" or comp.constant:
        return dict(nodes=0)
    width = model.layout.widths[1]
    out = select(comp, x, width, strategy)
    count = out["nodes"]
    if not count:
        return out
    loc = model.q0.loc
    x = torch.as_tensor(x, dtype=loc.dtype, device=loc.device)
    w, b = model.layout.blocks[0]
    directions = loc.new_tensor(out["direction"])
    cuts = loc.new_tensor(out["knot"])
    loc[w].view(width, 20)[:count] = GAIN_SCALE*directions
    loc[b][:count] = -GAIN_SCALE*INPUT_SCALE*cuts
    # Measure distortions from the ideal hinge using actual input and hidden
    # gates. This is a diagnostic only; never select candidates by these draws.
    if noise is not None:
        ideal = (x @ directions.T - cuts).relu() * (INPUT_SCALE*GAIN_SCALE)
        avg = torch.zeros_like(ideal, dtype=torch.float64)
        mse = avg.new_zeros(())
        for block in noise.split(32):
            xi = loc + block
            g0, g1, _ = model.decoder.by_layer(model.decoder.events(xi)["gate"])
            weights = model.decoder._weights(xi, 0)[:, :count]
            z = torch.bmm(x[None]*g0[:, None, :], weights.transpose(1, 2))
            z = (z + xi[:, None, b][:, :, :count]).relu()*g1[:, None, :count]
            avg.add_(z.sum(0, dtype=torch.float64))
            mse.add_((z-ideal).square().sum(dtype=torch.float64))
        avg.div_(len(noise))
        out.update(gated_hinge_mean_mse=float((avg-ideal).square().mean()),
                   gated_hinge_draw_mse=float(mse/(len(noise)*ideal.numel())))
    return out
