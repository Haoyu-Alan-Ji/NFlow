"""Change only the first-layer U location, after the shared depth-study template."""
from functools import lru_cache
from itertools import combinations
import math

import numpy as np
import torch

from .scoring import stream
from .design import STRENGTHS as ALPHAS

PERMUTATIONS = ("U1", "U2", "U3", "U5")
MAX_SWAPS = 40


def _rng(run_seed, purpose):
    return np.random.default_rng(stream(run_seed, purpose))


def shuffle(edges, run_seed):
    """Simple graph realization minimizing shared edges exactly, with label-blind tie-breaking.

    Eliminate a maximum-degree vertex and enumerate its possible remaining neighbors.
    At the first feasible overlap budget the minimum is attained. Only endpoints and
    degrees enter this search. Shared edges retain their original slot and weight.
    """
    rng = _rng(run_seed, 43)
    original = [tuple(sorted(map(int, e))) for e in edges]
    old = set(original)
    if len(old) != len(edges) or any(i == j for i, j in old):
        raise ValueError("A simple graph is required")
    nodes, degree = np.unique(original, return_counts=True)
    order = rng.permutation(len(nodes))
    nodes = nodes[order].tolist()
    initial = tuple(degree[order].tolist())
    neighbors = [{j for j, b in enumerate(nodes) if tuple(sorted((a, b))) in old} for a in nodes]

    @lru_cache(maxsize=None)
    def solve(state, budget):
        active = sorted((i for i, x in enumerate(state) if x), key=lambda i: -state[i])
        if not active:
            return ()
        pivot = active[0]
        d = state[pivot]
        if d >= len(active):
            return None
        forced = [max(0, state[i]-sum(i != j and j not in neighbors[i] for j in active))
                  for i in active]
        if max(forced) > budget or sum(forced) > 2*budget:
            return None
        new = [i for i in active[1:] if i not in neighbors[pivot]]
        shared = [i for i in active[1:] if i in neighbors[pivot]]
        for keep in range(max(0, d-len(new)), min(len(shared), d, budget)+1):
            for first in combinations(new, d-keep):
                for last in combinations(shared, keep):
                    residual = list(state)
                    residual[pivot] = 0
                    for j in first+last:
                        residual[j] -= 1
                    tail = solve(tuple(residual), budget-keep)
                    if tail is not None:
                        front = tuple(tuple(sorted((nodes[pivot], nodes[j]))) for j in first+last)
                        return front+tail
        return None

    for budget in range(len(original)+1):
        result = solve(initial, budget)
        if result is not None:
            break
    if result is None:
        raise ArithmeticError("The original graph is always feasible")
    keep = set(result) & old
    replacement = [e for e in result if e not in keep]
    rng.shuffle(replacement)
    graph = np.array([e if e in keep else replacement.pop() for e in original], dtype=np.int64)
    if (len(keep) != budget or len(set(result)) != len(original) or
            not np.array_equal(np.sort(graph.ravel()), np.sort(np.ravel(original)))):
        raise ArithmeticError("Invalid degree-preserving graph")
    return graph


def template(p, hidden, edges, run_seed):
    """Generate all three graphs and alignment even for U0, without touching training RNG."""
    slots = len(edges)
    if slots != 10 or hidden != 2*slots:
        raise ValueError("Expected 10 edges and 20 first-layer neurons")
    i, j = np.triu_indices(p, 1)
    sample = _rng(run_seed, 44).choice(len(i), slots, replace=False)
    random = np.column_stack((i[sample], j[sample]))
    rows = _rng(run_seed, 45).permutation(hidden)[:slots]
    rng = _rng(run_seed, 46)
    signs = rng.choice([-1, 1], size=slots)
    parity = rng.permutation(np.tile([-1, 1], slots//2))
    return shuffle(edges, run_seed), random, rows, np.column_stack((signs, signs*parity))


def _common(m):
    a = np.abs(m)
    return np.minimum(a[:, :, None], a[:, None, :]).max(axis=0)


def objective(m, edges, weights):
    i, j = np.asarray(edges).T
    return float(np.sum(np.asarray(weights)*np.minimum(np.abs(m[:, i]), np.abs(m[:, j])).max(0)))


def _energy_order(m, scores, data_seed, run_seed):
    p = m.shape[1]
    location = np.lexsort((_rng(data_seed, 40).permutation(p), -np.asarray(scores)))
    sources = np.lexsort((_rng(run_seed, 41).permutation(p), -np.square(m).sum(0)))
    permutation = np.empty(p, dtype=int)
    permutation[location] = sources
    return permutation


def optimize(m, edges, weights, run_seed):
    """One greedy allocation and up to 40 steepest improving global column swaps."""
    p = m.shape[1]
    rng = _rng(run_seed, 42)
    sources = rng.permutation(p)
    targets = rng.permutation(p)
    b = _common(m)
    pi = np.full(p, -1)
    available = np.ones(p, dtype=bool)
    for (i, j), weight in zip(edges, weights, strict=True):
        if pi[i] != -1 and pi[j] != -1:
            continue
        free = sources[available[sources]]
        if pi[i] == pi[j] == -1:
            scores = weight*b[np.ix_(free, free)]
            np.fill_diagonal(scores, -np.inf)
            r, s = np.unravel_index(np.argmax(scores), scores.shape)
            pi[i], pi[j] = free[r], free[s]
        else:
            if pi[j] != -1:
                i, j = j, i
            pi[j] = free[np.argmax(weight*b[pi[i], free])]
        available[pi[i]] = available[pi[j]] = False
    active = targets[pi[targets] >= 0]
    retain = (pi < 0) & available
    pi[retain] = np.flatnonzero(retain)
    available[retain] = False
    pi[targets[pi[targets] < 0]] = sources[available[sources]]
    left, right = np.asarray(edges).T

    def value(current):
        return float(np.sum(weights*b[current[left], current[right]]))

    baseline = np.arange(p)
    if value(pi) <= value(baseline):
        pi = baseline
    # Swaps with two inactive endpoints cannot improve this objective.
    a, c = np.repeat(active, p), np.tile(targets, len(active))
    swapped = np.where(edges == a[:, None, None], c[:, None, None],
                       np.where(edges == c[:, None, None], a[:, None, None], edges))
    accepted = 0
    for _ in range(MAX_SWAPS):
        le, ri = pi[swapped].transpose(2, 0, 1)
        scores = (weights*b[le, ri]).sum(1)
        best = int(scores.argmax())
        if scores[best] <= value(pi)+1.e-15:
            break
        i, j = a[best], c[best]
        pi[i], pi[j] = pi[j], pi[i]
        accepted += 1
    return pi, accepted


def direct(m, edges, rows, signs, alpha, run_seed):
    """Rotate selected rows to a fixed signed energy share, retaining orthogonal residuals."""
    guided = m.copy()
    zero, fallback = [], []
    rng = _rng(run_seed, 47)
    for (i, j), node, sign in zip(edges, rows, signs, strict=True):
        w = m[node]
        norm = np.linalg.norm(w)
        if norm == 0:
            zero.append(int(node))
            continue
        d = np.zeros_like(w)
        d[[i, j]] = sign / math.sqrt(2)
        residual = w - np.dot(w, d)*d
        if np.linalg.norm(residual) <= 1.e-12*norm:
            fallback.append(int(node))
            v = rng.normal(size=len(w))
            residual = v - np.dot(v, d)*d
        residual /= np.linalg.norm(residual)
        guided[node] = norm*(math.sqrt(1-alpha)*residual + math.sqrt(alpha)*d)
    return guided, zero, fallback


def _kl(net):
    logsd = net.q0.raw_log_scale.double().clamp(-5., 2.)
    return float(.5*(net.q0.loc.double().square()+(2*logsd).exp()-1-2*logsd).sum())


@torch.no_grad()
def apply(net, info, run_seed, u, alpha):
    """Assign original columns to physical inputs or rotate rows. All graph indices are zero-based."""
    if tuple(net.layout.widths) != (200, 20, 40, 1):
        raise ValueError("Data initialization is restricted to the oscillatory 20x40 network")
    p, hidden = net.layout.widths[:2]
    sl = net.layout.blocks[0][0]
    if (sl.start, sl.stop) != (1, 1+p*hidden):
        raise ValueError("Expected U1 after the output intercept")
    if (u not in ("U0", *PERMUTATIONS, *ALPHAS, "U6", "U7") or
            (alpha not in ALPHAS.values() if u in ("U6", "U7") else alpha != ALPHAS.get(u, 0.))):
        raise ValueError("Invalid U recipe or alpha")
    edges = np.asarray(info["edges"], dtype=int)
    weights = np.asarray(info["weights"], dtype=float)
    if (edges.shape != (10, 2) or weights.shape != (10,) or np.any(edges < 0)
            or np.any(edges >= p) or np.any(edges[:, 0] >= edges[:, 1])
            or not np.isfinite(weights).all()):
        raise ValueError("Invalid candidate graph")
    shuffled, random, rows, signs = template(p, hidden, edges, run_seed)
    applied = shuffled if u in ("U5", "U7") else random if u == "U6" else edges
    shared = sorted(set(map(tuple, shuffled)) & set(map(tuple, edges)))
    block = net.q0.loc[sl].view(hidden, p)
    m = block.detach().double().cpu().numpy().copy()
    before = _kl(net)
    zero, fallback, swaps = [], [], 0
    pi = np.arange(p)
    directed = u in (*ALPHAS, "U6", "U7")
    if u in ("U1", "U2"):
        values = info["marginal" if u=="U1" else "interaction"]
        if len(values) != p or not np.isfinite(values).all():
            raise ValueError("Invalid marginal or interaction importance")
        pi = _energy_order(m, values, info["seed"], run_seed)
    elif u in ("U3", "U5"):
        pi, swaps = optimize(m, applied, weights, run_seed)
    if directed:
        updated, zero, fallback = direct(m, applied, rows, signs, alpha, run_seed)
    else:
        updated = m[:, pi]
    if u != "U0":
        block.copy_(torch.as_tensor(updated, device=block.device, dtype=block.dtype))
    # Measure the actual stored float32 parameters after rounding.
    new = block.detach().double().cpu().numpy()
    after = _kl(net)
    norm = np.linalg.norm(m, axis=1)
    row_error = float(np.max(np.abs(norm-np.linalg.norm(new, axis=1))))
    gram_error = float(np.max(np.abs(m@m.T-new@new.T)))
    sv_error = float(np.max(np.abs(np.linalg.svd(new, compute_uv=False)-np.linalg.svd(m, compute_uv=False))))
    objective_start = objective(m, applied, weights)
    objective_end = objective(new, applied, weights)
    energy_error = None
    if directed:
        unmodified = np.ones(hidden, dtype=bool)
        unmodified[rows] = False
        selected = new[rows[:, None], applied]
        projection2 = np.square((selected*signs).sum(axis=1))/2
        energy = np.square(new[rows]).sum(axis=1)
        shares = projection2[energy > 0]/energy[energy > 0]
        energy_error = float(np.max(np.abs(shares-alpha), initial=0.))
        if not np.array_equal(m[unmodified], new[unmodified]) or energy_error > 1.e-6:
            raise ArithmeticError("Directional energy or untouched neuron check failed")
    elif (not np.array_equal(np.sort(pi), np.arange(p)) or not np.array_equal(m[:, pi], new)
          or gram_error > 1.e-10 or sv_error > 1.e-10 or
          (u in ("U3", "U5") and objective_end < objective_start-1.e-14)):
        raise ArithmeticError("Invalid global column assignment")
    if row_error > 1.e-6 or not math.isclose(before, after, abs_tol=1.e-6, rel_tol=1.e-10):
        raise ArithmeticError("Row norm or analytic KL changed")
    return dict(u=u, alpha=float(alpha), edges=edges.tolist(), weights=weights.tolist(),
                rows=rows.tolist(), signs=signs.tolist(), shuffled=shuffled.tolist(),
                random=random.tolist(), applied_edges=applied.tolist(), overlap=len(shared)/len(edges),
                unchanged_edges=[[int(i), int(j)] for i, j in shared],
                permutation=None if directed else pi.tolist(), swaps=swaps, swap_limit=MAX_SWAPS,
                objective_start=objective_start, objective_end=objective_end,
                kl_before=before, kl_after=after, row_error=row_error, energy_error=energy_error,
                gram_error=gram_error, sv_error=sv_error, zero_rows=zero, fallback_rows=fallback)
