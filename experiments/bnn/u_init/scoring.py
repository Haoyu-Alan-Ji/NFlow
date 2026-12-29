"""Train-only crossed bin scores. Truth is used exclusively in summarize() after locking."""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
import tempfile

import numpy as np

from ..msi_bnn.common import read, write, sha

BINS = (4, 8, 12, 16)
PRIMARY = 8
REPEATS = 5
FILES = ("scores.npz", "score_info.json", "score_meta.json")
POLICY = dict(quantile="linear", side="right", ddof=0, splits=REPEATS,
              common="empirical whole-X weights, renormalized on occupied cells in both halves",
              sign="signed average", primary=PRIMARY, bins=list(BINS),
              invalid="stop on nonfinite inputs, zero response variance, or no common mass",
              seed="1500000000 + purpose * 10000 + seed", tie="random secondary order",
              indexing="zero-based arrays, one-based published ranks and variable indices")


def stream(seed, purpose):
    if int(seed) != seed or not 0 <= seed < 10000:
        raise ValueError("Expected a four-digit data or start seed")
    return 1_500_000_000 + 10_000 * purpose + int(seed)


def _rank(scores, ties):
    if not np.isfinite(scores).all():
        raise ValueError("Cannot rank nonfinite scores")
    order = np.lexsort((ties, -scores))
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(order)+1)
    return ranks


def _bin(x, k):
    cuts = np.quantile(x, np.arange(1, k)/k, axis=0, method="linear")
    # Keep equal values together, including at repeated quantiles.
    bins = np.stack([np.searchsorted(q, v, side="right") for q, v in zip(cuts.T, x.T)])
    return bins.astype(np.uint8), cuts.T.copy()


def _cell_means(codes, cells, weights):
    """Stack disjoint integer tables in one bincount for a block of columns or pairs."""
    size = len(codes) * cells
    ids = (codes + (np.arange(len(codes))*cells)[:, None]).ravel()
    count = np.bincount(ids, minlength=size).reshape(-1, cells)
    total = np.bincount(ids, weights=weights[:ids.size], minlength=size).reshape(-1, cells)
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0), count


def _cross(a, b, count, variance):
    # count is the sum of the two halves. Never substitute a zero response in an empty cell.
    valid = np.isfinite(a) & np.isfinite(b)
    n = count.sum(axis=-1)
    mass = np.where(valid, count, 0).sum(axis=-1)
    if np.any(mass == 0):
        raise ValueError("No common observed cell")
    score = np.where(valid, count*a*b, 0.).sum(axis=-1)/mass/variance
    return score, (n-mass)/n


def _one_k(x, y, seed, k, splits, chunk=80):
    n, p = x.shape
    bins, cuts = _bin(x, k)
    i, j = np.triu_indices(p, 1)
    count = len(i)
    shape = (len(splits), 2)
    means = np.empty(shape)
    m = np.empty((*shape, p, k))
    h = np.empty((*shape, count, k*k))
    s, lost_s = np.empty((len(splits), p)), np.empty((len(splits), p))
    interaction, lost_i = np.empty((len(splits), count)), np.empty((len(splits), count))
    variance = y.var(ddof=0)
    for r, halves in enumerate(splits):
        pair_count = np.empty((count, k*k), dtype=np.int32)
        marginal_count = np.zeros((p, k), dtype=np.int32)
        for half, idx in enumerate(halves):
            b = np.ascontiguousarray(bins[:, idx])
            weights = np.tile(y[idx], max(chunk, p))
            means[r, half] = y[idx].mean()
            raw, nums = _cell_means(b, k, weights)
            marginal_count += nums
            a = m[r, half] = raw-means[r, half]
            for start in range(0, count, chunk):
                block = slice(start, start+chunk)
                left, right = i[block], j[block]
                cells = b[left]*k + b[right]  # max 255 at K=16
                value, nums = _cell_means(cells, k*k, weights)
                if half == 0:
                    pair_count[block] = nums
                else:
                    pair_count[block] += nums
                residual = value.reshape(-1, k, k)
                residual -= a[left, :, None]
                residual -= a[right, None, :]
                residual -= means[r, half]
                h[r, half, block] = value
        s[r], lost_s[r] = _cross(*m[r], marginal_count, variance)
        interaction[r], lost_i[r] = _cross(*h[r], pair_count, variance)
    ties = np.random.default_rng(stream(seed, 10+k)).permutation(count)
    mties = np.random.default_rng(stream(seed, 40)).permutation(p)
    return dict(cuts=cuts, bins=bins, means=means, m=m, h=h, s=s, lost_s=lost_s,
                interaction=interaction, lost_i=lost_i, tie=ties,
                marginal_rank=_rank(s.mean(0), mties), pair_rank=_rank(interaction.mean(0), ties))


def _info(seed, margin, scores, ranks):
    p = len(margin)
    i, j = np.triu_indices(p, 1)
    top = np.argsort(ranks)[:10]
    importance = np.full(p, -np.inf)
    np.maximum.at(importance, i, scores)
    np.maximum.at(importance, j, scores)
    if not np.isfinite(importance).all() or len(top) != 10:
        raise ValueError("Incomplete pair graph")
    return dict(seed=int(seed), marginal=margin.tolist(), interaction=importance.tolist(),
                edges=np.stack([i[top], j[top]], axis=1).tolist(), weights=scores[top].tolist())


def verify(path, seed, deep=True):
    path = Path(path)
    doc = read(path/FILES[2])
    if (doc["seed"] != seed or doc["policy"] != POLICY or set(doc["files"]) != set(FILES[:2])
            or any(sha(path/k) != value for k, value in doc["files"].items()
                   if deep or k != FILES[0])):
        raise ValueError("Training score identity mismatch")
    return doc


def load(path):
    """The GPU worker reads only primary-bin scores and candidate pairs."""
    path = Path(path)
    info = read(path/FILES[1])
    verify(path, info["seed"], deep=False)
    return info


def estimate(x, y, seed, path):
    """CPU precomputation, once per X,Y. Store full halves on MSI, not in the return package."""
    x, y = np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(y, dtype=np.float64)
    if (x.ndim != 2 or len(x) % 2 or y.shape != (len(x),) or x.shape[1] < 5 or len(x) < 2 or
            not np.isfinite(x).all() or not np.isfinite(y).all() or not 0 < y.var() < np.inf):
        raise ValueError("Require finite even training samples and positive response variance")
    n, p = x.shape
    path = Path(path)
    path.mkdir(exist_ok=True, parents=True)
    obs_hash = hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
    if all((path/k).is_file() for k in FILES):
        try:
            saved = verify(path, seed)
        except (KeyError, OSError, ValueError, TypeError):
            pass
        else:
            if saved["training_sha256"] != obs_hash:
                raise ValueError("Refusing to reuse scores for different training data")
            return saved
    split_seeds = [stream(seed, r+1) for r in range(REPEATS)]
    splits = np.stack([np.random.default_rng(s).permutation(n).reshape(2, -1) for s in split_seeds])
    arrays = dict(splits=splits, pairs=np.stack(np.triu_indices(p, 1), axis=1))
    for k in BINS:
        data = _one_k(x, y, seed, k, splits)
        if k == PRIMARY:
            info = _info(seed, data["s"].mean(0), data["interaction"].mean(0), data["pair_rank"])
        arrays.update({f"{key}_{k}": value for key, value in data.items()})
    with tempfile.NamedTemporaryFile(dir=path, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez(f, **arrays)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path/FILES[0])
    write(path/FILES[1], info)
    doc = dict(seed=int(seed), n=n, p=p, training_sha256=obs_hash, policy=POLICY, variance=float(y.var()),
               split_seeds=split_seeds, files={name: sha(path/name) for name in FILES[:2]})
    write(path/FILES[2], doc)
    return doc


def _stats(x):
    return dict(n=len(x), mean=x.mean(), sd=x.std(), minimum=x.min(),
                p10=np.quantile(x, .1), median=np.median(x), p90=np.quantile(x, .9), maximum=x.max())


def summarize(items, out):
    """Post-lock only. Neither truth nor audited rankings enter estimate() or initialization."""
    from ..multistart550.datasets import SINES

    tables = dict(rankings=[], candidate_edges=[], score_distributions=[],
                  score_stability=[], score_coverage=[])
    grouped = defaultdict(list)
    for cohort, seed, path in sorted(items):
        path = Path(path)
        info = load(path)
        if info["seed"] != seed:
            raise ValueError("Misaligned candidate scores")
        with np.load(path/FILES[0], allow_pickle=False) as z:
            pairs = z["pairs"]
            ids = {tuple(ij): i for i, ij in enumerate(pairs)}
            true = np.array([ids[pair] for pair in SINES])
            tail = np.array([ids[pair] for pair in ((4, 5), (6, 7), (8, 9))])
            other = np.ones(len(pairs), dtype=bool)
            other[true] = False
            for k in BINS:
                key = dict(cohort=cohort, data_seed=seed, bins=k, primary=k==PRIMARY)
                s, scores, ls, li, mt, it, ties = (z[f"{v}_{k}"] for v in
                    ("s", "interaction", "lost_s", "lost_i", "marginal_rank", "pair_rank", "tie"))
                marginal, interaction = s.mean(0), scores.mean(0)
                order = _rank(interaction, ties)
                if (not np.array_equal(order, it) or not np.array_equal(mt, _rank(marginal,
                        np.random.default_rng(stream(seed, 40)).permutation(len(marginal))))):
                    raise ValueError("Corrupt split score ranking")
                if k == PRIMARY and info != _info(seed, marginal, interaction, it):
                    raise ValueError("Primary candidate map was changed")
                repeated = np.stack([_rank(a, ties) for a in scores])
                for var in range(10):
                    tables["rankings"].append(dict(**key, kind="marginal", i=var+1, j="",
                        tail=var>=4, rank=mt[var], score=marginal[var], split_sd=s[:, var].std(),
                        mean_lost=ls[:, var].mean()))
                for e in true:
                    i, j = pairs[e]
                    tables["rankings"].append(dict(**key, kind="interaction", i=i+1, j=j+1,
                        tail=e in tail, rank=it[e], score=interaction[e], split_sd=scores[:, e].std(),
                        mean_lost=li[:, e].mean()))
                for e in np.argsort(it)[:10]:
                    i, j = pairs[e]
                    tables["candidate_edges"].append(dict(**key, slot=it[e], i=i+1, j=j+1,
                        true_pair=e in true, tail=e in tail, score=interaction[e],
                        top10_repeats=int((repeated[:, e] <= 10).sum()),
                        mean_lost=li[:, e].mean(), **{f"score_{r+1}":v for r,v in enumerate(scores[:, e])},
                        **{f"rank_{r+1}":v for r,v in enumerate(repeated[:, e])}))
                for group, subset in (("true", true), ("tail", tail), ("other", other)):
                    tables["score_distributions"].append(dict(**key, group=group,
                        mean_lost=li[:, subset].mean(), **_stats(interaction[subset])))
                overlap = ((repeated <= 10) & (it <= 10)).sum(axis=1)/10
                for r, ranks in enumerate(repeated):
                    delta = ranks-it
                    corr = 1-6*float(np.square(delta.astype(float)).sum())/(len(it)*(len(it)**2-1))
                    tables["score_stability"].append(dict(**key, repeat=r+1,
                        overlap_top10=overlap[r], rank_correlation=corr,
                        true_top10=int((ranks[true] <= 10).sum()), tail_top10=int((ranks[tail] <= 10).sum()),
                        mean_lost_s=ls[r].mean(), max_lost_s=ls[r].max(),
                        mean_lost_i=li[r].mean(), max_lost_i=li[r].max()))
                coverage = {f"top{cut}_{group}":int((it[subset] <= cut).sum())
                            for cut in (5, 10, 20) for group, subset in (("true", true), ("tail", tail))}
                coverage.update(mean_overlap=overlap.mean(), mean_lost=li.mean())
                grouped[cohort, k].append(coverage)
                tables["score_coverage"].append(dict(**key, **coverage))
    result = {}
    for (cohort, k), rows in grouped.items():
        result.setdefault(cohort, {})[str(k)] = dict(n=len(rows),
            **{name:float(np.mean([r[name] for r in rows])) for name in rows[0]})
    for name, rows in tables.items():
        with (Path(out)/(name+".csv")).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return result
