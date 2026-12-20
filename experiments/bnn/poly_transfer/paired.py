"""Paired contrasts for blind formal cases and, separately, development.

Inference uses one observation per data seed. For pooled estimates we first
average matched differences within each seed, then bootstrap entire seeds.
Oracle comparisons are outside these tables.
"""
from functools import lru_cache
import re

import numpy as np
import pandas as pd

BOOT_SEED, REPEATS = 8156401, 10_000
KEYS = ["study", "shape", "n", "seed"]
METRICS = (
    "population_r2", "population_r2_cv", "population_mse", "test_r2", "test_mse",
    "g_ge3_main", "g2_main", "g2_pair", "g4_pair", "g6_pair",
    "tpr", "fdp", "exact", "all_selected", "empty", "ap", "energy_ap",
    "pair_ap", "pair_energy_ap", "pair_tpr", "pair_fdp", "pair_exact", "fit_s",
)
LOWER = {"population_mse", "test_mse", "fdp", "all_selected", "empty", "pair_fdp", "fit_s"}

CORE = (
    "P2-P1", "P3-P1", "P3-P2", "P1-N0", "P2-N0", "P3-N0",
    "N2-N0", "N6-N0", "N2-P2", "N6-P3", "N6-N2", "N6-N2-P3+P2",
)
# First the two 2x2 designs. Remaining contrasts can also include residual
# initialization or a change in the presence of ordinary CP.
CP = (
    "N5-N3", "N4-N1", "N3-N1", "N5-N4", "N5-N3-N4+N1",
    "N9-N7", "N8-N1", "N7-N1", "N9-N8", "N9-N7-N8+N1",
    "N1-N0", "N3-N2", "N7-N6",
    "N5-N0", "N5-N1", "N5-N2", "N5-P2",
    "N9-N0", "N9-N1", "N9-N6", "N9-P3", "N9-N5",
)
TIME = ("N2-T2", "N6-T6", "T2-N0", "T6-N0")
DEV = tuple(item for p in ("P1", "P2", "P3") for item in (
    f"{p}_path-{p}_joint", f"{p}-{p}_path", f"{p}-{p}_joint"
)) + tuple(item for p, b, cp, guided in (("P2", "N2", "N3", "N5"), ("P3", "N6", "N7", "N9"))
           for item in (
               f"{p}_B1-N0", f"{p}_B2-N0", f"{p}_B2-{p}_B1",
               f"{b}-{p}_B1", f"{b}-{p}_B2", f"{p}_B1-{p}", f"{p}_B2-{p}",
               f"{guided}_train-{cp}", f"{guided}-{guided}_train",
           ))


def _points(frame, metrics):
    tables = []
    for study, rows in frame.groupby("study", sort=True):
        if study == "oracle":
            continue
        if study not in ("development", "formal"):
            raise ValueError(f"Unknown study {study}")
        by_method = {name: data.set_index(KEYS)[metrics].sort_index()
                     for name, data in rows.groupby("method")}
        for expr in CORE + CP + (TIME if study == "formal" else DEV):
            names = re.split("[+-]", expr)
            if not set(names).issubset(by_method):
                continue
            blocks = [by_method[name] for name in names]
            index = blocks[0].index
            for block in blocks[1:]:
                index = index.intersection(block.index)
            if index.empty:
                continue
            left, right, *control = (block.reindex(index) for block in blocks)
            delta = left-right
            if control:
                delta -= control[0]-control[1]
            delta = delta.add_prefix("delta_")
            delta.insert(0, "contrast", expr)
            tables.append(delta.reset_index())
    if not tables:
        return pd.DataFrame(columns=KEYS+["contrast"]+["delta_"+m for m in metrics])
    return pd.concat(tables, ignore_index=True)


@lru_cache(12)
def _weights(count):
    """Reproducible resampling indices with seeds in sorted order."""
    draws = np.random.default_rng(BOOT_SEED).integers(count, size=(REPEATS, count))
    weights = np.zeros((REPEATS, count))
    np.add.at(weights, (np.arange(REPEATS)[:, None], draws), 1.)
    return weights/count


def _summary(block, metrics):
    # Missing estimands (e.g. PIP for Ridge) stay missing. Masks are handled
    # separately so one missing quantity cannot discard a valid score.
    good = np.isfinite(block)
    counts = good.sum(0)
    out = {}
    for count in np.unique(counts):
        ix = np.flatnonzero(counts == count)
        if not count:
            for j in ix:
                out[metrics[j]+"_count"] = 0
                out.update({metrics[j]+"_"+s: np.nan for s in ("median", "mean", "wins", "lo", "hi")})
            continue
        x = np.column_stack([block[good[:, j], j] for j in ix])
        lo, hi = np.quantile(_weights(count) @ x, [.025, .975], axis=0)
        med, avg = np.median(x, axis=0), x.mean(0)
        for k, j in enumerate(ix):
            name = metrics[j]
            wins = x[:, k] < 0 if name in LOWER else x[:, k] > 0
            out.update({name+"_count": count, name+"_median": med[k], name+"_mean": avg[k],
                        name+"_wins": wins.sum(), name+"_lo": lo[k], name+"_hi": hi[k]})
    return out


def build(frame):
    """Return per-case differences and seed-level summaries with 95% mean CIs.

    shape=all pools functions and n=0 pools sample sizes. n_pairs counts
    paired conditions while n_seeds and metric_count count seed blocks.
    Wins are strict improvements (negative for LOWER), with ties kept.
    """
    if frame.duplicated(KEYS+["method"]).any():
        raise ValueError("Repeated method within the same study, shape, n and seed")
    metrics = [m for m in METRICS if m in frame]
    if "population_r2" not in metrics or frame[KEYS+["method"]].isna().any().any():
        raise ValueError("Missing case keys or primary metric")
    data = frame[KEYS+["method"]+metrics].copy()
    for name in metrics:
        col = data[name]
        if col.dtype == object:
            col = col.map(lambda x: {"True": 1., "False": 0.}.get(x, x))
        data[name] = col.astype(float)
    points = _points(data, metrics)
    summary = []
    cols = ["delta_"+m for m in metrics]
    groups = ["study", "shape", "n", "contrast"]
    for pool in ({}, {"shape": "all"}, {"n": 0}, {"shape": "all", "n": 0}):
        levels = points.assign(**pool).groupby(groups+["seed"], sort=True)
        seeds = levels[cols].mean()
        seeds["n_pairs"] = levels.size()
        for keys, block in seeds.groupby(level=groups, sort=True):
            summary.append(dict(zip(groups, keys), n_seeds=len(block), n_pairs=block.n_pairs.sum(),
                                **_summary(block[cols].to_numpy(), metrics)))
    keys = groups+["n_seeds", "n_pairs"]
    suffixes = ("count", "median", "mean", "wins", "lo", "hi")
    columns = keys+[f"{name}_{suffix}" for name in metrics for suffix in suffixes]
    return points, pd.DataFrame(summary, columns=columns)
