"""Seed-cluster inference for the held-out B signal, conditional on success on A."""
from collections import Counter
import math
import numpy as np

from .selection import RULE, unit, mean, valid_number

# All contrasts are signed so positive R² differences favor the first change.
CONTRASTS = {
    "primary": {"new_smooth": 1, "old_requ": -1},
    "gate_old": {"old_smooth": 1, "old_requ": -1},
    "gate_new": {"new_smooth": 1, "new_requ": -1},
    "training_requ": {"new_requ": 1, "old_requ": -1},
    "training_smooth": {"new_smooth": 1, "old_smooth": -1},
    "interaction": {"new_smooth": 1, "new_requ": -1, "old_smooth": -1, "old_requ": 1},
}
STRUCTURE = ("fp", "fn", "tpr", "fpr", "first4_recall", "last6_recall",
             "h1", "h2", "dparam", "network_density", "path_density", "no_path")
METRICS = ("r2", "mse", *STRUCTURE)
FLAGS = ("all_selected", "empty", "near_constant", "nonfinite")


def counts(n_datasets, stage):
    """One draw of dataset multiplicities per resample, shared by every arm and both repeats."""
    # All four development stages reuse the same eight datasets and the same resampling.
    offset = {"confirm": 1, "transfer": 2}.get(stage, 0)
    rng = np.random.default_rng(RULE["bootstrap_seed"]+offset)
    return rng.multinomial(n_datasets, np.full(n_datasets, 1/n_datasets), size=RULE["bootstrap"])


def _value(row, metric):
    val = row.get(metric)
    if metric in ("r2", "mse") and row.get("b_error"):
        return np.nan
    return float(val) if valid_number(val) else np.nan


def interval(draws, datasets):
    finite = draws[np.isfinite(draws)]
    n = len(finite)
    if datasets < 2 or n < 2:
        return dict(lo=None, hi=None, valid=n, coverage="insufficient")
    lo, hi = np.quantile(finite, [.025, .975])
    return dict(lo=float(lo), hi=float(hi), valid=n,
                coverage="sparse" if datasets < RULE["low_coverage_datasets"] else "ok")


def estimate(values, mask, weights):
    """Run-weighted ratio of totals. A missing target invalidates the whole estimand."""
    values = np.asarray(values, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0 or not np.isfinite(values[mask]).all():
        return None, np.full(len(weights), np.nan)
    n = mask.reshape(-1, 2).sum(axis=1)
    sums = np.where(mask, values, 0.).reshape(-1, 2).sum(axis=1)
    denom = weights @ n
    draws = np.divide(np.einsum("ij,j->i", weights, sums), denom, where=denom > 0,
                      out=np.full(len(weights), np.nan))
    return mean(values[mask]), draws


def _sd(numbers):
    return float(np.std(numbers, ddof=1)) if len(numbers) >= 2 else None


def _cost(block):
    seconds = [row.get("train_s") for row in block]
    actual = [row.get("actual_train_s") for row in block]
    memory = [row["peak_gpu_mb"] for row in block if valid_number(row.get("peak_gpu_mb"))]
    return dict(train_s_mean=mean(seconds), actual_train_s_mean=mean(actual),
                train_s_known=sum(map(valid_number, seconds)),
                peak_gpu_mb_max=max(memory, default=None), peak_gpu_mb_mean=mean(memory))


def summarize(stage, key, cfg, block, weights):
    method, readout = key
    ok = np.asarray([bool(row["success"]) for row in block])
    successes = [row for row in block if row["success"]]
    ndata = int(ok.reshape(-1, 2).any(axis=1).sum())
    affected = sum(bool(row.get("b_error")) for row in block)
    row = dict(stage=stage, method=method, readout=readout, **cfg, n=len(successes),
               planned=len(block), rate=len(successes)/len(block), datasets=ndata, planned_datasets=len(block)//2,
               b_error_count=affected, b_error_success=sum(bool(r.get("b_error")) for r in successes),
               **_cost(block))
    for flag in FLAGS:
        observed = [r[flag] for r in block if r.get(flag) is not None]
        row[flag+"_n"] = len(observed)
        row[flag+"_count"] = sum(bool(x) for x in observed)
    for name in METRICS:
        numbers = np.array([_value(r, name) for r in block])
        row[name+"_n"] = int((ok & np.isfinite(numbers)).sum())
        row[name] = mean(numbers[ok])
        if name == "r2":
            avg, boot = estimate(numbers, ok, weights)
            interval_info = interval(boot, ndata)
            row.update(r2_sd=_sd(numbers[ok]) if avg is not None else None,
                       r2_median=float(np.median(numbers[ok])) if avg is not None else None,
                       r2_lo=interval_info["lo"], r2_hi=interval_info["hi"],
                       bootstrap_n=len(weights), bootstrap_valid=interval_info["valid"],
                       coverage=interval_info["coverage"])
            row["negative_b_count"] = int((numbers < 0).sum())
    # Input and hidden selection among all numerically measurable runs, separately from A successes.
    for name in STRUCTURE:
        observed = [r[name] for r in block if valid_number(r.get(name))]
        row[name+"_observed_n"] = len(observed)
        row[name+"_observed_mean"] = mean(observed)
    return row


def history_row(stage, key, block):
    """Secondary historical nonnegative-R² convention. It never enters the selector."""
    finite = [r for r in block if not r.get("b_error") and valid_number(r.get("r2"))]
    positive = [r for r in finite if r["r2"] >= 0]
    return dict(stage=stage, method=key[0], readout=key[1], planned=len(block), finite=len(finite),
                nonnegative=len(positive), r2=mean(r["r2"] for r in positive),
                fp=mean(r.get("fp") for r in positive),
                median_all_finite=float(np.median([r["r2"] for r in finite])) if finite else None)


def failures(stage, key, block):
    reasons = [r.get("reason") or "unspecified" for r in block if not r["success"]]
    b_errors = [str(r["b_error"]) for r in block if r.get("b_error")]
    for label, values in (("model", reasons), ("B", b_errors)):
        for detail, n in sorted(Counter(values).items()):
            yield dict(stage=stage, method=key[0], readout=key[1], kind=label, reason=detail, n=n)


def _valid_difference(mask, values, index):
    return bool(mask[index] and np.isfinite(values[index]))


def compare(stage, groups, weights):
    """All methods are aligned by dataset and repetition before drawing bootstrap clusters."""
    arms = {key[0]: block for key, block in groups.items()}
    base = arms["old_requ"]
    identifiers = [unit(r) for r in base]
    if any([unit(r) for r in rows] != identifiers for rows in arms.values()):
        raise ValueError("Formal comparisons require the same ordered data and training repetitions")
    success = {name: np.array([bool(r["success"]) for r in rows]) for name, rows in arms.items()}
    values = {(m, k): np.array([_value(r, k) for r in rows]) for m, rows in arms.items() for k in METRICS}
    own = {(m, k): estimate(x, success[m], weights) for (m, k), x in values.items()}
    differences, stats = [], []
    for contrast, terms in CONTRASTS.items():
        common = np.logical_and.reduce([success[m] for m in terms])
        n_common = int(common.sum())
        n_common_sets = int(common.reshape(-1, 2).any(axis=1).sum())
        least_sets = min(int(success[m].reshape(-1, 2).any(axis=1).sum()) for m in terms)
        obs = [dict(stage=stage, contrast=contrast, seed=s, rep=r, common=bool(common[i]),
                    **{m+"_success": bool(mask[i]) for m, mask in success.items()})
               for i, (s, r) in enumerate(identifiers)]
        for metric in METRICS:
            diff = sum(sign*values[m, metric] for m, sign in terms.items())
            for i, row in enumerate(obs):
                row["d_"+metric] = float(diff[i]) if _valid_difference(common, diff, i) else None
            common_effect, common_draws = estimate(diff, common, weights)
            available = all(own[m, metric][0] is not None for m in terms)
            effect = math.fsum(sign*own[m, metric][0] for m, sign in terms.items()) if available else None
            own_draws = sum(sign*own[m, metric][1] for m, sign in terms.items())
            cci = interval(common_draws, n_common_sets)
            oci = interval(own_draws, least_sets)
            stats.append(dict(stage=stage, contrast=contrast, metric=metric,
                              planned=len(base), bootstrap_n=len(weights), own=effect,
                              own_lo=oci["lo"], own_hi=oci["hi"], own_valid=oci["valid"],
                              own_min_datasets=least_sets, own_coverage=oci["coverage"],
                              common_n=n_common, common_datasets=n_common_sets, common=common_effect,
                              common_lo=cci["lo"], common_hi=cci["hi"], common_valid=cci["valid"],
                              common_coverage=cci["coverage"],
                              **{k+"_n": int(mask.sum()) for k, mask in success.items()}))
        differences.extend(obs)
    return differences, stats
