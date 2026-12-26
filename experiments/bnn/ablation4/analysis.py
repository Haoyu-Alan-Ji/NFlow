"""A-only choices, then independent B scoring for the four-method ablation."""
import csv
import io
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import report
from .protocol import METHODS, SEEDS


METRICS = ("r2", "tpr", "fpr", "path_sparsity_pct")
BINS = ("bin_00_01", "bin_01_02", "bin_02_03", "bin_03_04", "bin_04_10")
CATEGORIES = ("unscorable", "nonpositive", "missing_structure", "full_open", "no_route", "kept")
BOOTSTRAPS = 10000
BOOT_SEED = 4990400


def _method(m):
    return dict(method=int(m), model=METHODS[m], ordering="Ordinary" if m < 3 else "Role-aware",
                mask="Single-channel role-boundary" if m == 4 else "Uniform")


def _index(rows, pilot):
    lookup = {}
    for row in rows:
        key = row["method"], row["seed"]
        if key in lookup:
            raise ValueError(f"duplicate ablation fit {key}")
        lookup[key] = row
    seeds = sorted({s for m, s in lookup})
    if pilot:
        if len(seeds) != 1 or seeds[0] in SEEDS:
            raise ValueError("pilot requires one non-study seed")
    elif seeds != list(SEEDS):
        raise ValueError("incomplete ablation seed range")
    if set(lookup) != {(m, s) for m in METHODS for s in seeds}:
        raise ValueError("expected four distinct fits per seed")
    return lookup, seeds


def group(seed, width):
    if width not in (5, 10) or seed not in SEEDS:
        raise ValueError((seed, width))
    return 1 + (seed - 400) // width


def _groups(seeds, width):
    for start in range(0, len(seeds), width):
        yield 1 + start // width, seeds[start:start + width]


def _regression(row, part, pilot):
    """Unrounded sums of squares with the train mean for A and signal mean for B."""
    ret = dict(score=None, sd=None, base=None, sse=None, error="")
    if row["steps"] != (16 if pilot else 2000):
        return dict(ret, error="incomplete_training")
    if row["numeric_failure"]:
        return dict(ret, error="numerical_failure")
    truth, pred = row.get(part), row.get("pred_" + part)
    if truth is None or pred is None:
        return dict(ret, error="missing_vector")
    y, p = np.asarray(truth, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    if y.ndim != 1 or not y.size or p.shape != y.shape:
        return dict(ret, error="invalid_shape")
    if not np.isfinite(y).all():
        return dict(ret, error="nonfinite_truth")
    if not np.isfinite(p).all():
        return dict(ret, error="nonfinite_prediction")
    with np.errstate(over="ignore", invalid="ignore"):
        ref = row["train_mean"] if part == "a" else y.mean()
        if ref is None or not math.isfinite(ref):
            return dict(ret, error="invalid_reference")
        base = float(np.square(y - ref).sum())
        if not math.isfinite(base) or base <= 0:
            return dict(ret, error="invalid_baseline")
        sse, sd = float(np.square(y - p).sum()), float(p.std(ddof=0))
        score = 1. - sse / base
        if not all(map(math.isfinite, (score, sse, sd))):
            return dict(ret, error="nonfinite_score", base=base)
    return dict(score=score, sse=sse, sd=sd, base=base, error="")


def validation(row, pilot=False):
    a = _regression(row, "a", pilot)
    valid = a["score"] is not None
    reason = a["error"]
    if valid:
        reason = "+".join(name for name, failed in (
            ("near_constant", a["sd"] < 1e-4), ("not_better_than_train_mean", a["score"] <= 0)
        ) if failed)
    return dict(seed=int(row["seed"]), q_a=a["score"], a_scorable=valid, pass_A=not reason,
                a_reason=reason, a_sd=a["sd"], a_baseline=a["base"], a_sse=a["sse"])


def select(a_rows, pilot=False):
    """No B, inclusion indicators, timing or prior experiments enter this function."""
    lookup, seeds = _index(a_rows, pilot)
    choices = []
    for m in METHODS:
        for i, block in _groups(seeds, 5):
            info = [validation(lookup[m, s], pilot) for s in block]
            valid = [r for r in info if r["a_scorable"]]
            passed = [r for r in valid if r["pass_A"]]
            winner = min(passed or valid, key=lambda r: (-r["q_a"], r["seed"]), default={})
            status = "passed_A" if passed else ("all_failed_A" if valid else "no_scorable_A")
            choices.append(dict(**_method(m), group5=i, seeds=" ".join(map(str, block)),
                                a_scorable_n=len(valid), a_pass_n=len(passed),
                                seed=winner.get("seed"), q_a=winner.get("q_a"),
                                all_failed_A=not passed, selection_status=status))
    return choices


def structure(method, gates):
    """Threshold marginal PIPs for selection. Use aligned draws for paths and routes."""
    fields = ("nX", "nH1", "nH2", "tp", "fp", "fn", "tn", "tpr", "fpr", "input_full",
              "hidden_full", "full_open", "no_route", "joint_full_rate", "no_route_rate",
              "hidden_path_sparsity", "path_sparsity_pct")
    missing = dict.fromkeys(fields)
    if method == 1:
        return dict(missing, structure_valid=None, structure_error="",
                    hidden_path_sparsity=0., path_sparsity_pct=0.)
    events = np.asarray(gates)
    if (events.shape != (500, 240) or events.dtype.kind not in "biuf"
            or not ((events == 0) | (events == 1)).all()):
        return dict(missing, structure_valid=False, structure_error="missing_or_invalid_gates")
    events = events.astype(bool, copy=False)
    selected = events.sum(axis=0) > 250
    nx, h1, h2 = (int(x.sum()) for x in np.split(selected, [200, 220]))
    tp = int(selected[:10].sum())
    fp = nx - tp
    x, one, two = (a.sum(axis=1, dtype=np.int64) for a in np.split(events, [200, 220], axis=1))
    route = (x > 0) & (one > 0) & (two > 0)
    sparse = 1. - int((one * two).sum()) / (500 * 400)
    return dict(structure_valid=True, structure_error="", nX=nx, nH1=h1, nH2=h2,
                tp=tp, fp=fp, fn=10 - tp, tn=190 - fp, tpr=tp / 10, fpr=fp / 190,
                input_full=nx == 200, hidden_full=h1 == h2 == 20,
                full_open=(nx, h1, h2) == (200, 20, 20), no_route=not route.any(),
                joint_full_rate=float(events.all(axis=1).mean()), no_route_rate=float((~route).mean()),
                hidden_path_sparsity=sparse, path_sparsity_pct=100 * sparse)


def category(method, r2, flags):
    if r2 is None or not math.isfinite(r2):
        return "unscorable"
    if r2 <= 0:
        return "nonpositive"
    if method != 1:
        if not flags["structure_valid"]:
            return "missing_structure"
        if flags["full_open"]:
            return "full_open"
        if flags["no_route"]:
            return "no_route"
    return "kept"


def score(row, pilot=False):
    m, s = row["method"], row["seed"]
    a = validation(row, pilot)
    b = _regression(row, "b", pilot)
    flags = structure(m, row.get("gates"))
    reason = category(m, b["score"], flags)
    meta = {k: row.get(k) for k in ("data_hash", "split_hash", "steps", "numeric_failure", "failure_step",
                                   "train_s", "score_s", "peak_gpu_mb", "gpu", "job_id", "array_task",
                                   "prior_attempts", "prior_heartbeat_s")}
    return dict(**_method(m), **a, group5=1 if pilot else group(s, 5),
                group10=1 if pilot else group(s, 10), r2=b["score"], b_error=b["error"],
                b_baseline=b["base"], b_sse=b["sse"], b_sd=b["sd"], **flags,
                scorable=b["score"] is not None, failed_recovery=reason == "nonpositive",
                keep=reason == "kept", category=reason,
                complete=row["steps"] == (16 if pilot else 2000),
                attempt_s=row.get("attempt_s", row["train_s"]), **meta)


def _mean(values):
    return math.fsum(values) / len(values) if values else None


def _metrics(rows, prefix, strict=False):
    out = {}
    for metric in METRICS:
        values = [r[metric] for r in rows if r[metric] is not None]
        out[prefix + metric + "_n"] = len(values)
        out[prefix + metric] = None if strict and len(values) != len(rows) else _mean(values)
    return out


def _partial(kept):
    values = [r["r2"] for r in kept]
    n = len(values)
    q = np.quantile(values, [.25, .5]).tolist() if values else (None, None)
    z = min(values, default=None)
    influence = (_mean(values) - z) / (n - 1) if n > 1 else None
    # Right-closed bins with no additional exclusions.
    counts = np.bincount(np.searchsorted([.1, .2, .3, .4], values, side="left"), minlength=5)
    return dict(kept_min=z, kept_q25=q[0], kept_median=q[1], drop_min_gain=influence,
                **dict(zip(BINS, counts.tolist())))


def _counts(rows, m):
    counts = Counter(r["category"] for r in rows)
    if sum(counts[k] for k in CATEGORIES) != len(rows):
        raise ValueError("nonexclusive fit categories")
    return {k + "_n": (None if m == 1 and k in CATEGORIES[2:5] else counts[k]) for k in CATEGORIES}


def _cost(rows):
    full = [r["train_s"] for r in rows if r["complete"]]
    return dict(complete_n=len(full), train_s=_mean(full),
                total_train_s=math.fsum(r["train_s"] for r in rows),
                total_attempt_s=math.fsum(r["attempt_s"] for r in rows),
                numeric_failure_n=sum(bool(r["numeric_failure"]) for r in rows))


def _aggregate(rows):
    m = rows[0]["method"]
    scorable = [r for r in rows if r["scorable"]]
    kept = [r for r in rows if r["keep"]]
    return dict(planned_n=len(rows), scorable_n=len(scorable),
                pass_A_n=sum(r["pass_A"] for r in rows), **_counts(rows, m),
                **_metrics(scorable, "scorable_"), **_metrics(kept, "kept_"), **_partial(kept),
                **_cost(rows))


def group_stats(rows):
    out = _aggregate(rows)
    out.update(_metrics(rows, "raw_", strict=True))
    a, b = out["raw_r2"], out["kept_r2"]
    out["kept_minus_raw"] = b - a if a is not None and b is not None else None
    return out


def _best(selections, runs):
    for rec in selections:
        m, s, i = rec["method"], rec["seed"], rec["group5"]
        block = [r for r in runs if r["method"] == m and r["group5"] == i]
        winner = next((r for r in block if r["seed"] == s), dict.fromkeys(block[0]))
        yield dict(winner, **rec, total_train_s=math.fsum(r["train_s"] for r in block),
                   total_attempt_s=math.fsum(r["attempt_s"] for r in block))


def _method_stats(m, all_runs, best, groups):
    wins = [r for r in best if r["seed"] is not None]
    out = dict(**_method(m), **_aggregate(all_runs), **_metrics(wins, "best_"),
               best_groups_n=len(best), best_selected_n=len(wins),
               best_pass_A_n=sum(r["pass_A"] for r in wins),
               best_unselected_n=len(best) - len(wins), best_train_s=_mean([r["train_s"] for r in wins]),
               groups_n=len(groups),
               empty_groups=" ".join(str(g["group10"]) for g in groups if not g["kept_n"]),
               incomplete_groups=" ".join(str(g["group10"]) for g in groups if g["raw_r2"] is None))
    out.update({"best_" + k: v for k, v in _counts(wins, m).items()})
    comparable = [g["kept_minus_raw"] for g in groups if g["kept_minus_raw"] is not None]
    out.update(kept_minus_raw=_mean(comparable), kept_minus_raw_n=len(comparable))
    # Same five-dataset blocks for each side, raw scores retained even if negative.
    uplift = []
    for winner in wins:
        block = [r["r2"] for r in all_runs if r["group5"] == winner["group5"]]
        if None not in block:
            uplift.append(winner["r2"] - _mean(block))
    out.update(best_minus_group_raw=_mean(uplift), best_minus_group_raw_n=len(uplift))
    for prefix in ("raw_", "kept_"):
        for metric in METRICS:
            key = prefix + metric
            values = [g[key] for g in groups if g[key] is not None]
            out["equal_" + key + "_n"] = len(values)
            out["equal_" + key] = _mean(values)
    return out


def _paired(lookup, seeds):
    # For each comparison, all metrics with the same support share bootstrap samples.
    for left, right in ((2, 1), (3, 2), (4, 3), (4, 1)):
        for population in ("scorable", "keep"):
            common = [s for s in seeds if lookup[left, s][population] and lookup[right, s][population]]
            out = dict(contrast=f"{left}-{right}", left_model=METHODS[left],
                       right_model=METHODS[right], sample=population, common_n=len(common),
                       planned_n=len(seeds), common_seeds=" ".join(map(str, common)))
            for metric in (*METRICS, "train_s"):
                delta = [lookup[left, s][metric] - lookup[right, s][metric] for s in common
                         if lookup[left, s][metric] is not None and lookup[right, s][metric] is not None]
                lo = hi = None
                if delta:
                    rng = np.random.default_rng(BOOT_SEED)
                    means = rng.choice(np.asarray(delta, dtype=np.float64),
                                       size=(BOOTSTRAPS, len(delta)), replace=True).mean(axis=1)
                    lo, hi = np.quantile(means, [.025, .975]).tolist()
                out.update({metric + "_n": len(delta), "delta_" + metric: _mean(delta),
                            metric + "_lo": lo, metric + "_hi": hi})
            yield out


def _agreement(best):
    complete = 0
    same = 0
    pairs = {f"{l}-{r}": dict(available=0, same=0) for l, r in combinations(METHODS, 2)}
    for i in sorted({r["group5"] for r in best}):
        selected = {r["method"]: r["seed"] for r in best if r["group5"] == i and r["seed"] is not None}
        if len(selected) == 4:
            complete += 1
            same += int(len(set(selected.values())) == 1)
        for l, r in combinations(sorted(selected), 2):
            item = pairs[f"{l}-{r}"]
            item["available"] += 1
            item["same"] += int(selected[l] == selected[r])
    return dict(all_available=complete, all_same=same, pairs=pairs)


def _save(path, text):
    with NamedTemporaryFile("w", encoding="utf8", newline="", dir=path.parent, delete=False) as tmp:
        tmp.write(text.rstrip("\n") + "\n")
    Path(tmp.name).replace(path)


def _csv(path, rows, columns=None):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns or list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _save(path, buf.getvalue())


def summarize(rows, selections, out, pilot=False):
    """Verify the A lock, evaluate every B vector and write deterministic compact results."""
    out = Path(out)
    rows = list(rows)
    if selections != select(rows, pilot):
        raise ValueError("A selection does not match locked choices")
    lookup, seeds = _index(rows, pilot)
    runs = [score(lookup[m, s], pilot) for m in METHODS for s in seeds]
    selected = {(r["method"], r["seed"]) for r in selections}
    for r in runs:
        r["selected"] = (r["method"], r["seed"]) in selected
    by_key = {(r["method"], r["seed"]): r for r in runs}
    best = list(_best(selections, runs))
    pairs = list(_paired(by_key, seeds))
    groups, methods, retained = [], [], []
    for m in METHODS:
        own = [r for r in runs if r["method"] == m]
        own_groups = []
        for i, block in _groups(seeds, 10):
            rows10 = [by_key[m, s] for s in block]
            own_groups.append(dict(**_method(m), group10=i, seeds=" ".join(map(str, block)),
                                   **group_stats(rows10)))
        groups.extend(own_groups)
        stats = _method_stats(m, own, [r for r in best if r["method"] == m], own_groups)
        methods.append(stats)
        for r in sorted((r for r in own if r["keep"]), key=lambda x: (x["r2"], x["seed"])):
            retained.append(dict(r, lower_quartile=r["r2"] <= stats["kept_q25"],
                                 group_lower_quartile=r["r2"] <= own_groups[r["group10"] - 1]["kept_q25"]))
    excluded = [r for r in runs if r["category"] in CATEGORIES[2:5]]
    summary = dict(pilot=pilot, runs=len(runs), best5=len(best), groups10=len(groups),
                   paired=len(pairs), agreement=_agreement(best), methods=methods,
                   bootstrap_seed=BOOT_SEED, bootstrap_replicates=BOOTSTRAPS)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("runs", runs), ("best5", best), ("groups10", groups),
                        ("methods", methods), ("paired", pairs)):
        _csv(out / (name + ".csv"), table)
    fields = ("method", "model", "group10", "seed", "r2", "q_a", "nX", "path_sparsity_pct",
              "category", "full_open", "no_route")
    _csv(out / "retained.csv", [{k: r[k] for k in (*fields, "lower_quartile", "group_lower_quartile")}
                                for r in retained], (*fields, "lower_quartile", "group_lower_quartile"))
    _csv(out / "excluded_positive.csv", [{k: r[k] for k in fields} for r in excluded], fields)
    _save(out / "summary.json", json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2))
    md, tex, memory = report.render(summary, pairs, BINS)
    _save(out / "report.md", md)
    _save(out / "tables.tex", tex)
    _save(out / "memory.md", memory)
    return summary
