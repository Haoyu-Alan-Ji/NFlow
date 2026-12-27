"""Lock within-data validation decisions, then evaluate every terminal record."""
import csv
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from . import report, stats
from .protocol import METHODS, SCENARIOS, tasks


def _key(row):
    return row["scenario"], row["method"], row["d"], row["r"]


def _index(rows, pilot):
    by_key = {}
    for row in rows:
        key = _key(row)
        if key in by_key:
            raise ValueError(f"duplicate fit {key}")
        by_key[key] = row
    expected = {_key(t): t for t in tasks(pilot=pilot)}
    if len(expected) != (7 if pilot else 550) or by_key.keys() != expected.keys():
        raise ValueError("wrong multistart key set")
    for key, row in by_key.items():
        for name in ("data_seed", "run_seed", "p", "rho", "omega"):
            if expected[key][name] != row[name]:
                raise ValueError(f"inconsistent {name} at {key}")
    order = list(SCENARIOS)
    return {k: by_key[k] for k in sorted(by_key, key=lambda k: (order.index(k[0]), *k[1:]))}


def _regression(row, part, pilot):
    out = dict(mse=None, r2=None, sd=None, q=None, error="")
    if row["numeric_failure"]:
        return dict(out, error="numeric_failure")
    if row["steps"] != (16 if pilot else 2000):
        return dict(out, error="incomplete")
    truth, pred = row.get(part), row.get("pred_" + part)
    if truth is None or pred is None:
        return dict(out, error="missing_vector")
    y, p = np.asarray(truth, np.float64), np.asarray(pred, np.float64)
    if y.ndim != 1 or not y.size or p.shape != y.shape:
        return dict(out, error="invalid_shape")
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        return dict(out, error="nonfinite_vector")
    with np.errstate(over="ignore", invalid="ignore"):
        sse = float(np.square(y - p).sum())
        if not math.isfinite(sse):
            return dict(out, error="nonfinite_sse")

        def relative(ref):
            if ref is None or not math.isfinite(ref):
                return None
            base = float(np.square(y - ref).sum())
            if base > 0 and math.isfinite(base) and math.isfinite(sse / base):
                return 1. - sse / base

        # MSE remains usable even if one or both relative metrics are undefined.
        sd = float(p.std())
        out.update(mse=sse / y.size, sd=sd if math.isfinite(sd) else None, r2=relative(y.mean()))
        if part == "a":
            out["q"] = relative(row.get("train_mean"))
        elif out["r2"] is None:
            out["error"] = "invalid_baseline"
    return out


def validation(row, pilot=False):
    a = _regression(row, "a", pilot)
    passed = a["q"] is not None and a["q"] > 0 and a["sd"] is not None and a["sd"] >= 1.e-4
    return dict(mse_a=a["mse"], a_r2=a["r2"], q_a=a["q"], a_sd=a["sd"],
                pass_A=passed, a_error=a["error"])


def select(a_rows, pilot=False):
    """No B, gates, truth support, timings or checkpoints enter the A lock."""
    index = _index(a_rows, pilot)
    choices = []
    for key, block in stats.groups(index.values(), "scenario", "method", "d").items():
        setting = {name: block[0][name] for name in stats.DATA}
        by_r = {r["r"]: dict(validation(r, pilot), r=r["r"], run_seed=r["run_seed"]) for r in block}
        for k in range(1, len(block) + 1):
            for subset in combinations(by_r, k):
                valid = [by_r[i] for i in subset if by_r[i]["mse_a"] is not None]
                passed = sum(r["pass_A"] for r in valid)
                winner = min(valid, key=lambda r: (r["mse_a"], r["r"]), default={})
                status = ("no_scorable_A" if not valid else "all_failed_A" if not passed
                          else "passed_A" if winner["pass_A"] else "selected_failed_A")
                choices.append(dict(setting, k=k, subset=" ".join(map(str, subset)),
                                    a_scorable_n=len(valid), a_pass_n=passed, all_failed_A=not passed,
                                    selection_status=status, r=winner.get("r"), run_seed=winner.get("run_seed"),
                                    mse_a=winner.get("mse_a"), pass_A=winner.get("pass_A")))
    return choices


def structure(method, gates, p, support):
    """PIP > .5 for selections. Individual joint draws for paths/connectivity."""
    missing = dict.fromkeys(("nX", "nH1", "nH2", "tp", "fp", "tn", "fn", "tpr", "fpr", "fdp",
                             "empty", "exact", "input_full", "hidden_full", "full_open", "no_route",
                             "path_rate", "joint_full_rate", "path_sparsity_pct"))
    if method == 1:
        return dict(missing, structure_valid=None, structure_error="", path_sparsity_pct=0.)
    g = np.asarray(gates)
    if g.shape != (500, p + 40) or (g.dtype.kind != "b" and (
            g.dtype.kind not in "iuf" or not ((g == 0) | (g == 1)).all())):
        return dict(missing, structure_valid=False, structure_error="missing_or_invalid_draws")
    active = g.sum(axis=0) > 250
    nx, h1, h2 = (int(x.sum()) for x in np.split(active, [p, p + 20]))
    tp = int(active[list(support)].sum())
    fp = nx - tp
    x, one, two = (a.sum(axis=1, dtype=np.int64) for a in np.split(g, [p, p + 20], axis=1))
    route = (x > 0) & (one > 0) & (two > 0)
    return dict(nX=nx, nH1=h1, nH2=h2, tp=tp, fp=fp, tn=p - 10 - fp, fn=10 - tp,
                tpr=tp / 10, fpr=fp / (p - 10), fdp=fp / max(nx, 1), empty=nx == 0,
                exact=tp == 10 and fp == 0, input_full=nx == p, hidden_full=h1 == h2 == 20,
                full_open=(nx, h1, h2) == (p, 20, 20), no_route=not route.any(),
                path_rate=float(route.mean()), joint_full_rate=float(g.all(axis=1).mean()),
                path_sparsity_pct=100. * (1. - float((one * two).mean()) / 400.),
                structure_valid=True, structure_error="")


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
    return "success"


def score(row, pilot=False):
    method = row["method"]
    flags = structure(method, row.get("gates"), row["p"], SCENARIOS[row["scenario"]]["support"])
    b = _regression(row, "b", pilot)
    reason = category(method, b["r2"], flags)
    failure = bool(row["numeric_failure"]) or reason in ("nonpositive", "full_open", "no_route")
    metadata = {name: row.get(name) for name in (
        *stats.DATA, "r", "run_seed", "steps", "numeric_failure", "failure_step", "train_s",
        "diag_s", "score_s", "wall_s", "prior_heartbeat_s", "prior_attempts", "steady_p90_s",
        "peak_gpu_mb", "gpu", "job_id", "array_task", "data_hash", "split_hash")}
    wall = row.get("wall_s")
    metadata["attempt_s"] = None if wall is None else wall + (row.get("prior_heartbeat_s") or 0.)
    return dict(metadata, model=METHODS[method], **validation(row, pilot), **flags,
                r2=b["r2"], b_error=b["error"], b_sd=b["sd"], mse_b=b["mse"],
                scorable=b["r2"] is not None, category=reason, success=reason == "success",
                failure=failure, missing=reason != "success" and not failure)


def _best(selections, runs):
    lookup = {_key(r): r for r in runs}
    for choice in selections:
        *key, r = _key(choice)
        block = [lookup[*key, int(i)] for i in choice["subset"].split()]
        numeric = sum(bool(t["numeric_failure"]) for t in block)
        if r is None:
            # A failed for the entire subset. Charge actual costs, never fill B.
            winner = dict(dict.fromkeys(block[0]), model=block[0]["model"], scorable=False,
                          category="unscorable", b_error="no_scorable_A", success=False,
                          failure=numeric == len(block), missing=numeric != len(block))
        else:
            winner = lookup[*key, r]
        costs = {}
        for name in stats.COSTS:
            values = [t[name] for t in block]
            costs["total_" + name] = math.fsum(values) if None not in values else None
        any_success = any(t["success"] for t in block)
        yield dict(winner, **choice, **costs, subset_numeric_n=numeric,
                   any_success=any_success, missed_success=any_success and winner["failure"],
                   unknown_with_success=any_success and winner["missing"])


def _csv(path, records):
    columns = list(dict.fromkeys(k for r in records for k in r))
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def summarize(rows, selections, out, pilot=False):
    """Recheck the A lock and rebuild all summaries without training imports."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(_index(rows, pilot).values())
    if selections != select(rows, pilot):
        raise ValueError("validation decisions do not match the A lock")
    max_k = 1 if pilot else 5
    selected = {_key(r) for r in selections if r["k"] == max_k}
    runs = [dict(score(r, pilot), selected=_key(r) in selected) for r in rows]
    subsets = list(_best(selections, runs))
    best = [r for r in subsets if r["k"] == max_k]
    tables = dict(runs=runs, best5=best, best_of_k=subsets)
    tables.update(stats.aggregates(runs, best, subsets))
    tables.update(stats.stability(rows, runs))
    tables.update(stats.diagnostics(rows, runs, pilot))
    for name, table in tables.items():
        if table:
            _csv(out / (name + ".csv"), table)
    summary = dict(pilot=pilot, runs=len(runs), best5=len(best), best_of_k=len(subsets),
                   bootstrap_seed=stats.BOOT_SEED, bootstrap_replicates=stats.BOOTSTRAPS,
                   tables={name: len(t) for name, t in tables.items() if t},
                   methods=tables["metrics"])
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False,
                                                  indent=2) + "\n", encoding="utf8", newline="\n")
    report.render(out, tables, pilot)
    return summary
