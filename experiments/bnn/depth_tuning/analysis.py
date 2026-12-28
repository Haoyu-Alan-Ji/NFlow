"""CPU-only end-point scoring after the development, length and A locks."""
import csv
import gzip
import io
import json
import math
from pathlib import Path

import numpy as np

from . import stats, report


def structure(gates, p, hidden):
    """DSS-LVR groups control outgoing edges. Joint paths exclude inputs and bias."""
    widths = (p, *hidden)
    names = ["x", *(f"h{i+1}" for i in range(len(hidden)))]
    g = np.asarray(gates)
    if g.shape != (500, sum(widths)) or (g.dtype.kind != "b" and (
            g.dtype.kind not in "iuf" or not ((g == 0) | (g == 1)).all())):
        return dict(dict.fromkeys((*stats.STRUCTURE, *stats.FLAGS, "pip", "no_route")),
                    structure_valid=False, structure_error="missing_or_invalid_draws")
    cuts = np.cumsum(widths)[:-1]
    pip = g.mean(axis=0, dtype=np.float64)
    selected = pip > .5
    n = [int(x.sum()) for x in np.split(selected, cuts)]
    counts = np.stack([x.sum(axis=1, dtype=np.int64) for x in np.split(g, cuts, axis=1)])
    paths = counts[1:].prod(axis=0)
    possible = math.prod(hidden)
    # Also report edges between retained nodes. Only source gating is applied
    # by the decoder, so edges into a deleted hidden node can be pruned later.
    outgoing = np.asarray((*hidden, 1)) @ counts
    pruned = (counts[:-1]*counts[1:]).sum(axis=0) + counts[-1]
    route = (counts > 0).all(axis=0)
    tp = int(selected[:10].sum())
    fp = n[0] - tp
    result = dict(pip=pip, structure_valid=True, structure_error="",
                  tp=tp, fp=fp, tn=p-10-fp, fn=10-tp, tpr=tp/10,
                  fpr=fp/(p-10) if p > 10 else None, fdp=fp/max(n[0], 1),
                  exact=tp == 10 and fp == 0,
                  recall4=float(selected[:4].mean()), recall6=float(selected[4:10].mean()),
                  empty=n[0] == 0, any_hidden_zero=0 in n[1:], all_hidden_zero=not any(n[1:]),
                  full_open=tuple(n) == widths, no_route=not bool(route.any()),
                  path_lt10=int(route.sum()) < 50, path_rate=float(route.mean()),
                  path_mean=float(paths.mean()), path_max=possible,
                  path_sparsity_pct=100.*(1.-float(paths.mean())/possible),
                  joint_full_rate=float(g.all(axis=1).mean()), edges_mean=float(outgoing.mean()),
                  edges_pruned_mean=float(pruned.mean()),
                  edges_pip=sum(a*b for a, b in zip(n, (*n[1:], 1))))
    for i in (5, 7, 9):
        result[f"both_{i}_{i+1}"] = bool(selected[i-1:i+1].all())
    for name, kept, width, count in zip(names, n, widths, counts):
        result["n_"+name] = kept
        result["keep_"+name] = kept/width
        result["open_"+name] = float(count.mean())/width
    # Independently recheck the reductions by a second route using draw events.
    blocks = np.split(g, cuts, axis=1)
    check = [np.count_nonzero(np.count_nonzero(b, axis=0) > 250) for b in blocks]
    paths2 = np.ones(500, dtype=np.int64)
    for b in blocks[1:]:
        paths2 *= np.count_nonzero(b, axis=1)
    if (n != check or not np.array_equal(paths, paths2)
            or not np.array_equal(route, (paths2 > 0) & blocks[0].any(axis=1))
            or tp != np.count_nonzero(g[:, :10].sum(axis=0) > 250)
            or fp != np.count_nonzero(g[:, 10:p].sum(axis=0) > 250)):
        raise ValueError("inconsistent variable or path count")
    return result


def category(r2, flags):
    if not stats.finite(r2):
        return "unscorable"
    if r2 <= 0:
        return "nonpositive"
    if not flags["structure_valid"]:
        return "missing_structure"
    if flags["full_open"]:
        return "full_open"
    return "no_route" if flags["no_route"] else "success"


def signal(row):
    missing = dict(r2=None, mse_b=None, b_sd=None)
    if row.get("numeric_failure") or row["steps"] != row["endpoint"]:
        return dict(missing, b_error="incomplete")
    b, pred = (np.asarray(row.get(k), np.float64) for k in ("b", "pred_b"))
    if b.size != 1000 or pred.size != 1000 or not (np.isfinite(b).all() and np.isfinite(pred).all()):
        return dict(missing, b_error="missing_or_invalid")
    b, pred = b.ravel(), pred.ravel()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        sse = np.square(b-pred).sum()
        baseline = np.square(b-b.mean()).sum()
        if b.min() == b.max() or baseline <= 0 or not np.isfinite(baseline) or not np.isfinite(sse/baseline):
            return dict(missing, b_error="invalid_sse_or_baseline")
        r2 = float(1.-sse/baseline)
        check = 1.-math.fsum(np.square(b-pred))/math.fsum(np.square(b-math.fsum(b)/b.size))
        if not math.isclose(r2, check, rel_tol=1.e-11, abs_tol=1.e-12):
            raise ValueError("B score mismatch")
        out = dict(r2=r2, mse_b=float(sse/b.size), b_sd=float(pred.std()), b_error="")
        if row.get("components") is not None:
            terms = np.asarray(row["components"], np.float64)
            if terms.shape != (b.size, 3):
                raise ValueError("B sine components need one column per pair")
            for col, i in enumerate((5, 7, 9)):
                x = terms[:, col] - terms[:, col].mean()
                den = np.square(x).sum() if x.min() < x.max() else 0.
                slope = ((pred-pred.mean())*x).sum()/den if den > 0 else np.nan
                out[f"beta_{i}_{i+1}"] = float(slope) if np.isfinite(slope) else None
        return out


def score(row):
    cfg = row["config"]
    audit = row.get("audit") or {}
    data = stats.pick(row, (*stats.FIT, "stage", "steps", "numeric_failure", "failure_step",
                            "a_sd", "mse_a", "q_a", "a_r2", "a_error", "data_hash", "split_hash",
                            "gpu", "peak_gpu_mb", "peak_reserved_mb", "job_id", "array_task",
                            "prior_heartbeat_s", "prior_attempts", "train_block", "replay_steps", *stats.COSTS))
    hidden = cfg["hidden"]
    dims = (cfg["p"], *hidden, 1)
    j = sum((a+1)*b for a, b in zip(dims, dims[1:]))
    v = sum(dims[:-1])
    connections = [x.get("effective_connections") for x in audit.get("layers", ())]
    data.update(stats.pick(cfg, stats.RECIPE), hidden="x".join(map(str, hidden)), depth=len(hidden),
                J=j, V=v, D=j+v+2, flow_parameters=audit.get("flow_parameters"),
                flow_connections=sum(connections) if connections and None not in connections else None)
    data.update(structure(row.get("gates"), cfg["p"], hidden))
    data.update(a_valid=stats.valid_a(data), a_scorable=stats.scorable_a(data),
                a_near_constant=(row["a_sd"] < 1.e-4 if stats.finite(row.get("a_sd")) else None))
    if row["cohort"] == "short":
        data.update(category="probe", stratum="probe", success=None, scorable=False, r2=None)
    else:
        data.update(signal(row))
        reason = category(data["r2"], data)
        success = reason == "success"
        group = ("success" if success else "hidden_off" if data["all_hidden_zero"]
                 else "other_failure" if data["structure_valid"] else "unknown_structure")
        data.update(category=reason, stratum=group, success=success, scorable=data["r2"] is not None)
    return data


def _csv(path, records, columns=None, compact=False):
    if columns is None:
        columns = list(dict.fromkeys(k for r in records for k in r if k != "pip"))
    count = 0
    with path.open("wb") as raw:
        output = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=5) \
            if path.suffix == ".gz" else raw
        with io.TextIOWrapper(output, encoding="utf8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(columns)
            for r in records:
                cells = (r.get(k) for k in columns)
                writer.writerow((format(x, ".7g") if isinstance(x, float) else x for x in cells)
                                if compact else cells)
                count += 1
    return count


def summarize(rows, choices, plans, out):
    """Rebuild the small, deterministic return package without touching any RNG used in training."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = sorted(rows, key=lambda r: stats.key(r, stats.FIT))
    locks = stats.verify(raw, choices, plans)
    runs = [score(r) for r in raw]
    for row, run in zip(raw, runs):
        run["selected"] = locks[stats.key(run, stats.DATA)] == run["r"]
        stats.attach_probes(row, run)
    costs = stats.cumulative_costs(runs, plans)
    best, subsets = stats.select_locked(runs, locks)
    metrics, failure_types, flags = stats.summaries(runs, best)
    pairs, by_data = stats.paired(runs, best, plans)
    k_by_data, k_summary = stats.budgets(subsets)
    tables = dict(runs=runs, best5=best, metrics=metrics, failure_types=failure_types, flags=flags,
                  costs=costs, paired=pairs, paired_by_data=by_data, k_by_data=k_by_data,
                  k_summary=k_summary, subsets=subsets, stability=stats.stability(runs))
    counts = {k: _csv(out/(k+".csv"), t) for k, t in tables.items() if t}
    for name, (records, columns) in stats.diagnostics(raw, runs).items():
        counts[name] = _csv(out/name, records, columns, compact=True)
    summary = dict(run_id=raw[0].get("run_id"), revision=raw[0].get("revision"),
                   runs=len(runs), best5=len(best), trajectories=len(stats.groups(runs, *stats.START)),
                   numeric_failures=sum(bool(r["numeric_failure"]) for r in runs),
                   bootstrap_seed=stats.BOOT_SEED, bootstrap_replicates=stats.REPS, tables=counts,
                   costs=costs, confirmation=[m for m in metrics if m["cohort"] == "confirm"])
    (out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False,
                                               sort_keys=True, indent=2)+"\n", encoding="utf8", newline="\n")
    report.render(out, tables, plans, summary)
    return summary
