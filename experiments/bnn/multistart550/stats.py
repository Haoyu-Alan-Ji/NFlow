"""Within-data summaries, dataset-paired comparisons, and descriptive diagnostics."""
from collections import Counter
from itertools import combinations
import math

import numpy as np

from .protocol import SCENARIOS, SMOOTH, STEPS


DESIGN = ("scenario", "method", "p", "rho", "omega")
DATA = (*DESIGN, "d", "data_seed")
FIT = (*DATA, "r", "run_seed")
METRICS = ("r2", "tpr", "fpr", "fp", "fn", "fdp", "tp", "tn", "nX", "empty", "exact",
           "nH1", "nH2", "path_sparsity_pct", "path_rate", "joint_full_rate")
COSTS = ("train_s", "diag_s", "score_s", "wall_s", "attempt_s")
STATUS = ("success", "failure", "missing")
CATEGORIES = ("unscorable", "nonpositive", "missing_structure", "full_open", "no_route", "success")
BOOT_SEED, BOOTSTRAPS = 5506100, 10000


def groups(rows, *keys):
    out = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return out


def _pick(row, keys):
    return {k: row.get(k) for k in keys}


def _valid(values):
    return [float(x) for x in values if x is not None and math.isfinite(x)]


def mean(values):
    use = _valid(values)
    return math.fsum(use) / len(use) if use else None


def _sd(values):
    use = _valid(values)
    return float(np.std(use, ddof=1)) if len(use) >= 2 else None


def _diff(a, b):
    return a - b if a is not None and b is not None else None


def aggregate(block, chosen=False):
    """All scheduled starts/choices count. Metrics condition on B, costs never do."""
    out = dict(planned_n=len(block), scorable_n=sum(r["scorable"] for r in block))
    counts = Counter(r["category"] for r in block)
    for name in CATEGORIES:
        out[name + "_n"] = counts[name]
    for name in STATUS:
        out[name + "_n"] = sum(r[name] for r in block)
        out[name + "_rate"] = out[name + "_n"] / len(block)
    if sum(out[k + "_n"] for k in STATUS) != len(block):
        raise ValueError("non-exhaustive outcomes")
    out["numeric_n"] = sum(t["subset_numeric_n"] if chosen else bool(t["numeric_failure"]) for t in block)
    if chosen:
        for name in ("any_success", "missed_success", "unknown_with_success", "all_failed_A"):
            out[name + "_n"] = sum(t[name] for t in block)
        out["empty_A_n"] = sum(t["r"] is None for t in block)
    for metric in METRICS:
        values = _valid(r[metric] for r in block if r["scorable"])
        success = _valid(r[metric] for r in block if r["success"])
        out[metric + "_n"] = len(values)
        out[metric] = mean(values)
        out[metric + "_sd"] = _sd(values)
        out["strict_" + metric] = out[metric] if len(values) == len(block) else None
        out["success_" + metric] = mean(success)
        out["success_" + metric + "_n"] = len(success)
    for name in COSTS:
        values = _valid(t[("total_" if chosen else "") + name] for t in block)
        out[name + "_n"] = len(values)
        out[name] = mean(values) if len(values) == len(block) else None
        out["sum_" + name] = math.fsum(values) if len(values) == len(block) else None
        out[name + "_sd"] = _sd(values)
    return out


def _across_data(block):
    """Each d has weight one, regardless of the number of usable subsets."""
    out = dict(datasets=len(block), subsets=sum(r["planned_n"] for r in block))
    for name in (*METRICS, *COSTS, *(s + "_rate" for s in STATUS)):
        available = _valid(t[name] for t in block)
        out[name] = mean(available)
        out[name + "_n_data"] = len(available)
        out[name + "_sd"] = _sd(available)
        if name in METRICS:
            out[name + "_n_subsets"] = sum(t[name + "_n"] for t in block)
            out["strict_" + name] = out[name] if out[name + "_n_subsets"] == out["subsets"] else None
    return out


def _interval(values, draws):
    """Entire d blocks share the same bootstrap resample across comparisons."""
    if not _valid(values):
        return None, None
    sampled = np.asarray(values, dtype=float)[draws]
    n = np.isfinite(sampled).sum(axis=1)
    use = n > 0
    means = np.nansum(sampled[use], axis=1) / n[use]
    return np.quantile(means, [.025, .975]).tolist()


def _contrasts():
    for a, b in ((2, 1), (3, 2), (4, 3), (4, 1)):
        yield f"{a}-{b}", (SMOOTH, a), (SMOOTH, b)
    last = {}
    for name, c in SCENARIOS.items():
        if name == SMOOTH:
            continue
        yield name + "-smooth", (name, 4), (SMOOTH, 4)
        family = name.split("_")[0]
        if family in last:
            yield name + "-" + last[family], (name, 4), (last[family], 4)
        last[family] = name


def _paired(runs, best, ds, draws):
    summary, detail = [], []
    for mode, data in (("single", runs), ("selected", best)):
        by_key = groups(data, "scenario", "method", "d")
        for contrast, left, right in _contrasts():
            if (*left, ds[0]) not in by_key or (*right, ds[0]) not in by_key:
                continue
            for population in ("all", "both_success"):
                tag = dict(contrast=contrast, mode=mode, sample=population)
                records = []
                for d in ds:
                    pairs = list(zip(by_key[*left, d], by_key[*right, d], strict=True))
                    if mode == "single" and any(x["r"] != y["r"] for x, y in pairs):
                        raise ValueError("unpaired starts")
                    common = [(x, y) for x, y in pairs if x["success"] and y["success"]]
                    use = common if population == "both_success" else pairs
                    record = dict(tag, d=d, planned_pairs=len(pairs), common_success=len(common),
                                  common_r=" ".join(f"{x['r']}/{y['r']}" for x, y in common))
                    for metric in (*METRICS, *STATUS, *COSTS):
                        col = ("total_" if mode == "selected" and metric in COSTS else "") + metric
                        delta = _valid(float(x[col]) - float(y[col]) for x, y in use
                                       if x[col] is not None and y[col] is not None and
                                       (metric not in METRICS or (x["scorable"] and y["scorable"])))
                        record[metric + "_n"] = len(delta)
                        record["delta_" + metric] = mean(delta)
                        record["strict_delta_" + metric] = mean(delta) if len(delta) == len(use) else None
                    records.append(record)
                detail.extend(records)
                result = dict(tag, planned_pairs=sum(t["planned_pairs"] for t in records),
                              common_success=sum(t["common_success"] for t in records),
                              common_success_data=sum(t["common_success"] > 0 for t in records))
                for metric in (*METRICS, *STATUS, *COSTS):
                    values = [r["delta_" + metric] for r in records]
                    result[metric + "_n"] = sum(r[metric + "_n"] for r in records)
                    result[metric + "_n_data"] = len(_valid(values))
                    result["delta_" + metric] = mean(values)
                    result[metric + "_lo"], result[metric + "_hi"] = _interval(values, draws)
                summary.append(result)
    return dict(paired=summary, paired_by_data=detail)


def aggregates(runs, best, subsets):
    metrics, k_by_data, k_summary, k_gain = [], [], [], []
    ds = sorted({r["d"] for r in runs})
    draws = np.random.default_rng(BOOT_SEED).integers(len(ds), size=(BOOTSTRAPS, len(ds)))
    for mode, rows in (("single", runs), ("selected", best)):
        for block in groups(rows, *DESIGN).values():
            record = dict(_pick(block[0], DESIGN), mode=mode, **aggregate(block, mode == "selected"))
            if mode == "single":
                by_data = [aggregate(rr) for rr in groups(block, "d").values()]
                success = [t["success_n"] for t in by_data]
                record.update({f"data_{j}_success": success.count(j) for j in range(6)})
                for name in METRICS:
                    values = _valid(t[name] for t in by_data)
                    record["equal_" + name] = mean(values)
                    record["equal_" + name + "_n_data"] = len(values)
            metrics.append(record)
    for block in groups(subsets, *DATA, "k").values():
        k_by_data.append(dict(_pick(block[0], (*DATA, "k")), **aggregate(block, True)))
    for block in groups(k_by_data, *DESIGN, "k").values():
        k_summary.append(dict(_pick(block[0], (*DESIGN, "k")), **_across_data(block)))
    for block in groups(k_by_data, *DESIGN).values():
        by_key = {(t["k"], t["d"]): t for t in block}
        for k in range(2, max(t["k"] for t in block) + 1):
            rec = dict(_pick(block[0], DESIGN), k=k, prev_k=k - 1)
            for metric in (*METRICS, *COSTS, *(s + "_rate" for s in STATUS)):
                values = [_diff(by_key[k, d][metric], by_key[k - 1, d][metric]) for d in ds]
                rec["delta_" + metric] = mean(values)
                rec[metric + "_n_data"] = len(_valid(values))
                rec[metric + "_lo"], rec[metric + "_hi"] = _interval(values, draws)
            k_gain.append(rec)
    return dict(metrics=metrics, k_by_data=k_by_data, k_summary=k_summary, k_gain=k_gain,
                **_paired(runs, best, ds, draws))


def stability(rows, runs):
    """Within-data variability, per-input PIPs and adjacent proxy competition."""
    inclusion, proxies, distances, scatter = [], [], [], []
    raw = groups(rows, *DATA)
    for key, block in groups(runs, *DATA).items():
        tag = _pick(block[0], DATA)
        p = tag["p"]
        support = np.asarray(SCENARIOS[tag["scenario"]]["support"])
        rec = dict(tag, success_n=sum(t["success"] for t in block),
                   failure_n=sum(t["failure"] for t in block), missing_n=sum(t["missing"] for t in block))
        for name in ("mse_a", "a_r2", "r2"):
            values = _valid(t[name] for t in block)
            rec.update({name + "_n": len(values), name + "_mean": mean(values), name + "_sd": _sd(values),
                        name + "_min": min(values, default=None), name + "_max": max(values, default=None)})
        valid = [(t, r["gates"][:, :p].mean(axis=0)) for t, r in zip(block, raw[key], strict=True)
                 if t["structure_valid"]]
        rec.update(valid_structures=len(valid), pairs=0, jaccard=None)
        scatter.append(rec)
        if tag["method"] == 1:
            continue
        pip = np.array([a for _, a in valid]).reshape(-1, p)
        selected = pip > .5
        jac = []
        for (x, a), (y, b) in combinations(valid, 2):
            union = np.count_nonzero((a > .5) | (b > .5))
            value = float(np.count_nonzero((a > .5) & (b > .5)) / union) if union else 1.
            jac.append(value)
            rec[f"jaccard_{x['r']}_{y['r']}"] = value
        rec.update(pairs=len(jac), jaccard=mean(jac))
        truth = np.zeros(p, bool)
        truth[support] = True
        frequencies = selected.mean(0) if len(valid) else [None] * p
        means = pip.mean(0) if len(valid) else [None] * p
        sds = pip.std(0, ddof=1) if len(valid) > 1 else [None] * p
        for j in range(p):
            inclusion.append(dict(tag, column=j + 1, true=bool(truth[j]), n=len(valid),
                                  frequency=frequencies[j], pip=means[j], pip_sd=sds[j],
                                  **{f"pip_{t['r']}": a[j] for t, a in valid}))
        if tag["rho"] == 0:
            continue
        nearest = np.abs(np.arange(p)[:, None] - support).min(1)
        for t, a in valid:
            fit = _pick(t, (*FIT, "selected", "r2", "category"))
            for j in support:
                neighbor = max(a[j-1], a[j+1])
                proxies.append(dict(fit, column=j + 1, pip=a[j], left_pip=a[j-1], right_pip=a[j+1],
                                    strongest="tie" if a[j-1] == a[j+1] else "left" if a[j-1] > a[j+1] else "right",
                                    strongest_pip=neighbor, missed=a[j] <= .5,
                                    replaced=a[j] <= .5 and neighbor > .5))
            for dist in range(1, int(nearest.max()) + 1):
                mask = nearest == dist
                distances.append(dict(fit, distance=dist, negatives=int(mask.sum()),
                                      fp=int(np.count_nonzero(a[mask] > .5))))
    return dict(stability=scatter, inclusion=inclusion, proxies=proxies, fp_distance=distances)


PROBES = (
    "train_mse", "a_mse", "train_r2", "a_r2", "train_pred_sd", "a_pred_sd",
    "forced_a_mse", "forced_train_mse", "forced_a_r2", "forced_train_r2", "probe_forced",
    "ell_per_n", "kl_per_n", "elbo_per_n", "grad_l_l2", "grad_k_l2", "grad_k_over_l",
    "grad_cos", "grad_check_rel", "clip_rate", "grad_pre", "update_rms", "relative_update",
    "w1_loc_grad_k_over_l", "w1_logsd_grad_k_over_l", "w1_logsd_grad_rms", "w1_probe_logsd_grad_rms",
    "w1_loc_rms", "w1_nominal_sd", "w1_sd", "w1_sd_le_floor", "w1_sd_lt_floor", "w1_flow_sd",
    "w1_flow_draw_sd", "path_rate", "no_path_rate", "all_open_rate", "all_selected",
    "x_pip_count", "h1_pip_count", "h2_pip_count", "x_amp", "h1_amp", "h2_amp",
    "pre1_sd", "pre2_sd", "forced_pre1_sd", "forced_pre2_sd", "relu1_active", "relu2_active",
    "relu1_dead", "relu2_dead", "relu1_rank", "relu2_rank", "made_rank", "made_dead",
    "made_boundary_active", "made_saturation", "made_grad_k_over_l", "made_relative_update",
)


def _corr(xy):
    if len(xy) < 2:
        return None
    x, y = np.asarray(xy, float).T
    if np.ptp(x) and np.ptp(y):
        return float(np.corrcoef(x, y)[0, 1])


def diagnostics(rows, runs, pilot):
    """Keep planned rows even on numeric termination. Full probes stay in the raw archive."""
    steps = (0, 8, 9, 16) if pilot else STEPS
    switch = 8 if pilot else 225
    end = steps[-1]
    checkpoints, initialization, trajectories, sensitivity, within = [], [], [], [], []
    for raw, r in zip(rows, runs, strict=True):
        tag = _pick(r, (*FIT, "category", "numeric_failure", "failure_step", "selected"))
        diags = raw["diagnostics"]
        probes = {t["step"]: t for t in diags}
        if (len(probes) != len(diags) or not probes.keys() <= set(steps)
                or (not r["numeric_failure"] and list(probes) != list(steps))):
            raise ValueError(f"unexpected diagnostics for {tag}")
        for step in steps:
            t = probes.get(step, {})
            rec = dict(tag, step=step, observed=step in probes,
                       absent_reason="" if step in probes else r["numeric_failure"], **_pick(t, PROBES))
            checkpoints.append(rec)
            if step == 0:
                extra = {k: v for k, v in t.items() if k.startswith(
                    ("init_", "forced_init_", "pre", "forced_pre", "relu", "forced_relu"))}
                initialization.append({**rec, **extra})
        first, before, after, last = (probes.get(s, {}) for s in (0, switch, switch + 1, end))
        item = dict(tag, r2=r["r2"], mse_a=r["mse_a"], success=r["success"],
                    **_pick(first, ("init_xmu_var", "init_sampling_var", "init_bias_var", "init_kl1_per_n",
                                    "pre1_sd", "forced_pre1_sd", "grad_k_over_l", "grad_cos")))
        early = probes.get(8 if pilot else 100, {})
        for metric in ("a_mse", "train_mse", "a_r2", "train_r2"):
            item["early_" + metric] = early.get(metric if r["method"] == 1 else "forced_" + metric)
            item["switch_gap_" + metric] = _diff(before.get(metric), before.get("forced_" + metric))
        for metric in ("a_mse", "train_mse", "path_rate", "x_amp", "h1_amp", "h2_amp", "pre1_sd",
                       "kl_per_n", "grad_k_over_l", "grad_cos"):
            item["switch_change_" + metric] = _diff(after.get(metric), before.get(metric))
        for metric in ("train_mse", "a_mse", "ell_per_n", "kl_per_n", "elbo_per_n"):
            prev, mid = (probes.get(s, {}).get(metric) for s in steps[-3:-1])
            item["late_change_" + metric] = _diff(last.get(metric), prev)
            a, b = _diff(mid, prev), _diff(last.get(metric), mid)
            item["late_reversal_" + metric] = a * b < 0 if None not in (a, b) else None
        forced, natural = before.get("forced_a_r2"), before.get("a_r2")
        item["lost_at_switch"] = (forced > 0 and natural <= 0) if None not in (forced, natural) else None
        item["already_nonpositive"] = forced <= 0 if forced is not None else None
        item["lost_route"] = (before["path_rate"] > 0 and last["path_rate"] == 0
                              if before.get("path_rate") is not None and last.get("path_rate") is not None else None)
        sensitivity.append(item)
    for block in groups(checkpoints, *DESIGN, "step").values():
        rec = dict(_pick(block[0], (*DESIGN, "step")), observed_n=sum(r["observed"] for r in block))
        for name in PROBES:
            values = _valid(r[name] for r in block)
            rec[name] = mean(values)
            rec[name + "_n"] = len(values)
        trajectories.append(rec)
    for block in groups(sensitivity, *DATA).values():
        for name in ("init_xmu_var", "init_kl1_per_n", "forced_pre1_sd", "pre1_sd", "grad_k_over_l",
                     "early_a_mse", "early_train_mse", "switch_gap_a_mse", "switch_change_a_mse",
                     "switch_change_path_rate", "late_change_a_mse"):
            values = _valid(r[name] for r in block)
            xy = [(r[name], r["r2"]) for r in block if None not in (r[name], r["r2"])]
            within.append(dict(_pick(block[0], DATA), measure=name, n=len(values),
                               mean=mean(values), sd=_sd(values), min=min(values, default=None),
                               max=max(values, default=None), paired_n=len(xy), correlation_r2=_corr(xy)))
    return dict(checkpoints=checkpoints, initialization=initialization, trajectories=trajectories,
                sensitivity=sensitivity, sensitivity_by_data=within)
