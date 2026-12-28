"""End-point estimands, accounting, and paired inference. Replication unit = dataset."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import math

import numpy as np

from .design import STAGES, BASE_LR


DESIGN = ("cohort", "scenario", "config_id", "endpoint")
DATA = (*DESIGN, "data_seed")
FIT = (*DATA, "r", "run_seed")
START = tuple(k for k in FIT if k != "endpoint")
RECIPE = ("p", "warmup", "policy", "lr", "jitter", "delta", "clip", "scale_clip", "made")
COSTS = ("train_s", "diag_s", "score_s", "replay_s", "wall_s", "attempt_s")
FLAGS = ("empty", "any_hidden_zero", "all_hidden_zero", "a_near_constant", "path_lt10")
STRUCTURE = ("tp", "fp", "tn", "fn", "tpr", "fpr", "fdp", "recall4", "recall6", "exact",
             "both_5_6", "both_7_8", "both_9_10", "path_rate", "path_mean", "path_max",
             "path_sparsity_pct", "joint_full_rate", "full_open", "edges_mean", "edges_pruned_mean",
             "edges_pip", *(f"{k}_{g}" for k in ("n", "open", "keep") for g in ("x","h1","h2","h3")))
CATEGORIES = ("unscorable", "nonpositive", "missing_structure", "full_open", "no_route", "success")
OUTCOMES = ("r2", "beta_5_6", "beta_7_8", "beta_9_10", *STRUCTURE, *FLAGS)
BOOT_SEED, REPS = 7210005, 10000
PROBES = ("w1_xmu_var", "w1_flow_draw_sd", "grad_l_l2", "grad_k_l2", "path_rate",
          "forced_train_r2", "forced_a_r2", "a_r2", "train_r2", "made_saturation",
          "shift_sd", "scale_sd", "relu3_dead", "h3_pip_count")


def key(row, keys):
    return tuple(row[k] for k in keys)


def pick(row, keys):
    return {k: row.get(k) for k in keys}


def groups(rows, *keys):
    by = {}
    for r in rows:
        by.setdefault(key(r, keys), []).append(r)
    return by


def finite(x):
    return x is not None and math.isfinite(x)


def mean(values):
    v = [x for x in values if finite(x)]
    return math.fsum(v)/len(v) if v else None


def total(values):
    v = list(values)
    return math.fsum(v) if all(map(finite, v)) else None


def scorable_a(r):
    return r["steps"] == r["endpoint"] and not r.get("numeric_failure") and finite(r.get("mse_a"))


def valid_a(r):
    return bool(scorable_a(r) and finite(r.get("q_a")) and r["q_a"] > 0
                and finite(r.get("a_sd")) and r["a_sd"] >= 1.e-4)


def _winner(block):
    return min((r for r in block if scorable_a(r)), key=lambda t: (t["mse_a"], t["r"]), default={})


def verify(rows, choices, plans):
    """Validate actual keys and rederive A choices without using B or structural data."""
    by = groups(rows, *DATA)
    locks = {key(c, DATA): c["r"] for c in choices}
    if not rows or len(locks) != len(choices) or by.keys() != locks.keys():
        raise ValueError("missing or duplicate A decisions")
    for k, block in by.items():
        if (sorted(t["r"] for t in block) != list(range(5))
                or any(r["run_seed"] != r["data_seed"]+r["r"] for r in block)):
            raise ValueError(f"bad start keys {k}")
        if _winner(block).get("r") != locks[k]:
            raise ValueError(f"A lock mismatch {k}")
    all_tasks = [t for p in plans.values() for t in p.get("tasks", ())]
    if all_tasks and (len(all_tasks) != len(rows) or
                      {key(t, FIT) for t in all_tasks} != {key(t, FIT) for t in rows}):
        raise ValueError("plan and endpoint keys differ")
    for block in groups(rows, "scenario", "data_seed").values():
        for name in ("data_hash", "split_hash"):
            if len({t.get(name) for t in block}) > 1:
                raise ValueError(f"inconsistent {name} in paired dataset")
    return locks


def _step(row):
    """A missing diagnostic remains missing. Never silently substitute a nearby step."""
    if row is None:
        return {}
    obs = dict(row)
    for k in ("shift_sd", "scale_sd"):
        if k not in obs:
            obs[k] = mean(row.get(f"made{i}_{r}_{k}") for i in range(1, 7) for r in ("u","v","tau"))
    if finite(row.get("a_mse")) and finite(row.get("train_mse")):
        obs["gap"] = row["a_mse"]-row["train_mse"]
    return obs


def attach_probes(row, run):
    by = {d["step"]: d for d in row.get("diagnostics", ())}
    for prefix, step in (("init", 0), ("w", run["warmup"]), ("post", run["warmup"]+75),
                         ("s500", 500), ("end", run["endpoint"])):
        point = _step(by.get(step))
        obs = ("w1_xmu_var",) if prefix == "init" else PROBES
        if prefix == "end":
            obs = (*obs, "train_mse", "a_mse", "gap", "x_pip_count")
        for name in obs:
            run[f"{prefix}_{name}"] = point.get(name)
    run["lost_after_w"] = (run["w_path_rate"] > 0 and run["end_path_rate"] == 0
                           if finite(run["w_path_rate"]) and finite(run["end_path_rate"]) else None)
    run["first_zero_post_w"] = min((i for i, d in by.items()
                                    if i > run["warmup"] and d.get("path_rate") == 0), default=None)


def cumulative_costs(runs, plans):
    """Keep chargeable stage increments separate from cumulative costs to each end point."""
    for block in groups(runs, *START).values():
        prev = None
        for r in sorted(block, key=lambda t: t["endpoint"]):
            if r["endpoint"] > 2000 and prev is None:
                raise ValueError("long endpoint without the 2000-step prefix")
            r["new_steps"] = max(0, r["steps"]-(prev["steps"] if prev else 0))
            for k in COSTS:
                r["new_"+k] = r.get(k)
                if prev:
                    r[k] = total([r[k], prev[k]])
            prev = r
        for k in COSTS:
            if finite(prev[k]) and not math.isclose(prev[k], math.fsum(t["new_"+k] for t in block)):
                raise ValueError(f"prefix accounting mismatch {k}")
    stages = groups(runs, "stage")
    results = []
    for stage in sorted(set(plans) | {k[0] for k in stages if k[0]},
                        key=lambda x: (STAGES.index(x) if x in STAGES else len(STAGES), x)):
        group = stages.get((stage,), [])
        rec = dict(stage=stage, **plans.get(stage, {}).get("counts", {}))
        rec.update(actual=len(group), numeric_n=sum(bool(t["numeric_failure"]) for t in group),
                   starts=sum(t["endpoint"] <= 2000 for t in group),
                   extended=sum(t["endpoint"] > 2000 for t in group),
                   steps=sum(t["new_steps"] for t in group),
                   replay_steps=sum(t.get("replay_steps") or 0 for t in group))
        rec.update({name: total(t["new_"+name] for t in group) for name in COSTS})
        results.append(rec)
    return results


def _selected(block, locked_r):
    any_success = any(t["success"] for t in block)
    rec = next((dict(t) for t in block if t["r"] == locked_r), None)
    if rec is None:
        if locked_r is not None:
            raise ValueError("locked start missing")
        rec = dict(pick(block[0], (*DATA, *RECIPE, "depth", "hidden", "stage")), r=None, run_seed=None,
                   category="unscorable", b_error="no_scorable_A", scorable=False, success=False,
                   structure_valid=False, stratum="unknown_structure", r2=None)
    for k in COSTS:
        rec["total_"+k] = total(t[k] for t in block)
    rec.update(subset_numeric_n=sum(bool(t["numeric_failure"]) for t in block),
               a_scorable_n=sum(t["a_scorable"] for t in block),
               a_valid_n=sum(t["a_valid"] for t in block), any_success=any_success,
               missed_success=any_success and not rec["success"] and rec["category"] not in
               ("unscorable", "missing_structure"),
               unknown_with_success=any_success and rec["category"] in ("unscorable", "missing_structure"))
    return rec


def select_locked(runs, locks):
    best, subsets = [], []
    for k, block in groups(runs, *DATA).items():
        rec = _selected(block, locks[k])
        if k[0] == "short":
            rec.update(category="probe", success=None, any_success=None, missed_success=None,
                       unknown_with_success=None, stratum="probe")
        best.append(rec)
        if k[0] != "confirm":
            continue
        for n in range(1, 6):
            for subset in combinations(block, n):
                winner = _selected(subset, _winner(subset).get("r"))
                if n == 5 and winner["r"] != rec["r"]:
                    raise ValueError("subset selection differs from A lock")
                slim = pick(winner, (*DATA, "r", "success", "r2", "category", "any_success",
                                     "missed_success", "unknown_with_success", "fp", "fn",
                                     *("total_"+k for k in COSTS)))
                subsets.append(dict(slim, k=n, subset=" ".join(str(t["r"]) for t in subset)))
    return best, subsets


def budgets(subsets):
    by_data, summary = [], []
    metrics = ("success", "r2", "fp", "fn", *("total_"+k for k in COSTS))
    for raw, dest, keys in ((subsets, by_data, DATA), (by_data, summary, DESIGN)):
        for block in groups(raw, *keys, "k").values():
            m = dict(pick(block[0], (*keys, "k")), n=len(block))
            for k in metrics:
                x = [t[k] for t in block if finite(t[k])]
                m[k], m[k+"_n"] = mean(x), len(x)
            dest.append(m)
    return by_data, summary


def summaries(runs, best):
    metrics, types, flags = [], [], []
    for mode, rows in (("single", runs), ("best5", best)):
        for identity, block in groups(rows, *DESIGN).items():
            if identity[0] == "short":
                continue
            tag = dict(pick(block[0], DESIGN), mode=mode)
            hist = Counter(r["category"] for r in block)
            rec = dict(tag, planned_n=len(block), **{c+"_n": hist[c] for c in CATEGORIES})
            if sum(rec[c+"_n"] for c in CATEGORIES) != len(block):
                raise ValueError("outcomes do not cover the denominator")
            rec["numeric_n"] = sum(r["subset_numeric_n"] if mode == "best5"
                                   else bool(r["numeric_failure"]) for r in block)
            rec["success_rate"] = rec["success_n"]/len(block)
            if mode == "best5":
                for k in ("any_success", "missed_success", "unknown_with_success"):
                    rec[k+"_n"] = sum(r[k] for r in block)
            for metric in OUTCOMES:
                valid = [r for r in block if finite(r.get(metric))]
                rec[metric] = mean(r[metric] for r in valid)
                rec[metric+"_n_obs"] = len(valid)
                rec["success_"+metric] = mean(r[metric] for r in valid if r["success"])
            scores = [r["r2"] for r in block if r["scorable"]]
            rec["r2_sd"] = float(np.std(scores, ddof=1)) if len(scores) > 1 else None
            for metric in COSTS:
                col = ("total_" if mode == "best5" else "") + metric
                rec["sum_"+metric] = total(r[col] for r in block)
                rec[metric] = rec["sum_"+metric]/len(block) if finite(rec["sum_"+metric]) else None
            metrics.append(rec)
            for group in ("success", "hidden_off", "other_failure", "unknown_structure"):
                cells = [r for r in block if r["stratum"] == group]
                part = dict(tag, stratum=group, n=len(cells), planned_n=len(block),
                            connected_n=sum((t.get("path_rate") or 0) > 0 for t in cells))
                for name in ("r2", "path_rate", "n_x", "fp", "fn", "recall6", "end_train_mse",
                             "end_a_mse", "end_gap", "end_train_r2", "end_a_r2", "lost_after_w"):
                    part[name] = mean(t.get(name) for t in cells)
                    part[name+"_n"] = sum(finite(t.get(name)) for t in cells)
                types.append(part)
            combinations_n = Counter(tuple(r.get(k) for k in ("category", *FLAGS)) for r in block)
            flags.extend(dict(tag, **dict(zip(("category", *FLAGS), event)), n=n)
                         for event, n in combinations_n.items())
    return metrics, types, flags


def stability(runs):
    out = []
    for cells in groups(runs, *DATA).values():
        use = [t["pip"][:t["p"]] > .5 for t in cells if t["structure_valid"]]
        jac = [np.count_nonzero(a & b)/np.count_nonzero(a | b) if (a | b).any() else 1.
               for a, b in combinations(use, 2)]
        row = dict(pick(cells[0], DATA), valid_structures=len(use), pairs=len(jac), jaccard=mean(jac))
        if cells[0]["cohort"] != "short":
            row["success_n"] = sum(t["success"] for t in cells)
        for metric in ("mse_a", "q_a", "r2"):
            v = [t[metric] for t in cells if finite(t[metric])]
            row[metric+"_n"], row[metric] = len(v), mean(v)
            row[metric+"_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
        out.append(row)
    return out


def latest(plans):
    return next((plans[k] for k in reversed(STAGES) if k in plans), {})


def contrasts(plans, runs):
    """Generate contrasts from physical designs and A-locked labels, never their B scores."""
    frozen = latest(plans).get("frozen", [])
    for (_, cohort), refs in groups(frozen, "scenario", "cohort").items():
        d = {r["label"]: key(r, DESIGN) for r in refs}
        for x, y in (("matched3", "matched2"), ("best3", "best2"),
                     ("matched2", "reference"), ("matched3", "reference"),
                     ("best2", "reference"), ("best3", "reference"),
                     ("best2", "matched2"), ("best3", "matched3"),
                     ("long2", "best2"), ("long3", "best3"),
                     ("long2", "prefix2"), ("long3", "prefix3"),
                     ("long3", "long2"), ("transfer_winner", "transfer_reference")):
            if x in d and y in d:
                yield x+"-"+y, d[x], d[y]
    dev = [v[0] for k, v in groups(runs, *DESIGN).items() if k[0] == "dev"]
    names = (*RECIPE, "hidden")
    base = {key(t, names): key(t, DESIGN) for t in dev if t["endpoint"] == 2000}
    s1 = {t["config_id"] for t in plans.get("s1", {}).get("refs", ())}
    for row in dev:
        def same(**changes):
            return base.get(key(dict(row, **changes), names))
        candidates = []
        if row["endpoint"] > 2000:
            candidates.append(("extended-prefix", same()))
        else:
            if row["config_id"] in s1:
                if row["hidden"] == "20x20x20":
                    candidates.append(("matched3-matched2", same(hidden="20x40")))
                if row["policy"] != "fixed":
                    candidates.append(("local-base", same(policy="fixed", lr=BASE_LR)))
                    candidates.append(("local-global", same(policy="fixed")))
                elif row["lr"] != BASE_LR:
                    candidates.append(("global-base", same(lr=BASE_LR)))
            if row["warmup"] != 225:
                candidates.append(("warmup-225", same(warmup=225)))
            for name, default in (("jitter", .05), ("delta", 2.25), ("made", 64),
                                  ("clip", 40000), ("scale_clip", 3.)):
                if row[name] != default:
                    candidates.append((name+"-default", same(**{name: default})))
        for contrast, b in candidates:
            if b is not None:
                yield contrast, key(row, DESIGN), b


@lru_cache(maxsize=None)
def _weights(n):
    # Group repeated draws by multiplicities (only 10 possible for n=3).
    ix = np.random.default_rng(BOOT_SEED).integers(n, size=(REPS, n))
    return np.unique(np.eye(n, dtype=int)[ix].sum(axis=1), axis=0, return_counts=True)


def interval(values):
    """Paired block bootstrap. A resample with no usable pair is omitted, never filled."""
    if not any(map(finite, values)):
        return None, None
    weights, counts = _weights(len(values))
    x = np.asarray(values, float)
    den = (weights*np.isfinite(x)).sum(axis=1)
    num = (weights*np.nan_to_num(x)).sum(axis=1)
    use = den > 0
    sims = np.repeat(num[use]/den[use], counts[use])
    return np.quantile(sims, [.025, .975]).tolist()


def paired(runs, best, plans):
    main = ("r2", "success", "tpr", "fpr", "fp", "fn", "fdp", "recall4", "recall6",
            "n_x", "path_rate", "path_mean", "path_sparsity_pct", "edges_pruned_mean",
            "a_near_constant", "all_hidden_zero", "path_lt10", "end_gap", *COSTS)
    summary, detail = [], []
    contrasts_list = list(contrasts(plans, runs))
    for mode, all_rows in (("single", runs), ("best5", best)):
        by_design = groups(all_rows, *DESIGN)
        for name, a, b in contrasts_list:
            by_a = groups(by_design[a], "data_seed")
            by_b = groups(by_design[b], "data_seed")
            if by_a.keys() != by_b.keys():
                raise ValueError("datasets differ across a paired contrast")
            tag = dict(cohort=a[0], scenario=a[1], contrast=name, mode=mode,
                       left=a[2], left_endpoint=a[3], right=b[2], right_endpoint=b[3])
            extra = ()
            if mode == "single" and name in ("jitter-default", "local-base", "global-base",
                                             "local-global", "scale_clip-default", "warmup-225"):
                extra = ("init_w1_xmu_var", *[prefix+"_"+k for prefix in ("w", "post", "s500")
                                              for k in PROBES])
            for sample in ("all", "both_success"):
                metrics = (*main, *extra) if sample == "all" else ("r2", "fp", "fn", "recall6", "path_rate")
                cells = []
                for ds in sorted(by_a):
                    pairs = list(zip(by_a[ds], by_b[ds], strict=True))
                    if mode == "single" and any(x["r"] != y["r"] for x, y in pairs):
                        raise ValueError("unpaired starts")
                    common = [(x, y) for x, y in pairs if x["success"] and y["success"]]
                    use = pairs if sample == "all" else common
                    t = dict(tag, sample=sample, data_seed=ds[0], planned_pairs=len(pairs),
                             common_success=len(common))
                    for metric in metrics:
                        col = "total_"+metric if mode == "best5" and metric in COSTS else metric
                        deltas = [float(x[col])-float(y[col]) for x, y in use
                                  if finite(x.get(col)) and finite(y.get(col))]
                        t["delta_"+metric], t[metric+"_n"] = mean(deltas), len(deltas)
                    cells.append(t)
                result = dict(tag, sample=sample, data_n=len(cells),
                              planned_pairs=sum(t["planned_pairs"] for t in cells),
                              common_success=sum(t["common_success"] for t in cells),
                              common_success_data=sum(t["common_success"] > 0 for t in cells))
                for metric in metrics:
                    values = [t["delta_"+metric] for t in cells]
                    result[metric+"_n"] = sum(t[metric+"_n"] for t in cells)
                    result[metric+"_n_data"] = sum(map(finite, values))
                    result["delta_"+metric] = mean(values)
                    result[metric+"_lo"], result[metric+"_hi"] = interval(values)
                summary.append(result)
                detail.extend(cells)
    return summary, detail


# Scalar return package. Additional layer-by-role details remain in diagnostics.json.gz on MSI.
CHECK = ("train_mse", "a_mse", "gap", "train_r2", "a_r2", "train_pred_sd", "a_pred_sd",
         "forced_train_mse", "forced_a_mse", "forced_train_r2", "forced_a_r2",
         "forced_train_pred_sd", "forced_a_pred_sd", "ell_per_n", "kl_per_n", "elbo_per_n",
         "probe_forced", "lr_base", "lr_made", "clip_rate", "grad_pre", "grad_check_rel",
         "w1_xmu_var", "w1_sampling_var", "w1_sampling_var_mc", "w1_loc_rms", "w1_sd",
         "w1_nominal_sd", "w1_sd_le_floor", "w1_sd_lt_floor", "w1_sd_ge_ceiling",
         "w1_sd_gt_ceiling", "w1_flow_draw_sd", "pre1_sd", "forced_pre1_sd", "shift_sd",
         "scale_sd", "made_saturation", "made_rank", "made_dead", "made_boundary_active",
         "path_rate", "hidden_paths", "edges", "tau_x_mean", "tau_h_mean",
         *(f"{layer}_{name}" for layer in ("x", "h1", "h2", "h3")
           for name in ("pip_count", "retained", "closed", "transition", "saturated", "amp")),
         *(f"relu{i}_{name}" for i in (1, 2, 3) for name in ("dead", "rank", "active")),
         *(f"{part}{name}" for part in ("", "w1_loc_", "w1_logsd_", "other_u_", "v_", "tau_", "made_")
           for name in ("grad_l_l2", "grad_k_l2", "grad_k_over_l", "grad_cos", "update_rms", "relative_update")))
INIT = ("init_jitter", "init_target_sd", "init_effective_sd", "init_jitter_var",
        "init_sampling_theory", "init_expected_kl1_per_n", "init_kl1_per_n", "init_kl1_mc_per_n",
        "init_kl_per_n", "init_xmu_var", "init_sampling_var", "init_sampling_var_mc",
        "init_bias_loc_rms", "init_bias_var", "pre1_sd", "forced_pre1_sd")
TRACK = (*PROBES, "train_mse", "a_mse", "gap", "forced_a_mse", "x_pip_count",
         "h1_pip_count", "h2_pip_count", "hidden_paths", "edges", "relu1_dead", "relu2_dead",
         "relu1_rank", "relu2_rank", "relu3_rank", "h3_closed", "w1_sampling_var_mc",
         "w1_nominal_sd", "w1_sd", "w1_sd_le_floor", "w1_loc_rms", "pre1_sd", "forced_pre1_sd",
         "grad_k_over_l", "grad_cos", "clip_rate", "relative_update", "made_grad_k_over_l",
         "made_grad_l_l2", "made_grad_k_l2", "made_rank", "made_dead", "made_boundary_active")
CP_KEYS = (*FIT, "warmup", "step", "relative_step", "category", "selected", "stratum")


def checkpoints(raw, runs):
    for row, run in zip(raw, runs, strict=True):
        tag = pick(run, CP_KEYS)
        for d in row.get("diagnostics", ()):
            step = d["step"]
            point = _step(d)
            yield dict(tag, **pick(point, CHECK), step=step, relative_step=step-run["warmup"])


def initial(raw, runs):
    for row, run in zip(raw, runs, strict=True):
        start = next((d for d in row.get("diagnostics", ()) if not d["step"]), None)
        yield dict(pick(run, FIT), **pick(start or {}, INIT))


def inclusion(runs):
    # Exactly 500 draws, hence 3 decimal places suffice. No node identity is
    # aligned across initializations. Each row follows X, H1, H2, [H3].
    for run in runs:
        pip = run["pip"]
        text = "" if pip is None else " ".join(f"{v:.3f}" for v in pip)
        yield dict(pick(run, FIT), p=run["p"], hidden=run["hidden"], pip=text)


def trajectories(raw, runs):
    """Empirical distribution over starts, both unconditional and by final outcome."""
    for _, positions in groups_index(runs).items():
        tags = pick(runs[positions[0]], DESIGN)
        by = {}
        for i in positions:
            for cp in checkpoints([raw[i]], [runs[i]]):
                by.setdefault(cp["step"], []).append(cp)
        for step, block in sorted(by.items()):
            labels = ["all", *sorted({r["stratum"] for r in block} - {"probe"})]
            for label in labels:
                cells = block if label == "all" else [r for r in block if r["stratum"] == label]
                rec = dict(tags, step=step, relative_step=block[0]["relative_step"],
                           stratum=label, n=len(cells))
                for k in TRACK:
                    x = sorted(t[k] for t in cells if finite(t[k]))
                    rec[k+"_n"] = len(x)
                    if x:
                        rec[k+"_mean"] = mean(x)
                        for q, suffix in ((.5, "_median"), (.1, "_p10")):
                            a = q*(len(x)-1)
                            j = int(a)
                            rec[k+suffix] = x[j] + (a-j)*(x[math.ceil(a)]-x[j])
                yield rec


def groups_index(runs):
    out = {}
    for i, t in enumerate(runs):
        out.setdefault(key(t, DESIGN), []).append(i)
    return out


def diagnostics(raw, runs):
    return {"checkpoints.csv.gz": (checkpoints(raw, runs), (*CP_KEYS, *CHECK)),
            "initialization.csv": (initial(raw, runs), (*FIT, *INIT)),
            "inclusion.csv.gz": (inclusion(runs), (*FIT, "p", "hidden", "pip")),
            "trajectories.csv.gz": (trajectories(raw, runs), (*DESIGN, "step", "relative_step", "stratum", "n",
                                    *(k+"_"+s for k in TRACK for s in ("n", "mean", "median", "p10"))))}


