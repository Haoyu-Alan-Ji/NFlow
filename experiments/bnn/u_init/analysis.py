"""Post-lock summaries for first-layer U initialization and ten-start confirmation."""
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from ..depth_tuning import analysis as old, stats as prior
from ..depth_tuning.analysis import structure
from ..depth_tuning.stats import finite, groups, mean, pick
from . import CPU, report, stats

FLOW = tuple(f"flow{i}_w1_{item}" for i in range(1,7)
             for item in ("in_sd", "out_sd", "shift_mean", "shift_sd", "scale_mean",
                          "scale_sd", "saturation"))
NEURONS = tuple(k+"_"+str(i) for i in range(1,21) for k in ("xw1_var", "natural_pre1_var"))
DIRECTIONS = (*(f"{w}_{variant}{col}" for w in ("loc", "flow", "flow_draw")
                for variant in ("", "random_", "shuffled_") for col in ("energy", "load")),
              "loc_initial_cos2", "flow_initial_cos2", "flow_draw_initial_cos2",
              *(f"{g}_{item}" for g in ("candidate","random","shuffled")
                for item in ("joint","gate_product")))
TRACE = ("w1_mean_rms", "w1_mean_minus_loc_rms", "xw1_var", "natural_pre1_var", *DIRECTIONS)
HEAD_UPDATES = tuple(f"w1_{which}_{suffix}_update_rms" for which in ("scale","shift")
                     for suffix in ("weight","bias"))
CHECK = (*prior.CHECK, *TRACE, *FLOW, *NEURONS, "lr_w1_scale", "lr_w1_shift", *HEAD_UPDATES)
POINT = (*stats.FIT, "name", "step", "relative_step", "category", "failure_type")
FAILURES = ("unscorable", "missing_structure", "success", "near_constant", "hidden_off",
            "no_route", "all_input_gap", "all_inputs", "other_connected")
EVENTS = (*(f"pip_{i}" for i in range(5,11)), *(f"amp_{i}" for i in range(5,11)),
          *(f"{x}_{ij}" for ij in stats.PAIRS for x in ("joint", "gate_product")))
EDGE = tuple(f"{x}_{ij}" for ij in stats.PAIRS
             for x in ("candidate","applied","loc_load","flow_load","flow_sd",
                       "loc_energy","flow_energy","both","beta"))
TAGS = (*stats.DESIGN, "name", "hidden", "u", "schedule")
INIT = ("overlap", "objective_start", "objective_end", "kl_before", "kl_after",
        "row_error", "energy_error", "gram_error", "sv_error")


def projection(row):
    """Fit only in centered B component space. Preserve signs and actual denominators."""
    truth = np.asarray(row["b"], np.float64).ravel()
    pred = np.asarray(row["pred_b"], np.float64).ravel()
    h = np.asarray(row["components"], np.float64)
    if h.shape != (len(truth), 3) or not np.isfinite(h).all():
        raise ValueError("Missing or invalid B directions")
    h = h - h.mean(0)
    u, s, _ = np.linalg.svd(h, full_matrices=False)
    rank = int(np.count_nonzero(s > s.max()*np.finfo(float).eps*max(h.shape)))
    basis = u[:, :rank]
    center = truth-truth.mean()
    baseline = float(center@center)
    err = truth-pred
    start = float(np.square(basis.T@truth).sum())
    end = float(np.square(basis.T@err).sum())
    improvement = (start-end)/baseline if baseline > 0 else None
    if not finite(improvement):
        raise ValueError("Invalid contribution denominator or numerical overflow")
    if rank == 3:
        q, _ = np.linalg.qr(h, mode="reduced")
        # The independent QR route catches wrong centering, axis and sign choices.
        check = ((q.T@pred) @ (q.T@(2*truth-pred))) / baseline
        if not np.isclose(improvement, check, atol=1.e-11, rtol=1.e-10):
            raise ValueError("Inconsistent projection")
    return dict(c_h=improvement, projection_rank=rank, projection_truth_ss=start,
                projection_error_ss=end, b_total_ss=baseline)


def tail_events(gates, amplitudes):
    """Compute joint probabilities and continuous products from matched draws."""
    g = np.asarray(gates)[:, 4:10]
    a = np.asarray(amplitudes)[:, 4:10].astype(float)
    if g.shape != a.shape or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1.000001:
        raise ValueError("Invalid simultaneous gate amplitudes")
    out = {}
    for col, label in enumerate(stats.PAIRS):
        i = 2*col
        out["joint_"+label] = float((g[:, i].astype(bool) & g[:, i+1].astype(bool)).mean())
        out["gate_product_"+label] = float((a[:, i]*a[:, i+1]).mean())
        for j in (i, i+1):
            out[f"pip_{j+5}"] = float(g[:, j].mean())
            out[f"amp_{j+5}"] = float(a[:, j].mean())
    return out


def _stratum(run):
    if run["unknown"]:
        return "unscorable" if not run["scorable"] else "missing_structure"
    if run["corrected"]:
        return "success"
    for flag, name in (("b_near_constant","near_constant"), ("all_hidden_zero","hidden_off"),
                       ("no_route","no_route"), ("all_input_gap","all_input_gap"),
                       ("all_inputs","all_inputs")):
        if run[flag]:
            return name
    return "other_connected"


def score(row):
    cfg = row["config"]
    run = old.score(row)
    if CPU:
        run.update(pick(row, ("device", "cpu_model", "cpu_threads", "peak_rss_mb")))
        threads, elapsed = run["cpu_threads"], run["attempt_s"]
        run["attempt_thread_hours"] = (elapsed*threads/3600
                                       if finite(threads) and finite(elapsed) else None)
    run["warmup"] = row.get("warmup", cfg["warmup"])
    prior.attach_probes(row, run)
    run.update(pick(cfg, ("u", "alpha", "schedule", "base_id")))
    run["name"] = (run["u"] if cfg["p"] == 200 else run["hidden"]) + "-" + run["schedule"]
    run["unknown"] = not run["scorable"] or not run["structure_valid"]
    run["b_near_constant"] = run["b_sd"] < 1.e-4 if run["scorable"] else None
    run["weak_positive"] = 0 < run["r2"] < .001 if run["scorable"] else None
    run["corrected"] = bool(run["success"] and not run["b_near_constant"])
    run["reclassified"] = run["success"] != run["corrected"]
    run["corrected_category"] = "near_constant" if run["reclassified"] else run["category"]
    if run["scorable"]:
        run.update(projection(row))
        run["r2_minus_c_h"] = run["r2"]-run["c_h"]
    if run["structure_valid"]:
        run["all_inputs"] = run["n_x"] == cfg["p"]
        run["all_hidden"] = all(run[f"n_h{i}"] == h for i,h in enumerate(cfg["hidden"],1))
        run["pair_count"] = sum(run["both_"+s] for s in stats.PAIRS)
        run["any_pair"] = run["pair_count"] > 0
        run.update(tail_events(row["gates"], row["amplitudes"]))
        run["all_input_gap"] = (run["all_inputs"] and not run["corrected"]
                                and finite(run["end_train_r2"]) and run["end_train_r2"] > 0
                                and finite(run["end_a_r2"]) and run["end_a_r2"] <= 0)
    run["failure_type"] = _stratum(run)
    run.pop("stratum",None)
    by = {d["step"]: d for d in row.get("diagnostics", [])}
    for prefix, step in (("init", 0), ("w", run["warmup"]), ("post", run["warmup"]+75),
                         ("end", run["endpoint"])):
        cp = by.get(step,{})
        for metric in ("xw1_var", "natural_pre1_var", "loc_energy", "flow_energy",
                       "loc_load", "flow_load", "flow_random_energy", "flow_random_load"):
            run[prefix+"_"+metric] = cp.get(metric)
    return run


def _initial(row, run):
    init = row.get("audit",{}).get("initialization",{})
    rec = dict(pick(run, (*stats.FIT,"name","alpha")), **pick(init, INIT))
    cp = next((q for q in row.get("diagnostics",[]) if q["step"] == 0), {})
    rec.update(pick(cp, prior.INIT))
    if not init:
        return rec
    for k in ("edges", "shuffled", "random", "applied_edges", "unchanged_edges",
              "signs", "weights", "rows", "zero_rows", "fallback_rows", "permutation"):
        rec[k] = json.dumps(init.get(k), separators=(",",":"))
    edges = {tuple(sorted(x)) for x in init["edges"]}
    shuffled = {tuple(sorted(x)) for x in init["shuffled"]}
    if (len(edges) != 10 or len(shuffled) != 10 or any(i == j for i, j in shuffled)
            or Counter(v for e in edges for v in e) != Counter(v for e in shuffled for v in e)
            or not math.isclose(len(edges & shuffled)/10, init["overlap"])):
        raise ValueError("Invalid shuffled-edge receipt")
    return rec


def _tail_alignment(init):
    out = {}
    for j, name in enumerate(("edges", "applied_edges")):
        for slot, edge in enumerate(init.get(name, [])):
            pair = "_".join(str(v+1) for v in sorted(edge))
            if pair in stats.PAIRS:
                out[(j, pair)] = slot
    return out


def _interaction(row, run, events, init, alignment, i):
    out = dict(events)
    for num, pair in enumerate(stats.PAIRS):
        col = 4+num*2
        slot = alignment.get((0,pair))
        if init:
            out["candidate_"+pair] = slot is not None
            out["applied_"+pair] = (1,pair) in alignment
        out["both_"+pair] = bool(out[f"pip_{col+1}"]>.5 and out[f"pip_{col+2}"]>.5)
        if i is None:
            out["beta_"+pair] = run.get("beta_"+pair)
            continue
        for label, field in (("loc","probe_loc"), ("flow","probe_flow_mean")):
            if row.get(field) is None:
                continue
            w = row[field][i]
            out[label+"_load_"+pair] = float(np.abs(w[:,col:col+2]).min(1).max())
            if slot is not None:
                ids = init["edges"][slot]
                r = w[init["rows"][slot]].astype(float)
                den = 2*float(r@r)
                if den:
                    out[label+"_energy_"+pair] = float(r[ids] @ init["signs"][slot])**2/den
        if row.get("probe_flow_sd") is not None:
            out["flow_sd_"+pair] = float(row["probe_flow_sd"][i,:,col:col+2].mean())
    return out


def _diagnostics(row, run, checks, interactions):
    init = row.get("audit",{}).get("initialization",{})
    alignment = _tail_alignment(init)
    tag = pick(run, POINT)
    for i, d in enumerate(row.get("diagnostics", [])):
        step = d["step"]
        labels = dict(tag, step=step, relative_step=step-run["warmup"])
        checks.append(dict(labels, **pick(prior._step(d), CHECK)))
        if row.get("probe_gates") is not None:
            gate = row["probe_gates"][i]
            if gate.shape[0] != 64:
                raise ValueError("Invalid diagnostic draw count")
            evt = tail_events(gate, row["probe_amplitudes"][i])
            inter = _interaction(row, run, evt, init, alignment, i)
            interactions.append(dict(labels, readout="probe", draws=64, **inter))
    if run["structure_valid"]:
        inter = _interaction(row, run, pick(run, EVENTS), init, alignment, None)
        interactions.append(dict(tag, step=run["endpoint"], relative_step=run["endpoint"]-run["warmup"],
                                 readout="final", draws=500, **inter))


def _trajectory(checks):
    rows = []
    for k, block in groups(checks,*stats.DESIGN,"name","step").items():
        tag = pick(block[0], (*stats.DESIGN,"name","step","relative_step"))
        rec = dict(tag, n=len(block))
        for metric in (*prior.PROBES,*TRACE,*FLOW,*HEAD_UPDATES,"train_mse","a_mse","gap","forced_a_r2",
                       "x_pip_count","h1_pip_count","h2_pip_count","h3_pip_count",
                       "hidden_paths","edges","relu1_dead","relu2_dead","clip_rate","relative_update"):
            obs = sorted(t[metric] for t in block if finite(t[metric]))
            rec[metric+"_n"] = len(obs)
            rec[metric] = mean(obs)
            rec[metric+"_median"] = float(np.median(obs)) if obs else None
        rows.append(rec)
    return rows


def _failures(runs, winners):
    for mode, rows in (("single",runs), ("winner",winners)):
        fields = (*TAGS,"mode") if mode == "winner" else TAGS
        for _, block in groups(rows,*fields).items():
            tag = pick(block[0], fields)
            tag.setdefault("mode",mode)
            hist = Counter(r["failure_type"] for r in block)
            if sum(hist[s] for s in FAILURES) != len(block):
                raise ValueError("Failure categories not exhaustive")
            for label in FAILURES:
                sub = [t for t in block if t["failure_type"] == label]
                rec = dict(tag, failure_type=label, n=len(sub), planned_n=len(block),
                           cases=" ".join(f"{t['data_seed']}/{t['r']}" for t in sub))
                for k in ("r2","fp","fn","recall6","any_pair","c_h","path_rate","end_gap"):
                    rec[k] = mean(t.get(k) for t in sub)
                for k in ("success","corrected","reclassified","weak_positive","b_near_constant",
                          "a_near_constant","all_inputs","all_hidden","no_route","all_hidden_zero",
                          "path_lt10","any_pair","all_input_gap"):
                    rec[k+"_n"] = sum(bool(t.get(k)) for t in sub)
                yield rec


def _costs(runs, registered):
    for stage, group in groups(runs,"stage").items():
        stage = stage[0]
        if len(registered[stage]["tasks"]) != len(group):
            raise ValueError("Unexpected count at "+stage)
        rec = dict(stage=stage, n=len(group), steps=sum(t["steps"] for t in group),
                   numeric_n=sum(bool(t["numeric_failure"]) for t in group),
                   prev_attempts=sum(t.get("prior_attempts") or 0 for t in group),
                   **{k:prior.total(t.get(k) for t in group) for k in stats.COSTS})
        if CPU:
            rec.update(cpu_models=" | ".join(sorted({t["cpu_model"] for t in group if t["cpu_model"]})),
                       cpu_threads=" ".join(map(str,sorted({t["cpu_threads"] for t in group if t["cpu_threads"]}))),
                       peak_rss_mb=max((t["peak_rss_mb"] for t in group if finite(t["peak_rss_mb"])), default=None))
        yield rec


def summarize(rows, choices, registered, out, score_summary):
    """Consume predictions one fit at a time. Keep scalar probes, never all draws in memory."""
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    runs, checks, interactions, initial = [], [], [], []
    for row in rows:
        run = score(row)
        runs.append(run)
        initial.append(_initial(row,run))
        _diagnostics(row,run,checks,interactions)
    locks = stats.verify(runs, choices, registered)
    overview,winners,by_data,k_summary,aligned = stats.budgets(runs,locks)
    decisions = registered.get("final",{}).get("decisions",{})
    paired, paired_data = stats.paired(aligned,decisions)
    costs = list(_costs(runs,registered))
    failures = list(_failures(runs,winners))
    diag = _trajectory(checks)
    reclass = [dict(pick(r, (*stats.FIT,"name","r2","b_sd","path_rate","selected_full",
                             "selected_first5")),reason="b_sd_below_1e-4")
               for r in runs if r["reclassified"]]
    tables = {"runs.csv":runs, "winners.csv":winners, "overview.csv":overview,
              "k_by_data.csv.gz":by_data, "k_summary.csv":k_summary,
              "paired_by_data.csv.gz":paired_data, "paired.csv":paired, "failure_types.csv":failures,
              "costs.csv":costs, "initialization.csv":initial, "diagnostics.csv":diag}
    counts = {}
    for name, table in tables.items():
        counts[name] = old._csv(out/name, table, None if table else ["cohort","scenario","config_id"])
    counts["reclassified.csv"] = old._csv(out/"reclassified.csv",reclass,
            (*stats.FIT,"name","r2","b_sd","path_rate","selected_full","selected_first5","reason"))
    counts["checkpoints.csv.gz"] = old._csv(out/"checkpoints.csv.gz",checks,(*POINT,*CHECK),True)
    counts["interaction.csv.gz"] = old._csv(out/"interaction.csv.gz",interactions,
            (*POINT,"readout","draws",*EVENTS,*EDGE),True)
    counts["inclusion.csv.gz"] = old._csv(out/"inclusion.csv.gz",prior.inclusion(runs),
            (*prior.FIT,"p","hidden","pip"))
    summary = dict(run_id=row.get("run_id"), revision=row.get("revision"), runs=len(runs),
                   numeric_failures=sum(bool(r["numeric_failure"]) for r in runs),
                   groups=len(locks), subsets=sum(len(c) for k,c in locks.items() if k[0]=="confirm"),
                   changed=len(reclass), bootstrap_seed=stats.BOOT_SEED, bootstrap_replicates=stats.REPS,
                   tables=counts, costs=costs, candidate_scores=score_summary,
                   overview=[pick(t, (*TAGS, "mode","planned_n","success_n","corrected_n",
                                     "any_success_n","missed_success_n","unknown_n","r2","r2_n_obs",
                                     "success_r2","success_r2_n_obs","corrected_r2","c_h","any_pair",
                                     "fp","fn","recall6","path_rate","attempt_s")) for t in overview])
    if CPU:
        summary["device"] = "cpu"
        summary["attempt_thread_hours"] = prior.total(c["attempt_thread_hours"] for c in costs)
        for dest, row in zip(summary["overview"],overview,strict=True):
            dest.update(pick(row, ("any_corrected_n", "missed_corrected_n", "unknown_with_corrected_n",
                                   "attempt_thread_hours")))
    if "confirm" in registered and (len(runs),len(locks),summary["subsets"]) != (2075,255,163680):
        raise ValueError("Wrong final study denominator")
    (out/"summary.json").write_text(json.dumps(summary, allow_nan=False, ensure_ascii=False,
                                               sort_keys=True, indent=2)+"\n",encoding="utf8",newline="\n")
    report.render(out, tables, decisions, summary)
    return summary
