"""A-locked subsets and comparisons. Each dataset contributes once per estimand."""
from collections import defaultdict
from functools import lru_cache
import math

import numpy as np

from ..depth_tuning.stats import (finite, groups, key, mean, pick, scorable_a, total,
                                  COSTS, STRUCTURE)
from . import CPU

if CPU:
    COSTS = (*COSTS, "attempt_thread_hours")

REPS, BOOT_SEED = 10_000, 835091
DESIGN = ("cohort", "scenario", "config_id")
DATA = (*DESIGN, "data_seed")
FIT = (*DATA, "r", "run_seed")
RECIPE = ("name", "hidden", "p", "depth", "warmup", "u", "alpha", "schedule", "base_id")
PAIRS = ("5_6", "7_8", "9_10")
OUTCOME = ("r2", "c_h", "r2_minus_c_h", "b_sd", "any_pair", "pair_count",
           *(f"beta_{ij}" for ij in PAIRS), *(f"pip_{i}" for i in range(5, 11)),
           *(f"joint_{ij}" for ij in PAIRS), *(f"gate_product_{ij}" for ij in PAIRS),
           *STRUCTURE, "no_route", "all_inputs", "all_hidden", "empty",
           "all_hidden_zero", "any_hidden_zero", "path_lt10", "a_near_constant",
           "b_near_constant", "weak_positive", "all_input_gap", "end_gap", "w_w1_flow_draw_sd",
           "w_xw1_var", "w_natural_pre1_var", "end_w1_flow_draw_sd", "end_xw1_var",
           "end_natural_pre1_var", "w_flow_energy", "w_flow_load", "post_flow_energy",
           "post_flow_load", "end_flow_energy", "end_flow_load")
EVENTS = ("success", "corrected", "any_success", "any_corrected", "missed_success",
          "missed_corrected", "unknown", "unselected", "unknown_with_success",
          "unknown_with_corrected", "reclassified")
CONTRAST = ("success", "corrected", "r2", "c_h", "r2_minus_c_h", "recall4", "recall6",
            "any_pair", "pair_count", "tp", "fp", "fn", "tpr", "fpr", "fdp", "exact",
            "path_rate", "path_sparsity_pct", "all_inputs", "all_input_gap", "all_hidden_zero",
            "no_route", "b_near_constant", "end_gap", "w_w1_flow_draw_sd", "w_xw1_var",
            "w_natural_pre1_var", "end_w1_flow_draw_sd", "end_xw1_var", "end_natural_pre1_var",
            "w_flow_energy", "post_flow_energy", "w_flow_load", "post_flow_load",
            *(f"beta_{ij}" for ij in PAIRS), *COSTS)
if CPU:
    CONTRAST += ("any_success", "any_corrected", "missed_success", "missed_corrected")
MODES = ("single", "first5", "enum5", "best10")
COMMON = ("r2", "c_h", "recall6", "any_pair", "fp", "fn", "path_rate")


def verify(runs, choices, registered):
    """Read the lock and independently reconstruct every full and subset choice."""
    actual = [key(r, FIT) for r in runs]
    planned = [key(t, FIT) for p in registered.values() for t in p.get("tasks", ())]
    if not actual or len(actual) != len(set(actual)) or sorted(actual) != sorted(planned):
        raise ValueError("Scored and planned start keys disagree")
    for block in groups(runs, "scenario", "data_seed").values():
        if any(len({r.get(x) for r in block}) != 1 for x in ("split_hash", "data_hash")):
            raise ValueError("Unpaired data")
    locks = defaultdict(dict)
    for c in choices:
        k = key(c, DATA)
        mask = c["mask"]
        if mask in locks[k] or mask.bit_count() != c.get("k", mask.bit_count()):
            raise ValueError("Duplicate or invalid selection mask")
        locks[k][mask] = c["r"]
    by = groups(runs, *DATA)
    if by.keys() != locks.keys():
        raise ValueError("A lock does not cover exactly the scored keys")
    for k, block in by.items():
        n = {"dev": 5, "confirm": 10, "pilot": 1}[k[0]]
        if (sorted(r["r"] for r in block) != list(range(n))
                or any(r["run_seed"] != r["data_seed"]+r["r"] for r in block)):
            raise ValueError(f"Start indices differ for {k}")
        full = (1 << n)-1
        expected = set(range(1, full+1)) if k[0] == "confirm" else {full}
        if locks[k].keys() != expected:
            raise ValueError("A subset count or mask mismatch")
        order = [r["r"] for r in sorted(filter(scorable_a, block), key=lambda t: (t["mse_a"], t["r"]))]
        for mask, r in locks[k].items():
            if next((i for i in order if mask & (1 << i)), None) != r:
                raise ValueError(f"A winner mismatch {k} {mask}")
        for r in block:
            r["selected_full"] = r["r"] == locks[k][full]
            r["selected_first5"] = n >= 5 and r["r"] == locks[k][31]
    return locks


def _vectors(block, lock):
    """All columns share the same mask order. -1 indexes the missing-choice sentinel."""
    n = len(block)
    masks = np.array(sorted(lock), dtype=int)
    used = (masks[:, None] & (1 << np.arange(n))) != 0
    idx = np.array([-1 if lock[i] is None else lock[i] for i in masks], dtype=int)
    vals = dict(mask=masks, k=used.sum(1), r=idx, unselected=idx < 0)
    for col in ("success", "corrected", "reclassified", "unknown"):
        arr = np.array([t[col] for t in block]+[col == "unknown"], dtype=bool)
        vals[col] = arr[idx]
        if col in ("success", "corrected"):
            vals["any_"+col] = (used & arr[:-1]).any(1)
    for col in ("success", "corrected"):
        vals["missed_"+col] = vals["any_"+col] & ~vals[col] & ~vals["unknown"]
        vals["unknown_with_"+col] = vals["any_"+col] & vals["unknown"]
    for col in OUTCOME:
        values = np.array([r.get(col) for r in block]+[np.nan], dtype=float)
        vals[col] = values[idx]
    for col in COSTS:
        a = np.array([r.get(col) for r in block], dtype=float)
        vals[col] = np.where(used, a, 0.).sum(1)
    return vals


def _finite_mean(x):
    z = x[np.isfinite(x)]
    return float(z.mean()) if z.size else None


def _cell(tag, vals, idx):
    row = dict(tag, planned_n=len(idx))
    for col in EVENTS:
        count = int(vals[col][idx].sum())
        row[col+"_n"] = count
        row[col+"_rate"] = count/len(idx)
    for prefix in ("", "success_", "corrected_"):
        sub = idx if not prefix else idx[vals[prefix[:-1]][idx]]
        for col in (OUTCOME if prefix else (*COSTS, *OUTCOME)):
            v = vals[col][sub]
            row[prefix+col] = _finite_mean(v)
            row[prefix+col+"_n_obs"] = int(np.isfinite(v).sum())
    return row


def _aggregate(tag, cells):
    """Average within a dataset first, even for conditional means and missing values."""
    row = dict(tag, data_n=len(cells), planned_n=sum(t["planned_n"] for t in cells))
    for col in EVENTS:
        row[col+"_n"] = sum(t[col+"_n"] for t in cells)
        row[col+"_rate"] = mean(t[col+"_rate"] for t in cells)
        row[col+"_data_n"] = sum(t[col+"_n"] > 0 for t in cells)
    for prefix in ("", "success_", "corrected_"):
        for name in (OUTCOME if prefix else (*COSTS, *OUTCOME)):
            col = prefix+name
            row[col] = mean(t[col] for t in cells)
            row[col+"_n_obs"] = sum(t[col+"_n_obs"] for t in cells)
            row[col+"_data_n"] = sum(finite(t[col]) for t in cells)
    return row


def _chosen(block, vals, mode, i):
    r = int(vals["r"][i])
    if r >= 0:
        rec = {k: v for k, v in block[r].items() if k != "pip"}
    else:
        rec = dict(pick(block[0], (*DATA, *RECIPE, "stage", "endpoint")),
                   r=None, run_seed=None, category="unscorable", failure_type="unscorable",
                   b_error="no_scorable_A", scorable=False, structure_valid=False)
    rec.update(mode=mode, mask=int(vals["mask"][i]), k=int(vals["k"][i]))
    for col in EVENTS:
        rec[col] = bool(vals[col][i])
    for col in COSTS:
        v = vals[col][i]
        rec["total_"+col] = float(v) if finite(v) else None
    return rec


def budgets(runs, locks):
    overview, winners, by_data, summary = [], [], [], []
    aligned = {}
    for design, rows in groups(runs, *DESIGN).items():
        tags = pick(rows[0], (*DESIGN, *RECIPE))
        confirm = design[0] == "confirm"
        cells = []
        for (s,), block in groups(rows, "data_seed").items():
            block.sort(key=lambda r: r["r"])
            v = _vectors(block, locks[(*design, s)])
            modes = [("first5", 31)] if len(block) == 5 else [("pilot", 1)]
            if len(block) > 1:
                # The raw single estimand counts every start, even if A itself
                # was invalid. The k=1 budget uses the actual singleton A lock.
                single = _vectors(block, {1 << r: r for r in range(len(block))})
                cells.append(_cell(dict(tags, data_seed=s, mode="single"), single, np.arange(len(block))))
            if confirm:
                modes = [("first5", 31), ("best10", 1023)]
            for label, mask in modes:
                i = int(np.flatnonzero(v["mask"] == mask)[0])
                winners.append(_chosen(block, v, label, i))
                cells.append(_cell(dict(tags, data_seed=s, mode=label), v, np.array([i])))
            if confirm:
                for k in range(1, 11):
                    ix = np.flatnonzero(v["k"] == k)
                    if len(ix) != math.comb(10, k):
                        raise ValueError("Unexpected subset budget")
                    row = _cell(dict(tags, data_seed=s, k=k), v, ix)
                    by_data.append(row)
                    if k == 5:
                        cells.append(dict(row, mode="enum5"))
                for mode in MODES:
                    ids = {"single": v["k"] == 1, "first5": v["mask"] == 31,
                           "enum5": v["k"] == 5, "best10": v["mask"] == 1023}[mode]
                    aligned.setdefault((tags["name"], mode), {})[s] = {
                        col: (single[col] if mode == "single" else v[col][ids])
                        for col in (*CONTRAST, "unknown", "mask")}
        for (mode,), records in groups(cells, "mode").items():
            overview.append(_aggregate(dict(tags, mode=mode), records))
    for _, records in groups(by_data, *DESIGN, "k").items():
        summary.append(_aggregate(pick(records[0], (*DESIGN, *RECIPE, "k")), records))
    overview.sort(key=lambda x: (x["cohort"], x["name"], x["mode"]))
    return overview, winners, by_data, summary, aligned


def comparisons(decisions):
    """Only fixed contrasts or those named in the A-only decision record."""
    u4, star, sched = (decisions[k] for k in ("u4", "u_star", "l_star"))
    osc = [("U1", "U0"), ("U2", "U1"), ("U3", "U2"), ("U3", "U5"),
           (u4, "U0"), (u4, "U6"), (u4, "U7"), (star, "U0")]
    x, y, z, w = (f"{star}-{sched}", f"U0-{sched}", f"{star}-L0", "U0-L0")
    tests = [(a+"-L0", b+"-L0") for a, b in osc] + [(x, y), (x, z), (y, w), (x, y, z, w)]
    for h in ("20x40", "20x20x20"):
        tests += [(h+"-"+a, h+"-"+b) for a, b in (("H1", "H0"), ("H2", "H0"), ("H1", "H2"))]
    for names in dict.fromkeys(tests):
        for mode in MODES:
            yield names, (mode,)*len(names)
    for h in ("20x40", "20x20x20"):
        for policy in ("H0", "H1", "H2"):
            name = h+"-"+policy
            for mode in ("first5", "enum5"):
                yield (name, name), ("best10", mode)


def _paired_cell(tag, seed, groups):
    left, right = groups[:2]
    if any(t["mask"].size > 1 and left["mask"].size > 1
           and not np.array_equal(left["mask"], t["mask"]) for t in groups[1:]):
        raise ValueError("Unmatched subset masks")
    n = max(len(t["mask"]) for t in groups)
    row = dict(tag, data_seed=seed, planned_pairs=n)
    signs = (1., -1., -1., 1.)[:len(groups)]
    for name in CONTRAST:
        delta = sum(a*t[name] for a, t in zip(signs, groups, strict=True))
        row["delta_"+name] = _finite_mean(delta)
        row[name+"_n"] = int(np.isfinite(delta).sum())
    for col in ("success", "corrected"):
        common = np.logical_and.reduce(np.broadcast_arrays(*(t[col] for t in groups)))
        row[col+"_common"] = int(common.sum())
        if len(groups) == 2:
            known = ~(left["unknown"] | right["unknown"])
            row[col+"_rescued"] = int((known & left[col] & ~right[col]).sum())
            row[col+"_lost"] = int((known & ~left[col] & right[col]).sum())
            row[col+"_neither"] = int((known & ~left[col] & ~right[col]).sum())
            row[col+"_unknown"] = int((~known).sum())
            if sum(row[col+"_"+k] for k in ("common","rescued","lost","neither","unknown")) != n:
                raise ValueError("Paired transitions fail to match denominator")
        for metric in COMMON:
            delta = sum(a*t[metric] for a, t in zip(signs, groups, strict=True))
            v = delta[common]
            row["delta_"+col+"_common_"+metric] = _finite_mean(v)
            row[col+"_common_"+metric+"_n"] = int(np.isfinite(v).sum())
    return row


@lru_cache(None)
def _weights(n):
    rng = np.random.default_rng(BOOT_SEED)
    # A common index resample for every method, start, subset and metric.
    return rng.multinomial(n, np.full(n, 1./n), size=REPS).astype(float)


def intervals(table):
    """Rows correspond to sorted independent datasets, columns to paired estimands."""
    x = np.asarray(table, dtype=float)
    weights = _weights(len(x))
    ok = np.isfinite(x)
    sums = weights @ np.where(ok, x, 0.)
    den = weights @ ok.astype(float)
    sims = np.divide(sums, den, out=np.full_like(sums, np.nan), where=den > 0)
    out = []
    for v in sims.T:
        sample = v[np.isfinite(v)]
        out.append(np.quantile(sample, (.025, .975)).tolist() if sample.size else (None, None))
    return out


def paired(aligned, decisions):
    summary, detail = [], []
    if not aligned:
        return summary, detail
    for names, modes in comparisons(decisions):
        series = [aligned[k] for k in zip(names, modes)]
        data = sorted(series[0])
        if any(set(g) != set(data) for g in series):
            raise ValueError("Unpaired datasets")
        tag = dict(contrast=" vs ".join(names), mode=modes[0], reference_mode=modes[1],
                   difference_in_differences=len(names)==4)
        cells = [_paired_cell(tag, s, [g[s] for g in series]) for s in data]
        detail.extend(cells)
        result = dict(tag, data_n=len(data), planned_pairs=sum(t["planned_pairs"] for t in cells))
        columns = [k for k in cells[0] if k.startswith("delta_")]
        bounds = intervals([[t[k] for k in columns] for t in cells])
        for k, (lo, hi) in zip(columns, bounds, strict=True):
            name = k[6:]
            result[k] = mean(t[k] for t in cells)
            result[name+"_n"] = sum(t[name+"_n"] for t in cells)
            result[name+"_n_data"] = sum(finite(t[k]) for t in cells)
            result[name+"_lo"], result[name+"_hi"] = lo, hi
        for metric in cells[0]:
            if metric.startswith(("success_", "corrected_")) and not metric.endswith("_n"):
                result[metric] = sum(t[metric] for t in cells)
                result[metric+"_datasets"] = sum(t[metric] > 0 for t in cells)
        summary.append(result)
    return summary, detail
