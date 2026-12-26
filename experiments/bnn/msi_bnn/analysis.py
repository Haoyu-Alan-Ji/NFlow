"""CPU finalization of every verified logical row. Works from the frozen tables alone."""
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import selection as choose
from . import analysis_stats as stats

KEY = ("stage", "method", "readout", "seed", "rep")
RESOURCES = ("network", "mc", "train_s", "actual_train_s", "peak_gpu_mb",
             "grad_norm_q50", "grad_norm_q90", "grad_norm_q95", "clip_rate", "bound_fraction",
             "log_scale_q05", "log_scale_q50", "log_scale_q95", "trainable_parameters",
             "effective_parameters", "effective_connections")
FLAGS = ("success", "reason", "b_error", "all_selected", "empty", "near_constant", "nonfinite")


def _csv(path, rows, columns=()):
    keys = list(dict.fromkeys([*columns, *(key for row in rows for key in row)]))
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as tmp:
        writer = csv.DictWriter(tmp, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(v, ensure_ascii=False, allow_nan=False)
                             if isinstance(v, (list, dict, tuple)) else v for key, v in row.items()})
    Path(tmp.name).replace(path)


def _save(path, text):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp.write(text.strip()+"\n")
    Path(tmp.name).replace(path)


def summaries(rows, decisions):
    """Require the complete stage grid. Never select again on formal outcomes."""
    stages = choose.DEVELOPMENT + choose.EVALUATION
    if {r["stage"] for r in rows} != set(stages):
        raise ValueError("A stage is missing or unexpected")
    cohorts = {}
    tables = {name: [] for name in ("summary", "ranking", "paired", "bootstrap", "historical_nonnegative",
                                   "failures", "selection", "resources")}
    for stage in stages:
        data = [r for r in rows if r["stage"] == stage]
        blocks = choose.groups(stage, data, decisions)
        cfg = choose.configs(stage, decisions)
        ids = {r["seed"] for r in data}
        cohort = stage if stage in choose.EVALUATION else "development"
        if cohorts.setdefault(cohort, ids) != ids:
            raise ValueError("Development data are not paired across stages")
        weights = stats.counts(len(ids), stage)
        for key, block in blocks.items():
            tables["summary"].append(stats.summarize(stage, key, cfg[key[0]], block, weights))
            tables["historical_nonnegative"].append(stats.history_row(stage, key, block))
            tables["failures"].extend(stats.failures(stage, key, block))
        if stage in choose.DEVELOPMENT:
            saved = decisions[stage]
            # Guard against mixing a stale selector output with a different table.
            expected = choose.select(stage, data, decisions)
            if any(saved[k] != v for k, v in expected.items()):
                raise ValueError(f"Inconsistent frozen decision for {stage}")
            tables["ranking"].extend(saved["ranking"])
        else:
            pairs, boot = stats.compare(stage, blocks, weights)
            tables["paired"].extend(pairs)
            tables["bootstrap"].extend(boot)
        for r in data:
            base = {k: r.get(k) for k in (*KEY, "key", "config_key")}
            base["readout"] = base.get("readout") or "natural"
            tables["selection"].append(dict(base, **{k: r.get(k) for k in
                (*FLAGS, "r2", "mse", *stats.STRUCTURE, "n_selected", "x_open", "h1_selected", "h2_selected")}))
            # Two readouts share the same fit and cost. Keep just one cost row for this control.
            if base["readout"] == "natural":
                tables["resources"].append(dict(base, **{k: r.get(k) for k in RESOURCES}))
    if len(set.union(*cohorts.values())) != sum(map(len, cohorts.values())):
        raise ValueError("Development, confirmation and transfer seeds overlap")
    return tables


def finish(rows, decisions, out):
    """Called by the terminal CPU job only after every scientific and computational check."""
    from . import analysis_plots, analysis_report
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [dict(r, readout=r.get("readout", "natural")) for r in rows]
    summary = summaries(rows, decisions)
    _csv(out/"runs.csv", rows, KEY)
    for name, records in summary.items():
        header = ("stage", "method", "readout", "kind", "reason", "n") if name == "failures" else ()
        _csv(out/(name+".csv"), records, header)
    _save(out/"selection_record.json", json.dumps(decisions, ensure_ascii=False, sort_keys=True,
                                                  allow_nan=False, indent=2))
    analysis_plots.make(rows, summary["summary"], out)
    for name, content in analysis_report.create(summary, decisions, out).items():
        _save(out/name, content)
