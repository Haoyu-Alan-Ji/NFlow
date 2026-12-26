"""Compact CPU analysis of the three frozen stages. No dependency on checkpoint files."""
import csv
import itertools
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import selection as sel

METRICS = ("r2", "mse", "q_a", "a_sse", "a_mean", "a_sd", "b_mean", "b_sd",
           "tp", "fp", "tn", "fn", "tpr", "fpr", "fdp", "n_selected", "exact",
           "first4_recall", "last6_recall", "x_open", "x_rate",
           "h1", "h2", "h3", "h1_selected", "h2_selected", "h3_selected",
           "h1_rate", "h2_rate", "h3_rate", "h1_selected_rate", "h2_selected_rate", "h3_selected_rate",
           "hidden_open", "hidden_selected", "hidden_rate",
           "dparam", "network_density", "path_density", "no_path")
GRAD = ("grad_norm_q50", "grad_norm_q90", "grad_norm_q95", "clip_rate", "bound_fraction")
DIAGNOSTIC = [prefix + key for prefix in ("", "warm_", "natural_") for key in GRAD] + [
    "log_scale_q05", "log_scale_q50", "log_scale_q95", "final_bound_fraction"]
CONFIG = ("method", "mlp", "made", "G", "lr", "warmup")
PAIR_METRICS = ("r2", "mse", "fp", "fn", "last6_recall", "hidden_open", "path_density")
STAGE_COLS = ("stage", *CONFIG)
KEY = (*STAGE_COLS, "seed", "rep", "key")


def _csv(path, rows, columns):
    keys = dict.fromkeys((*columns, *(k for row in rows for k in row)))
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as tmp:
        writer = csv.DictWriter(tmp, fieldnames=list(keys), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False)
                             if isinstance(v, (list, tuple, dict)) else v for k, v in row.items()})
    Path(tmp.name).replace(path)


def _save(path, text):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp.write(text.strip()+"\n")
    Path(tmp.name).replace(path)


def _describe(ranked, block, best):
    info = {k: v for k, v in ranked.items() if k not in
            {"order", "rank", "best_by_seed", "tied_common_r2", "tied_seeds"}}
    ok = [r for r in block if r["success"]]
    info.update(rate=len(ok)/len(block), coverage_rate=len(best)/sel.RULE["datasets"],
                covered_seeds=sorted(best), eligible=len(best)>=sel.RULE["min_coverage"] and sel.finite(info["best_r2"]),
                failure_counts=dict(Counter(r["reason"] for r in block if not r["success"])),
                negative_b_success=sum(sel.finite(r.get("r2")) and r["r2"]<0 for r in ok))
    for prefix, subset in (("success_", ok), ("best_", best.values())):
        for k in METRICS:
            info[prefix+k] = sel.average(None if k in ("r2", "mse") and r.get("b_error") else r.get(k)
                                         for r in subset)
    for k in [*DIAGNOSTIC, "train_s", "wall_s", "peak_gpu_mb", "peak_reserved_mb"]:
        values = [r[k] for r in block if sel.finite(r.get(k))]
        info[k] = sel.average(values)
        info[k+"_n"] = len(values)
        if k.startswith("peak_"):
            info[k+"_max"] = max(values, default=None)
    return info


def _shared(best, names):
    return sorted(set.intersection(*(set(best[m]) for m in names)))


def _difference(best, names, signs, seed, field):
    """Keep every jointly covered data set. A missing B invalidates the B contrast."""
    values = [best[m][seed] for m in names]
    if field in ("r2", "mse") and any(r.get("b_error") for r in values):
        return None
    if any(not sel.finite(r.get(field)) for r in values):
        return None
    return sum(r[field]*sign for r, sign in zip(values, signs))


def _pairs(best):
    for a, b in itertools.combinations(best, 2):
        names = (a, b)
        shared = _shared(best, names)
        row = dict(method=a, reference=b, common_n=len(shared), seeds=shared)
        for metric in PAIR_METRICS:
            values = [_difference(best, names, (1, -1), seed, metric) for seed in shared]
            row["delta_"+metric] = sel.average(values)
            if metric == "r2":
                row["r2_differences"] = values
        yield row


def _matched(decisions, best):
    """Within warmup and architecture, compare LR effects across G on four-way overlaps."""
    configs = sel.configs("s3", decisions)
    by_cell = {(len(c["mlp"]), c["G"], c["lr"], c["warmup"]): m for m, c in configs.items()}
    for m, c in configs.items():
        depth, g, lr, warm = len(c["mlp"]), c["G"], c["lr"], c["warmup"]
        base_lr, base_warm = sel.GRID["base_lr"], sel.GRID["base_warmup"]
        terms = {}
        if lr != base_lr:
            terms["lr"] = [by_cell[depth, g, base_lr, warm]]
        if warm != base_warm:
            terms["warmup"] = [by_cell[depth, g, lr, base_warm]]
        if g != 5:
            terms["clipping"] = [by_cell[depth, 5, lr, warm]]
            if lr != base_lr:
                terms["clipping_x_lr"] = [by_cell[depth, g, base_lr, warm],
                                          by_cell[depth, 5, lr, warm],
                                          by_cell[depth, 5, base_lr, warm]]
        for contrast, others in terms.items():
            names = [m, *others]
            shared = _shared(best, names)
            signs = (1, -1) if len(names)==2 else (1, -1, -1, 1)
            diffs = [_difference(best, names, signs, seed, "r2") for seed in shared]
            yield dict(contrast=contrast, method=m, **c, common_n=len(shared),
                       delta_r2=sel.average(diffs), seeds=shared, r2_differences=diffs,
                       comparison_methods=names, coefficients=signs)


def _validate_reuse(old, new):
    if {k: v for k, v in old.items() if k != "stage"} != {k: v for k, v in new.items() if k != "stage"}:
        raise ValueError(f"Changed reused outcome {old['key']}")


def summaries(rows, decisions):
    if set(decisions) != set(sel.STAGES) or any(r["stage"] not in sel.STAGES for r in rows):
        raise ValueError("Missing or unexpected stage")
    tables = {name: [] for name in ("summary", "ranking", "best_of_4", "runs", "trajectory", "failures")}
    by_key, by_id, best, methods = {}, {}, {}, {}
    all_seeds = set()
    for stage in sel.STAGES:
        subset = [r for r in rows if r["stage"] == stage]
        blocks = sel.groups(stage, subset, decisions)
        if sel.select(stage, subset, decisions) != decisions[stage]:
            raise ValueError("Frozen decision does not match outcomes in "+stage)
        ranking = {r["method"]: r for r in decisions[stage]["ranking"]}
        for method, block in blocks.items():
            same_seeds = {r["seed"] for r in block}
            if not all_seeds:
                all_seeds = same_seeds
            if all_seeds != same_seeds:
                raise ValueError("Unpaired datasets across stages")
            for r in block:
                uid = (method, r["seed"], r["rep"])
                if by_id.setdefault(uid, r["key"]) != r["key"]:
                    raise ValueError("Configuration repeated under a different key")
                _validate_reuse(by_key.setdefault(r["key"], r), r)
            rank = ranking[method]
            tables["ranking"].append({**rank, "reused": method in methods})
            if method in methods:
                methods[method]["stages"].append(stage)
                continue
            chosen = best[method] = sel.best_of_four(block)
            info = methods[method] = _describe(rank, block, chosen)
            info["stages"] = [stage]
            tables["summary"].append(info)
            for seed in sorted(all_seeds):
                chosen_row = chosen.get(seed, {})
                numeric = {k: chosen_row.get(k) for k in METRICS}
                tables["best_of_4"].append(dict(
                    **{k: block[0][k] for k in STAGE_COLS}, seed=seed,
                    successful_repeats=sum(r["success"] for r in block if r["seed"]==seed),
                    covered=bool(chosen_row), rep=chosen_row.get("rep"), key=chosen_row.get("key"),
                    b_error=chosen_row.get("b_error"), **numeric))
            for r in block:
                common = {k:r[k] for k in KEY}
                scalar = {k:v for k,v in r.items() if k!="trajectory"}
                scalar["best_of_4"] = r is chosen.get(r["seed"])
                tables["runs"].append(scalar)
                if not r["success"] or r.get("b_error"):
                    tables["failures"].append(dict(**common, success=r["success"],
                        reason=r.get("reason"), b_error=r.get("b_error")))
                for point in r["trajectory"]:
                    tables["trajectory"].append({**common, **point})
    tables["paired"] = list(_pairs(best))
    tables["contrasts"] = list(_matched(decisions, best))
    return tables


def finish(rows, decisions, out):
    from . import analysis_plots, analysis_report
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = summaries(rows, decisions)
    columns = dict(summary=(*STAGE_COLS, "n", "planned", "coverage", "success_r2", "best_r2", "best_median"),
                   ranking=(*STAGE_COLS, "rank"), best_of_4=KEY, runs=(*KEY, "success", "reason", "q_a", "r2"),
                   trajectory=(*KEY, "step"), failures=(*KEY, "reason"), paired=("method","reference","common_n"),
                   contrasts=("contrast","method","common_n","delta_r2"))
    for name, records in tables.items():
        _csv(out/(name+".csv"), records, columns[name])
    _save(out/"selection_record.json", json.dumps(decisions, ensure_ascii=False, allow_nan=False, indent=2))
    examples = analysis_report.examples(rows)
    analysis_plots.make(tables, examples, out)
    report, memory = analysis_report.create(tables, decisions, examples, out)
    _save(out/"report.md", report)
    _save(out/"memory.md", memory)
    _save(out/"merge.md", analysis_report.MERGE)
