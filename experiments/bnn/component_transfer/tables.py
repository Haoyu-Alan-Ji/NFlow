"""Publish paired results from score archives, never refit a predictor.

A row with shape=all or n=0 averages the available matched conditions
within a seed before pooling seeds. Nonconstant sensitivity drops whole
cases, not individual branches. All intervals are percentile CIs for means.
"""
import argparse
from functools import lru_cache
import json

import numpy as np
import pandas as pd

from . import base as c, evaluate

KEYS = ["study", "shape", "n", "seed"]
ID = KEYS + ["width", "method"]
LABELS = {
    "teacher": "直接 MFVB 多项式",
    "plain": "普通 M50 起点，全程原 ELBO",
    "old_mean": "上轮平均函数初始化，全程原 ELBO",
    "total": "结构起点与逐抽总函数监督，立即放开",
    "total_hold": "结构起点与逐抽总函数监督，先保护",
    "component": "结构起点与固定分量监督，立即放开",
    "component_hold": "结构起点与固定分量监督，先保护",
    "old_cp": "普通 M50 起点，上轮多项式引导的条件后验",
    "m50_total": "普通 M50 起点与逐抽总函数监督，立即放开",
    "m50_component": "普通 M50 起点与固定分量监督，立即放开",
    "alternate_component": "备选结构起点与固定分量监督，立即放开",
    "start": "固定分量监督合并起点",
}
# The sign of a difference is always left minus right. Smaller is better
# only for the squared errors and costs, not for the reported R² gains.
CONTRASTS = (
    ("component_hold", "plain"), ("component_hold", "teacher"),
    ("component", "total"), ("component_hold", "total_hold"),
    ("component_hold", "component"), ("total_hold", "total"),
    ("component_hold", "component", "total_hold", "total"),
    ("total", "old_mean"), ("component_hold", "old_mean"),
    ("old_mean", "plain"), ("component_hold", "old_cp"),
    ("start", "teacher"), ("component_hold", "start"),
    ("total", "m50_total"), ("component", "m50_component"),
    ("component", "alternate_component"), ("m50_total", "old_mean"),
)
DIFFERENCES = ("population_r2", "g4_pair", "g6_pair", "true_error", "false_pair_error")
PROJECTION = (
    "population_r2", "population_r2_se", "population_r2_cv", "test_r2", "test_y_mse",
    "intercept", "constant_gain", "covered_gain", "remainder_gain",
    "g2_main", "g_ge3_main", "g_true2_main", "g_true_ge3_main",
    "g2_pair", "g4_pair", "g6_pair", "g_true_ge7_pair",
    "true_error", "true6_error", "false_term_error", "false_pair_error",
)
SELECTION = (
    "pred_sd", "near_constant", "tpr", "fdp", "ap", "exact", "n_selected", "input_pip_sum",
    "h1", "h2", "h1_selected", "h2_selected", "path_density", "no_path",
)
COST = (
    "dictionary_s", "cv_s", "refit_s", "teacher_s", "component_s", "structure_s", "prefit_s",
    "solve_s", "setup_s", "phase1_s", "phase2_s", "phase3_s", "train_s", "readout_s",
    "fit_s", "actual_s", "peak_mb", "test_s", "integration_s", "start_integration_s",
    "evaluation_s", "start_evaluation_s", "diagnostic_s", "dyn_diagnostic_s",
)
REPEATS = 10_000


def _mixed(rows):
    # One record per true component. Its full effect includes all the
    # projected degrees, not the sum of an aggregate and its children.
    return {g["component"]: g for g in rows if g["d"] == 0}


def _record(case, path, width, method):
    study, shape, seed, n = case
    key = dict(study=study, shape=shape, n=n, seed=seed, width=width, method=method)
    raw = c.read(path)
    info = json.loads(raw["info"])
    cfg = json.loads(raw.get("config", "{}"))
    if tuple(cfg.get("case", case)) != case:
        raise ValueError(f"Inconsistent data condition in {path}")
    if any(k in info and info[k] != v for k, v in key.items()):
        raise ValueError(f"Inconsistent score identity in {path}")
    item = dict(key, method_zh=LABELS[method])
    item.update(info)
    item["failed"] = int(bool(info.get("failure")))
    if item["failed"]:
        return item, [], []
    out, _, comp, _ = evaluate.rows(raw)
    for k in (*PROJECTION, *SELECTION, "test_s", "integration_s", "evaluation_s",
              "polynomial_exact_r2", "pair_ap", "pair_tpr", "pair_fdp", "exact_true6_error",
              "exact_false_term_error", "exact_false_pair_error"):
        if k in out:
            item[k] = out[k]
    if not np.isfinite(item["population_r2"]):
        raise ValueError(f"Nonfinite successful score in {path}")

    times, initial = [], {}
    if method != "teacher":
        start = c.read(path.with_name(method+"_start.npz"))
        if "initial" in cfg and cfg["initial"] != json.loads(start["config"])["target"]:
            raise ValueError(f"Different start draws in {path}")
        before, _, init_comp, _ = evaluate.rows(start)
        if (out["sobol_seed"], out["points_each"]) != (before["sobol_seed"], before["points_each"]):
            raise ValueError(f"Unmatched integration in {path}")
        np.testing.assert_array_equal(start["c6"], raw["c6"])
        initial = _mixed(init_comp)
        for k in (*PROJECTION, *SELECTION, "integration_s", "evaluation_s"):
            if k in before:
                item["start_"+k] = before[k]
        item["dyn_diagnostic_s"] = raw["dyn_diagnostic_s"]
        np.testing.assert_array_equal(raw["dyn_step"], [0, 100, 200, 1000])
        np.testing.assert_allclose(raw["dyn_teacher_draw_mse"],
                                   raw["dyn_teacher_mean_mse"]+raw["dyn_predictive_variance"],
                                   rtol=1e-10, atol=1e-12)
        for i in range(len(raw["dyn_step"])):
            t = {k[4:]: v[i] for k, v in raw.items() if k.startswith("dyn_") and np.ndim(v) == 1}
            t.update({k: raw[k][i] for k in ("objective", "kl", "auxiliary") if k in raw})
            times.append(dict(key, **t))
    mixed = []
    if shape == "mixed":
        for j, g in _mixed(comp).items():
            row = dict(key, **{k: g[k] for k in ("component", "kind", "j", "k", "gain",
                                                 "normalized_gain", "delta")})
            if initial:
                for k in ("gain", "normalized_gain"):
                    row["start_"+k] = initial[j][k]
            mixed.append(row)
    return item, times, mixed


def _case(case):
    folder = c.folder(case)/"scores"
    direct = folder/"teacher.npz"
    if not direct.exists():
        raise FileNotFoundError(direct)
    yield _record(case, direct, 0, "teacher")
    for path in sorted(folder.glob("w*/*.npz")):
        if not path.stem.endswith("_start"):
            yield _record(case, path, int(path.parent.name[1:]), path.stem)


def read(studies):
    fits, dynamics, mixed = [], [], []
    for study in studies:
        for case in c.cases(study):
            for item, times, parts in _case(case):
                fits.append(item)
                dynamics.extend(times)
                mixed.extend(parts)
        print(study, "scores read", sum(r["study"] == study for r in fits), flush=True)
    frame = pd.DataFrame(fits)
    if frame.duplicated(ID).any():
        raise ValueError("Duplicate method in case")
    if "start_population_r2" not in frame:
        raise ValueError("No paired BNN starts")
    # Apply the teacher's case-level fallback flag even to methods that
    # never consult that teacher, e.g. the ordinary BNN.
    for ref, keys in (("teacher", KEYS), ("plain", KEYS+["width"])):
        fields = ["population_r2"] + (["fallback"] if ref == "teacher" else [])
        lookup = frame.loc[frame.method == ref, keys+fields].set_index(keys).add_prefix(ref+"_")
        frame = frame.join(lookup, on=keys, validate="m:1")
    if frame.teacher_fallback.isna().any():
        raise ValueError("Missing teacher fallback flag")
    frame["fallback"] = frame.pop("teacher_fallback").astype(int)
    for ref in ("teacher", "plain", "start"):
        frame["final_minus_"+ref] = frame.population_r2 - frame[ref+"_population_r2"]
    frame["start_minus_teacher"] = frame.start_population_r2-frame.teacher_population_r2
    parts = pd.DataFrame(mixed)
    group = KEYS+["component"]
    ref = parts[parts.method == "teacher"].set_index(group)[["gain", "normalized_gain"]]
    parts = parts.join(ref.add_prefix("teacher_"), on=group, validate="m:1")
    return (frame.sort_values(ID), pd.DataFrame(dynamics).sort_values(ID+["step"]),
            parts.sort_values(ID+["component"]))


@lru_cache(None)
def _weights(n):
    draws = np.random.default_rng(c.BOOT).integers(n, size=(REPEATS, n))
    weights = np.zeros((REPEATS, n))
    np.add.at(weights, (np.arange(REPEATS)[:, None], draws), 1.)
    return weights/n


def _intervals(block):
    """One row per seed in sorted order. All columns use identical resamples."""
    if not len(block):
        return np.full((2, block.shape[1]), np.nan)
    means = np.einsum("ij,jk->ik", _weights(len(block)), block)
    return np.quantile(means, [.025, .975], axis=0)


def _pools(frame):
    for pool in ({}, {"shape": "all"}, {"n": 0}, {"shape": "all", "n": 0}):
        yield frame.assign(**pool)


def summary(fits):
    groups = ["study", "shape", "n", "width", "method"]
    initial = ["start_"+k for k in ("population_r2", "g4_pair", "g6_pair", "g2_pair",
                                    "g2_main", "g_ge3_main", "true_error", "false_pair_error")]
    fields = [k for k in (*PROJECTION, *SELECTION, *initial, "teacher_population_r2",
                          "start_minus_teacher", "final_minus_start", "final_minus_teacher",
                          "final_minus_plain", "fit_s", "polynomial_exact_r2") if k in fits]
    data = fits[ID+["fallback", "failed"]+fields].copy()
    data[fields] = data[fields].astype(float)
    data["near_constant_count"] = data.near_constant.fillna(0).astype(int)
    data["declined"] = (data.final_minus_start < 0).astype(int)
    data["improved"] = (data.final_minus_start > 0).astype(int)
    totals = ["fallback", "failed", "near_constant_count", "declined", "improved"]
    records = []
    for frame in _pools(data):
        blocks = frame.groupby(groups+["seed"], sort=True)[fields].mean()
        by = blocks.groupby(level=groups, sort=True)
        stats = by.agg(["mean", "median"])
        stats.columns = ["_".join(x) for x in stats.columns]
        stats["n_seeds"] = by.population_r2.count()
        raw = frame.groupby(groups)
        stats["n_cases"] = raw.size()
        stats["n_valid"] = raw.population_r2.count()
        stats = stats.join(raw[totals].sum())
        ci = {key: _intervals(block[["population_r2"]].dropna().to_numpy()).ravel()
              for key, block in by}
        stats["population_r2_lo"] = [ci[key][0] for key in stats.index]
        stats["population_r2_hi"] = [ci[key][1] for key in stats.index]
        stats = stats.reset_index()
        stats.insert(len(groups), "method_zh", stats.method.map(LABELS))
        records.append(stats)
    return pd.concat(records, ignore_index=True)

def _expr(names):
    return names[0]+"-"+names[1]+("-"+names[2]+"+"+names[3] if len(names) == 4 else "")


def _point(key, width, names, labels, rows):
    # Evaluate both differences before subtracting to preserve exact ties.
    def diff(k):
        vals = [r.get(k, np.nan) for r in rows]
        return vals[0]-vals[1] - (vals[2]-vals[3] if len(vals) == 4 else 0.)
    desc = labels[0]+" 减 "+labels[1]
    if len(labels) == 4:
        desc = "（"+desc+"）减（"+labels[2]+" 减 "+labels[3]+"）"
    return dict(key, width=width, contrast=_expr(names), contrast_zh=desc,
                **{k: diff(k) for k in DIFFERENCES})


def differences(fits):
    """One signed difference per matched environment and data seed."""
    if fits.duplicated(ID).any():
        raise ValueError("Duplicate method in case")
    points = []
    for values, block in fits.groupby(KEYS, sort=True):
        key = dict(zip(KEYS, values))
        if block.fallback.nunique() != 1:
            raise ValueError("Fallback must be a case-level flag")
        key["fallback"] = int(block.fallback.iloc[0])
        rows = {(r["width"], r["method"]): r for r in block.to_dict("records")}
        widths = sorted(set(block.width)-{0})
        for width in widths:
            local = {m: r for (w, m), r in rows.items() if w in (0, width)}
            if "component_hold" in local:
                item = local["component_hold"]
                local["start"] = {k: item.get("start_"+k, np.nan) for k in DIFFERENCES}
            for names in CONTRASTS:
                if all(m in local for m in names):
                    points.append(_point(key, width, names, [LABELS[m] for m in names],
                                         [local[m] for m in names]))
        if widths == [20, 64]:
            for combo in ((("plain", 64), ("plain", 20)),
                          (("component_hold", 64), ("component_hold", 20)),
                          (("component_hold", 64), ("plain", 64),
                           ("component_hold", 20), ("plain", 20))):
                if all((w, m) in rows for m, w in combo):
                    names = [f"{m}_w{w}" for m, w in combo]
                    labels = [f"{w} 节点{LABELS[m]}" for m, w in combo]
                    points.append(_point(key, 64, names, labels, [rows[w, m] for m, w in combo]))
    return pd.DataFrame(points)


def contrasts(fits):
    points = differences(fits)
    descriptions = points.set_index("contrast").contrast_zh.to_dict()
    groups = ["study", "shape", "n", "width", "contrast"]
    stats = []
    for frame in _pools(points):
        for sample in ("all", "nonconstant"):
            subset = frame if sample == "all" else frame[frame.fallback == 0]
            # Keep even a cell consisting only of fallback cases. Its
            # sensitivity row has zero pairs and undefined estimates.
            available = subset[subset.population_r2.notna()]
            means = available.groupby(groups+["seed"], sort=True)[list(DIFFERENCES)].mean()
            blocks = {k: v.to_numpy() for k, v in means.groupby(level=groups)}
            counts = subset.groupby(groups).size().to_dict()
            valid = available.groupby(groups).size().to_dict()
            for key, total in frame.groupby(groups).size().items():
                block = blocks.get(key, np.empty((0, len(DIFFERENCES))))
                row = dict(zip(groups, key), contrast_zh=descriptions[key[-1]], sample=sample,
                           n_cases=counts.get(key, 0), n_pairs=valid.get(key, 0), n_seeds=len(block),
                           excluded=total-counts.get(key, 0))
                lo, hi = _intervals(block)
                for j, field in enumerate(DIFFERENCES):
                    v = block[:, j]
                    wins = v < 0 if field.endswith("_error") else v > 0
                    stats_j = dict(mean=v.mean() if len(v) else np.nan,
                                   median=np.median(v) if len(v) else np.nan,
                                   wins=wins.sum() if len(v) and np.isfinite(v).all() else np.nan,
                                   lo=lo[j], hi=hi[j])
                    row.update({field+"_"+k: value for k, value in stats_j.items()})
                stats.append(row)
    return pd.DataFrame(stats)


def costs(fits):
    """Standalone fit components vs costs charged once for the shared batch."""
    fields = [k for k in COST if k in fits]
    groups = ["study", "n", "width", "method"]
    raw = fits.groupby(groups, sort=True)
    table = raw[fields].agg(["mean", "median"])
    table.columns = ["_".join(x) for x in table.columns]
    table["n_cases"] = raw.size()
    table["n_valid"] = raw.population_r2.count()
    table["peak_mb_max"] = raw.peak_mb.max()
    if "reused" in fits:
        table["reused"] = raw.reused.sum()
    for k in ("fit_s", "actual_s"):
        table[k+"_sum"] = raw[k].sum(min_count=1)
    table = table.reset_index()
    table.insert(len(groups), "method_zh", table.method.map(LABELS))
    return table


def publish(folder, name, frame):
    dest = folder/(name+".csv")
    tmp = dest.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, float_format="%.12g", lineterminator="\n")
    tmp.replace(dest)
    print(name, len(frame), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=("development", "all"))
    args = parser.parse_args()
    both = args.scope == "all"
    folder = c.RESULTS if both else c.DATA/"development"
    folder.mkdir(parents=True, exist_ok=True)
    fits, times, components = read(("development", "formal") if both else ("development",))
    tables = dict(fits=fits, summary=summary(fits), contrasts=contrasts(fits),
                  components=components, dynamics=times, costs=costs(fits))
    for name, frame in tables.items():
        publish(folder, name, frame)


if __name__ == "__main__":
    main()
