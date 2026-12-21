"""Rebuild the four-environment summaries from score archives or fits.csv.

All contrasts are left minus right. Pair first within seed, then resample
seeds. A failed checkpoint retains its row and its pairs but contributes no
numeric result. Blank entries also mark inapplicable metrics (e.g. teacher
node counts). Step zero denotes the direct polynomial, never a BNN start.
Active counts and MSE use smaller-is-better for marginal win counts.
A positive readout gap measures dependence on direct polynomial output.
"""
import argparse

import numpy as np
import pandas as pd

from . import base as c

ENV = ["shape", "n", "width"]
CASE = ENV + ["seed"]
ID = CASE + ["method", "step"]
LABELS = dict(teacher="直接 MFVB 多项式", plain="普通 DSS-LVR 网络",
              assisted="持续多项式辅助网络", component_hold="方案 6.2 保护后联合更新")
TEACHER, HISTORY = ("teacher", 0), ("component_hold", 1000)
PLAIN_1K, PLAIN_2K = ("plain", 1000), ("plain", 2000)
ASSISTED_1K, ASSISTED_2K = ("assisted", 1000), ("assisted", 2000)
CHECKPOINTS = (TEACHER, PLAIN_1K, PLAIN_2K, ASSISTED_1K, ASSISTED_2K, HISTORY)
PAIRS = (
    (ASSISTED_1K, PLAIN_1K), (ASSISTED_2K, PLAIN_2K),
    (ASSISTED_2K, ASSISTED_1K), (PLAIN_2K, PLAIN_1K),
    (ASSISTED_1K, TEACHER), (ASSISTED_2K, TEACHER),
    (ASSISTED_1K, HISTORY), (ASSISTED_2K, HISTORY),
)
CORE = ["population_r2", "test_y_mse"]
NODES = ["h1", "h2", "active", "sparsity1", "sparsity2", "sparsity"]
STATES = ["second_off", "first_only_off", "both_on"]
DETAILS = ["h1_selected", "h2_selected", *STATES]
HARD = {"sin_product": ["g4_pair", "g6_pair"], "mixed": ["mixed8"]}
READOUT = ["hidden_r2", "direct_gain"]
SCORES = [*CORE, *NODES, *DETAILS, *READOUT, *sum(HARD.values(), []), "polynomial_exact_r2"]
COST = ["teacher_s", "feature_s", "train_s", "fit_s", "readout_s", "evaluation_s",
        "peak_mb", "train_peak_mb", "eval_peak_mb", "k", "extra_weights", "latent_dim",
        "iaf_params", "iaf_dense_params", "iaf_active", "total_params",
        "feature_energy", "init_sd_hidden", "init_sd_out"]
REPEATS = 10_000


def read():
    """Read only the scalar fields. Verify every file matches the expected cell."""
    records = []
    for case, width in c.cases():
        _, shape, seed, n = case
        folder = c.folder(case) / "scores"
        for method, step in CHECKPOINTS:
            path = folder / f"{method}_{step}.npz"
            with np.load(path, allow_pickle=False) as z:
                row = {k: z[k].item() for k in ID + ["failure", "failed"] + SCORES + COST if k in z}
            if tuple(row.get(k) for k in ID) != (shape, n, width, seed, method, step):
                raise ValueError(f"Score identity mismatch in {path}")
            records.append(row)
    return pd.DataFrame(records)


def fits(raw):
    """Keep all six records per data seed, including failures and historical scores."""
    want = pd.MultiIndex.from_tuples(
        [(*env, s, *cp) for env in c.ENVS for s in c.SEEDS for cp in CHECKPOINTS], names=ID)
    frame = raw.set_index(ID)
    if not frame.index.is_unique:
        raise ValueError("Found duplicate checkpoints")
    if len(frame) != len(want) or len(want.difference(frame.index)):
        raise ValueError("Missing or unexpected checkpoint")
    frame = frame.loc[want].reset_index()
    frame["method_zh"] = frame.method.map(LABELS)
    frame["failure"] = frame.get("failure", pd.Series("", index=frame.index)).fillna("")
    failed = (frame.failure != "") | (frame.get("failed", 0) == 1)
    frame["failed"] = failed.astype(int)
    frame = frame.reindex(columns=ID + ["method_zh", "failed", "failure"] + SCORES + COST)
    frame.loc[failed, SCORES] = np.nan

    # Missing fields must not silently remove seeds from a comparison.
    bnn = ~failed & frame.method.isin(["plain", "assisted"])
    assisted = ~failed & (frame.method == "assisted")
    network = ~failed & (frame.method != "teacher")

    def require(mask, fields):
        if not np.isfinite(frame.loc[mask, fields].to_numpy(float)).all():
            raise ValueError(f"Nonfinite or absent values among {fields}")

    require(~failed, CORE)
    require(network, ["h1", "h2"])
    require(bnn, DETAILS + ["train_s", "fit_s", "peak_mb", "k", "extra_weights",
                            "latent_dim", "iaf_params"])
    require(assisted, ["feature_s", "hidden_r2"])
    require(assisted | (~failed & (frame.method == "teacher")), ["teacher_s"])
    for shape, fields in HARD.items():
        require(~failed & (frame["shape"] == shape), fields)
    states = frame.loc[bnn, STATES].to_numpy(float)
    if np.any((states < 0) | (states > 1)) or not np.allclose(states.sum(1), 1, rtol=0, atol=1e-7):
        raise ValueError("Hidden states do not partition the draws")

    # Historical hidden counts sum PIPs. Sum integer events over the same 500
    # draws first, to ensure exact count ties survive different summation orders.
    events = frame.loc[network, ["h1", "h2"]].to_numpy(float) * 500
    counts = np.rint(events)
    width = frame.loc[network, "width"].to_numpy()[:, None]
    if (np.any(counts < 0) or np.any(counts > 500*width)
            or not np.allclose(events, counts, atol=.01, rtol=0)):
        raise ValueError("Incompatible hidden counts")
    frame.loc[network, ["h1", "h2"]] = counts / 500
    frame.loc[network, "active"] = counts.sum(1) / 500
    frame["sparsity1"] = 1 - frame.h1 / frame.width
    frame["sparsity2"] = 1 - frame.h2 / frame.width
    frame["sparsity"] = 1 - frame.active / (2 * frame.width)
    frame["direct_gain"] = frame.population_r2 - frame.hidden_r2
    return frame


def intervals(values):
    """Columnwise bootstrap percentile intervals, with shared seed indices."""
    if len(values) == 0:
        return np.full((2, values.shape[1]), np.nan)
    idx = np.random.default_rng(c.BOOT).integers(len(values), size=(REPEATS, len(values)))
    return np.quantile(values[idx].mean(axis=1), [.025, .975], axis=0)


def summary(frame, costs=False):
    fields = COST if costs else SCORES
    if costs:
        frame = frame[frame.method != "component_hold"]
    groups = ENV + ["method", "step", "method_zh"]
    by = frame.sort_values("seed", kind="stable").groupby(groups, sort=False)
    table = by[fields].agg(["mean", "median", "std"])
    table.columns = [k + "_" + ("sd" if stat == "std" else stat) for k, stat in table.columns]
    table.insert(0, "n_seeds", by.size())
    table.insert(1, "n_failed", by.failed.sum())
    if costs:
        for k in ("peak_mb", "train_peak_mb", "eval_peak_mb", "latent_dim", "iaf_params"):
            table[k + "_max"] = by[k].max()
    else:
        cis = []
        for _, block in by:
            metrics = ["population_r2", *NODES, *READOUT]
            valid = block.loc[block.failed == 0, metrics].to_numpy(float)
            low, high = intervals(valid)
            cis.append({k + suffix: v for arr, suffix in ((low, "_low"), (high, "_high"))
                        for k, v in zip(metrics, arr)})
        table = table.join(pd.DataFrame(cis, index=table.index))
    return table.reset_index()


def _fields(shape, left, right):
    fields = CORE + HARD.get(shape, [])
    if right != TEACHER:
        fields += NODES
    if left == ASSISTED_2K and right == ASSISTED_1K:
        fields += READOUT
    return fields


def differences(frame):
    """One row per seed and comparison. A joint win means R² up and total count no higher."""
    rows = []
    for key, block in frame.groupby(CASE, sort=False):
        items = {(r["method"], r["step"]): r for r in block.to_dict("records")}
        for left, right in PAIRS:
            a, b = items[left], items[right]
            label = f"{left[0]}{left[1]}-{right[0]}{right[1] or ''}"
            row = dict(zip(CASE, key), contrast=label, left_method=left[0], left_step=left[1],
                       right_method=right[0], right_step=right[1], failed=max(a["failed"], b["failed"]))
            if not row["failed"]:
                for k in _fields(key[0], left, right):
                    row["d_" + k] = a[k] - b[k]
                if right != TEACHER:
                    row["joint_win"] = int(row["d_population_r2"] > 0 and row["d_active"] <= 0)
            rows.append(row)
    return pd.DataFrame(rows)


def contrasts(paired):
    rows = []
    groups = ENV + ["contrast", "left_method", "left_step", "right_method", "right_step"]
    for key, block in paired.groupby(groups, sort=False):
        left, right = key[-4:-2], key[-2:]
        fields = _fields(key[0], left, right)
        valid = block[block.failed == 0].sort_values("seed")
        values = valid.reindex(columns=["d_" + k for k in fields]).to_numpy(float)
        low, high = intervals(values)
        head = dict(zip(groups, key), n_seeds=len(block), n_pairs=len(valid),
                    n_failed=len(block)-len(valid))
        for k, v, lo, hi in zip(fields, values.T, low, high):
            lower = k in ("h1", "h2", "active", "test_y_mse")
            oriented = -v if lower else v
            row = dict(head, metric=k, mean=v.mean() if len(v) else np.nan,
                       median=np.median(v) if len(v) else np.nan,
                       sd=v.std(ddof=1) if len(v) > 1 else np.nan, low=lo, high=hi,
                       better="lower" if lower else "higher", wins=(oriented > 0).sum(),
                       ties=(oriented == 0).sum(), losses=(oriented < 0).sum())
            if k == "population_r2" and right != TEACHER:
                row["joint_wins"] = int(valid["joint_win"].sum()) if len(valid) else 0
            rows.append(row)
    return pd.DataFrame(rows)


def rebuild(raw, *, save_fits=True):
    frame = fits(raw)
    paired = differences(frame)
    outputs = {"summary": summary(frame), "paired": paired, "contrasts": contrasts(paired),
               "costs": summary(frame, costs=True)}
    if save_fits:
        outputs["fits"] = frame
    c.RESULTS.mkdir(exist_ok=True, parents=True)
    for name, data in outputs.items():
        path = c.RESULTS / (name + ".csv")
        tmp = path.with_suffix(".tmp")
        data.to_csv(tmp, index=False, lineterminator="\n")
        tmp.replace(path)
        print(name, len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-fits", action="store_true", help="Use only the small fits.csv")
    if parser.parse_args().from_fits:
        rebuild(pd.read_csv(c.RESULTS / "fits.csv", float_precision="round_trip"), save_fits=False)
    else:
        rebuild(read())
