"""Primary results and seed-paired intervals from final readouts or compact CSVs."""
import argparse

import numpy as np
import pandas as pd
import torch

from .. import design
from ..fit import LAYOUT, THRESHOLD
from . import base
from .scoring import PRODUCT_PAIRS, SINE_PAIRS, score

MODES = {"ordinary": "普通输出", "unit": "单位尺度输出",
         "short": "短程条件后验引导", "full": "全程条件后验重参数化"}
DGP = {"sine": "正弦和式交互", "product": "乘积混合"}
BOOT_SEED, N_BOOT = 650427, 10_000
START = ["ax", "a1", "a2"]
CONFIG = START + ["mode"]
GROUP = ["label", "stage", "dgp", *CONFIG, "locked"]
KEY = GROUP + ["seed", "status"]
COST = ["train_s", "total_s", "peak_mb"]
MEASURES = [
    "r2", "mse", "test_y_mse", "tp", "fn", "fp", "tpr", "fpr", "fdp", "n_selected",
    "first4_recall", "last6_recall", "x_open", "h1", "h2", "hidden", "h1_selected",
    "h2_selected", "h1_sparsity", "h2_sparsity", "sparsity", "path_density", "no_path",
    "pred_sd", *COST,
]
FLAGS = ["negative", "near_constant", "exact", "all_selected", "empty", "first4_only"]
PIPS = [f"pip_{j}" for j in range(1, LAYOUT.widths[0]+1)]
HIDDEN_PIPS = [f"h{layer}_pip_{j}" for layer, width in enumerate(LAYOUT.widths[1:-1], 1)
               for j in range(1, width+1)]


def label(dgp, ax, a1, a2, mode):
    return f"{DGP[dgp]} · ({ax:g}, {a1:g}, {a2:g}) · {MODES[mode]}"



def rescore(row, saved):
    """Recreate the split and evaluate xi as stored, without fitting or transforming."""
    data = design.generate(row["seed"], "sine" if row["dgp"] == "sine" else 1.)
    xi = saved["xi"]
    if len(xi) != row["draws"]:
        raise ValueError("Posterior sample count changed")
    for k, value in score(data, xi).items():
        reference = row[k] if np.isscalar(value) else saved[k]
        np.testing.assert_allclose(value, reference, rtol=1e-10, atol=1e-12, err_msg=f"{row['path']} {k}")


def collect(records, lock, root, verify=False):
    """Extract compact seed and PIP tables from the saved final readouts."""
    fits, inputs = [], []
    for row in records:
        cfg = tuple(row[k] for k in CONFIG)
        key = dict(label=label(row["dgp"], *cfg), locked=int(all(row[k] == lock[k] for k in CONFIG)),
                   **{k: row[k] for k in ("stage", "dgp", *CONFIG, "seed", "status")})
        fit = {**key, **{k: row.get(k) for k in ("steps", "draws", "error", *MEASURES, *FLAGS)}}
        pips = dict(key)
        if row["status"] == "ok":
            pairs = SINE_PAIRS if row["dgp"] == "sine" else PRODUCT_PAIRS
            with np.load(root / row["path"]) as saved:
                if verify:
                    rescore(row, saved)
                pips.update(zip(PIPS, saved["pip"], strict=True))
                pips.update(zip(HIDDEN_PIPS, saved["hidden_pip"], strict=True))
                fit.update({k: pips[k] for k in PIPS[:10]})
                fit["selected"] = " ".join(map(str, saved["selected"]))
                for (a, b), joint, both in zip(pairs, saved["joint"], saved["pair_selected"], strict=True):
                    fit[f"joint_{a+1}_{b+1}"] = joint
                    fit[f"pair_{a+1}_{b+1}"] = int(both)
        fits.append(fit)
        inputs.append(pips)
    endpoints = [f"{name}_{a+1}_{b+1}" for a, b in SINE_PAIRS for name in ("joint", "pair")]
    columns = KEY + ["steps", "draws", "error", *MEASURES, *FLAGS, "selected", *PIPS[:10], *endpoints]
    return pd.DataFrame(fits, columns=columns), pd.DataFrame(inputs, columns=KEY + PIPS + HIDDEN_PIPS)


def validate(fits, inputs):
    """Check formal seed/configuration coverage, budget and PIP accounting."""
    if not fits.status.isin(["ok", "failed"]).all():
        raise ValueError("Every formal fit must have status ok or failed")
    locks = fits.loc[fits.locked == 1, CONFIG].drop_duplicates()
    if len(locks) != 1:
        raise ValueError("Need one locked configuration")
    chosen = tuple(locks.iloc[0])
    expected = {("main", "sine", *chosen[:3], mode) for mode in MODES}
    expected.add(("main", "sine", 0., 0., 0., "ordinary"))
    expected.add(("transfer", "product", *chosen))
    expected = {(*key, seed) for key in expected for seed in base.FORMAL}
    actual = fits[["stage", "dgp", *CONFIG, "seed"]]
    if len(actual) != len(expected) or set(map(tuple, actual.to_numpy())) != expected:
        raise ValueError("Wrong formal configurations, seeds, missing or duplicate fit")
    for row in fits.itertuples():
        cfg = (row.ax, row.a1, row.a2, row.mode)
        if row.label != label(row.dgp, *cfg) or row.locked != int(cfg == chosen):
            raise ValueError("Incorrect configuration label or lock flag")
    pd.testing.assert_frame_equal(fits[KEY], inputs[KEY], check_dtype=False)
    ok = fits.status == "ok"
    valid = fits[ok]
    if not ((valid.steps == 1000) & (valid.draws == 500)).all():
        raise ValueError("Unexpected training or readout budget")
    if not np.isfinite(valid[MEASURES + FLAGS].to_numpy(float)).all():
        raise ValueError("Missing or non-finite metric for a successful fit")
    p = inputs.loc[ok, PIPS].to_numpy(float)
    h = inputs.loc[ok, HIDDEN_PIPS].to_numpy(float).reshape(-1, len(LAYOUT.widths)-2, LAYOUT.widths[1])
    for a in (p, h):
        if not ((a >= 0) & (a <= 1)).all():
            raise ValueError("Invalid PIP")
    chosen_inputs = p > THRESHOLD
    selected = [" ".join(map(str, np.flatnonzero(mask)+1)) for mask in chosen_inputs]
    if valid.selected.fillna("").tolist() != selected:
        raise ValueError("Input PIPs and selected indices disagree")
    np.testing.assert_allclose(valid[PIPS[:10]], p[:, :10])
    np.testing.assert_allclose(valid.tp, chosen_inputs[:, :10].sum(1))
    np.testing.assert_allclose(valid.fp, chosen_inputs[:, 10:].sum(1))
    np.testing.assert_allclose(valid.n_selected, chosen_inputs.sum(1))
    np.testing.assert_allclose(valid.x_open, p.sum(1))
    np.testing.assert_allclose(valid[["h1", "h2"]], h.sum(2))
    np.testing.assert_allclose(valid[["h1_selected", "h2_selected"]], (h > THRESHOLD).sum(2))
    return chosen


def summaries(fits):
    """Statistics over successful fits plus explicit denominators for failures."""
    rows, detail = [], []
    for group, block in fits.groupby(GROUP, sort=False):
        key = dict(zip(GROUP, group))
        valid = block[block.status == "ok"]
        counts = dict(n_total=len(block), n_valid=len(valid), n_failed=len(block)-len(valid))
        row = {**key, **counts}
        row.update({k + "_mean": valid[k].mean() for k in MEASURES + FLAGS})
        for k in ("r2", "mse", "test_y_mse", "train_s"):
            row[k + "_median"] = valid[k].median()
            row[k + "_sd"] = valid[k].std(ddof=1)
        row.update({k + "_count": int(valid[k].sum()) for k in FLAGS})
        rows.append(row)
        for i, k in enumerate(PIPS[:10], start=1):
            selected = valid[k] > THRESHOLD
            detail.append(dict(**key, kind="input", i=i, j=None, **counts, pip_mean=valid[k].mean(),
                               recall=selected.mean(), selected_count=int(selected.sum())))
        pairs = SINE_PAIRS if key["dgp"] == "sine" else PRODUCT_PAIRS
        for a, b in pairs:
            i, j = a+1, b+1
            joint = valid[f"joint_{i}_{j}"]
            both = valid[f"pair_{i}_{j}"]
            np.testing.assert_array_equal(both, (valid[f"pip_{i}"] > THRESHOLD) & (valid[f"pip_{j}"] > THRESHOLD))
            detail.append(dict(**key, kind="pair", i=i, j=j, **counts, pip_mean=joint.mean(),
                               recall=both.mean(), selected_count=int(both.sum())))
    return pd.DataFrame(rows), pd.DataFrame(detail)


def comparisons(fits, chosen):
    """Paired percentile intervals, with the same seed resample for every metric."""
    by_label = {name: block.set_index("seed").sort_index()
                for name, block in fits[fits.stage == "main"].groupby("label")}
    ordinary, unit, short, full = [label("sine", *chosen[:3], mode) for mode in MODES]
    zero = label("sine", 0., 0., 0., "ordinary")
    pairs = [
        ("unit_minus_ordinary", unit, ordinary),
        ("short_minus_unit", short, unit),
        ("full_minus_short", full, short),
        ("full_minus_unit", full, unit),
        ("gate", ordinary, zero),
        ("total", label("sine", *chosen), zero),
    ]
    paired, contrasts = [], []
    for name, left, right in pairs:
        a, b = by_label[left], by_label[right]
        if not a.index.equals(b.index):
            raise ValueError("The two arms must contain identical seed sets")
        valid = (a.status == "ok") & (b.status == "ok")
        key = dict(contrast=name, left=left, right=right)
        counts = dict(n_total=len(a), n_valid=int(valid.sum()),
                      left_failed=int((a.status == "failed").sum()),
                      right_failed=int((b.status == "failed").sum()))
        diff = a[MEASURES + FLAGS].astype(float) - b[MEASURES + FLAGS].astype(float)
        diff.loc[~valid] = np.nan
        info = pd.DataFrame(dict(**key, left_status=a.status, right_status=b.status, valid=valid.astype(int)))
        paired.append(info.join(diff.add_prefix("d_")).reset_index())
        # Reuse the bootstrap stream between contrasts over the same ordered seed cohort.
        n = counts["n_valid"]
        indices = np.random.default_rng(BOOT_SEED).integers(n, size=(N_BOOT, n)) if n else None
        for metric, delta in diff.loc[valid].items():
            lo, hi = np.nan, np.nan
            if n:
                boot = delta.to_numpy(float)[indices].mean(1)
                lo, hi = np.quantile(boot, [.025, .975])
            contrasts.append(dict(**key, metric=metric, **counts, mean=delta.mean(),
                                  median=delta.median(), sd=delta.std(ddof=1), lo=lo, hi=hi,
                                  bootstrap_seed=BOOT_SEED, resamples=N_BOOT))
    return pd.concat(paired, ignore_index=True), pd.DataFrame(contrasts)


def aggregate(fits, inputs):
    locked = validate(fits, inputs)
    summary, selection = summaries(fits)
    paired, contrasts = comparisons(fits, locked)
    return dict(summary=summary, selection=selection, paired=paired, contrasts=contrasts)


def read(path):
    return pd.read_csv(path, float_precision="round_trip", dtype={"selected": str})


def write(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(path)
    print(path.name, len(frame))


def rebuild(out, *, check=False):
    """Reproduce every formal estimate with no access to the local data archives."""
    fits, inputs = read(out/"fits.csv"), read(out/"inputs.csv")
    for name, table in aggregate(fits, inputs).items():
        path = out/(name+".csv")
        if check:
            pd.testing.assert_frame_equal(table, read(path), check_dtype=False, rtol=1e-12, atol=1e-12)
            print("Verified", path.name, len(table))
        else:
            write(path, table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--from-fits", action="store_true", help="regenerate summaries from fits and inputs CSVs")
    src.add_argument("--check", action="store_true", help="verify existing summaries using just the CSVs")
    src.add_argument("--rescore", action="store_true", help="also verify archived scores from final xi")
    args = parser.parse_args()
    out = base.RESULTS
    if args.from_fits or args.check:
        rebuild(out, check=args.check)
        return
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    fits, inputs = collect(base.records("main") + base.records("transfer"),
                           base.lock()["selected"], base.ROOT, verify=args.rescore)
    tables = aggregate(fits, inputs)
    for name, table in dict(fits=fits, inputs=inputs, **tables).items():
        write(out/(name+".csv"), table)
    rebuild(out, check=True)


if __name__ == "__main__":
    main()
