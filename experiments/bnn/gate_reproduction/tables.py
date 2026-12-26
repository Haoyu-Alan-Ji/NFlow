"""Paired gate experiments. Each observation is one seed and one final fit."""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .. import design
from ..fit import LAYOUT, THRESHOLD
from .scoring import score, weights

ORIGINAL = "normalized_requ"
SMOOTH = "smooth_step"
STAGES = ("development", "main", "transfer")
DGP = {"sine": "正弦和式交互", "product": "乘积混合"}
KEY = ["label", "stage", "dgp", "gate_type", "gate_scale", "locked"]
ID = KEY + ["seed", "status"]
PIPS = [f"pip_{j}" for j in range(1, LAYOUT.widths[0]+1)]
UNITS = [f"h{i}_pip_{j}" for i, width in enumerate(LAYOUT.widths[1:-1], 1)
         for j in range(1, width+1)]
FLAGS = ["all_selected", "empty", "near_constant", "negative", "exact", "first4_only"]
METRICS = [
    "r2", "mse", "tpr", "fpr", "fp", "fn", "dparam", "network_density", "path_density",
    "train_r2", "train_mse", "tp", "accuracy", "fdp", "n_selected", "x_open", "h1", "h2",
    "h1_selected", "h2_selected", "no_path", "pred_sd", "first4_recall", "last6_recall",
    *FLAGS, "train_s",
]


def label(dgp, gate_type, gate_scale):
    gate = {ORIGINAL: "Normalized ReQU ρ", SMOOTH: "Smooth Step δ"}[gate_type]
    return f"{DGP[dgp]} · {gate}={gate_scale:g}"


def mean_ci(values):
    """79070b35 aggregate_final_mlp.mean_ci plus the sample standard deviation."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    n = len(a)
    mu = float(a.mean()) if n else np.nan
    sd = float(a.std(ddof=1)) if n > 1 else np.nan
    half = float(student_t.ppf(.975, n-1))*sd/np.sqrt(n) if n > 1 else np.nan
    return dict(mean=mu, sd=sd, lo=mu-half, hi=mu+half, n=n)


FIT_COLUMNS = ID + ["source", "steps", "draws", "error", *METRICS, "selected", *PIPS[:design.ACTIVE]]


def add_selection(row, pip, fit):
    pip.update(zip(PIPS, fit["pip"].astype(float), strict=True))
    pip.update(zip(UNITS, fit["hidden_pip"].astype(float), strict=True))
    row["selected"] = " ".join(map(str, fit["selected"]))
    row.update({k: pip[k] for k in PIPS[:design.ACTIVE]})


def collect(records, width, root, *, rescore_device=None):
    """Export one scalar row and one marginal PIP row from each joint archive."""
    fits, pips = [], []
    for r in records:
        locked = int(r["gate_type"] == SMOOTH and r["gate_scale"] == width)
        key = dict(label=label(r["dgp"], r["gate_type"], r["gate_scale"]), locked=locked,
                   **{k: r[k] for k in ("stage", "dgp", "gate_type", "gate_scale", "seed", "status")})
        row = dict(key, **{k: r.get(k) for k in ("source", "steps", "draws", "error", *METRICS)})
        pip = dict(key)
        if r["status"] == "ok":
            with np.load(root/r["path"], allow_pickle=False) as fit:
                if rescore_device is not None:
                    d = design.generate(r["seed"], "sine" if r["dgp"] == "sine" else 1.)
                    check = score(d, fit["xi"], r["gate_type"], r["gate_scale"], device=rescore_device)
                    for k, v in check.items():
                        archived = r[k] if np.isscalar(v) else fit[k]
                        np.testing.assert_allclose(v, archived, rtol=1e-8, atol=1e-10,
                                                   err_msg=f"{r['path']} {k}")
                add_selection(row, pip, fit)
        fits.append(row)
        pips.append(pip)
    return pd.DataFrame(fits, columns=FIT_COLUMNS), pd.DataFrame(pips, columns=ID + PIPS + UNITS)


def check_grid(fits):
    from . import base
    if not fits.status.isin(["ok", "failed"]).all():
        raise ValueError("A fit has neither a successful nor a failed status")
    chosen = fits.loc[fits.locked == 1, "gate_scale"].unique()
    if len(chosen) != 1 or chosen[0] not in base.WIDTHS:
        raise ValueError("Expected one locked Smooth Step width")
    width = chosen[0]
    expected = set()
    for stage, options in (("development", base.WIDTHS), ("main", {1., 2., width}), ("transfer", [width])):
        dgp = "product" if stage == "transfer" else "sine"
        seeds = base.DEV if stage == "development" else base.FORMAL
        for seed in seeds:
            expected.add((stage, dgp, seed, ORIGINAL, 1.))
            expected.update((stage, dgp, seed, SMOOTH, w) for w in options)
    actual = fits[["stage", "dgp", "seed", "gate_type", "gate_scale"]]
    if len(fits) != len(expected) or set(map(tuple, actual.to_numpy())) != expected:
        raise ValueError("Unexpected gate, seed, duplicate, or missing experiment")
    for row in fits.itertuples(index=False):
        if row.label != label(row.dgp, row.gate_type, row.gate_scale):
            raise ValueError("Gate labels disagree with decoder settings")
        if row.locked != int(row.gate_type == SMOOTH and row.gate_scale == width):
            raise ValueError("Incorrect lock annotation")
    ok = fits.status == "ok"
    if not ((fits.loc[ok, "steps"] == 2000) & (fits.loc[ok, "draws"] == 500)).all():
        raise ValueError("Unexpected number of updates or posterior draws")
    if not np.isfinite(fits.loc[ok, METRICS].to_numpy(float)).all():
        raise ValueError("A successful fit has a missing or non-finite metric")


def check_pips(fits, pips):
    """Recompute strict selections and compressed weight counts from marginal probabilities."""
    pd.testing.assert_frame_equal(fits[ID], pips[ID], check_dtype=False)
    ok = fits.status == "ok"
    valid = fits[ok]
    x = pips.loc[ok, PIPS].to_numpy(float)
    h = pips.loc[ok, UNITS].to_numpy(float).reshape(len(valid), 2, LAYOUT.widths[1])
    for a in (x, h):
        if not ((a >= 0.) & (a <= 1.)).all():
            raise ValueError("Invalid inclusion probabilities")
    mask = x > THRESHOLD
    names = [" ".join(map(str, np.flatnonzero(m)+1)) for m in mask]
    if valid.selected.fillna("").tolist() != names:
        raise ValueError("Selected input indices disagree with PIPs")
    nx = mask.sum(1)
    n1, n2 = (h > THRESHOLD).sum(2).T
    tp = mask[:, :design.ACTIVE].sum(1)
    fp = nx-tp
    np.testing.assert_allclose(valid[PIPS[:design.ACTIVE]], x[:, :design.ACTIVE])
    np.testing.assert_allclose(valid[["h1_selected", "h2_selected"]], np.c_[n1, n2])
    np.testing.assert_allclose(valid[["h1", "h2"]], h.sum(2), atol=1e-6)
    check = dict(n_selected=nx, x_open=x.sum(1), tp=tp, fp=fp, fn=design.ACTIVE-tp,
                 tpr=tp/design.ACTIVE, fpr=fp/(design.P-design.ACTIVE),
                 all_selected=nx == design.P, empty=nx == 0, exact=(tp == design.ACTIVE) & (fp == 0),
                 first4_only=mask[:, :4].all(1) & (nx == 4),
                 first4_recall=mask[:, :4].mean(1), last6_recall=mask[:, 4:design.ACTIVE].mean(1),
                 dparam=weights(nx, n1, n2)/weights(*LAYOUT.widths[:-1]))
    for name, expected in check.items():
        np.testing.assert_allclose(valid[name], expected, atol=1e-7, err_msg=name)


def summaries(fits):
    rows = []
    for key, block in fits.groupby(KEY, sort=False):
        ok = block[block.status == "ok"]
        row = dict(zip(KEY, key))
        row.update(n_total=len(block), n_valid=len(ok), n_failed=len(block)-len(ok))
        for metric in METRICS:
            for suffix, v in mean_ci(ok[metric]).items():
                row[f"{metric}_{suffix}"] = v
        row.update({k+"_count": int(ok[k].sum()) for k in FLAGS})
        rows.append(row)
    return pd.DataFrame(rows)


def comparisons(fits):
    """Smooth Step minus the same-stage, same-DGP ReQU baseline, aligned by data seed."""
    paired, contrasts = [], []
    for (stage, dgp), group in fits.groupby(["stage", "dgp"], sort=False):
        ref = group[group.gate_type == ORIGINAL].set_index("seed").sort_index()
        for width, arm in group[group.gate_type == SMOOTH].groupby("gate_scale"):
            arm = arm.set_index("seed").sort_index()
            if not arm.index.equals(ref.index):
                raise ValueError("Gate comparison requires exactly matching seed sets")
            valid = (arm.status == "ok") & (ref.status == "ok")
            key = dict(stage=stage, dgp=dgp, gate_scale=width, locked=int(arm.locked.iloc[0]),
                       left=arm.label.iloc[0], right=ref.label.iloc[0])
            delta = arm[METRICS].astype(float) - ref[METRICS].astype(float)
            delta.loc[~valid] = np.nan
            meta = pd.DataFrame(dict(**key, valid=valid.astype(int),
                                     left_status=arm.status, right_status=ref.status))
            paired.append(meta.join(delta.add_prefix("d_")).reset_index())
            counts = dict(n_total=len(arm), n_valid=int(valid.sum()), n_failed=int((~valid).sum()),
                          left_failed=int((arm.status == "failed").sum()),
                          right_failed=int((ref.status == "failed").sum()))
            for name in METRICS:
                contrasts.append(dict(**key, metric=name, **counts, **mean_ci(delta[name])))
    return pd.concat(paired, ignore_index=True), pd.DataFrame(contrasts)


def aggregate(fits, pips):
    check_grid(fits)
    check_pips(fits, pips)
    paired, contrasts = comparisons(fits)
    return dict(summary=summaries(fits), paired=paired, contrasts=contrasts)


def write(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(path)
    print("Wrote", path.name, len(df))


def read(path):
    return pd.read_csv(path, float_precision="round_trip", dtype={"selected": str})


def rebuild(out, *, check=False):
    """Only fits.csv and inputs.csv are needed to reproduce all grouped and paired statistics."""
    for name, df in aggregate(read(out/"fits.csv"), read(out/"inputs.csv")).items():
        path = out/(name+".csv")
        if check:
            pd.testing.assert_frame_equal(df, read(path), check_dtype=False, atol=1e-12, rtol=1e-12)
            print("Verified", path.name, len(df))
        else:
            write(path, df)


def main():
    from . import base
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify summaries from the two compact CSVs")
    mode.add_argument("--from-fits", action="store_true", help="rebuild summaries using just the compact CSVs")
    mode.add_argument("--rescore", action="store_true", help="also verify each archived xi on the original device")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="original device for --rescore")
    args = p.parse_args()
    out = base.RESULTS
    if args.check or args.from_fits:
        rebuild(out, check=args.check)
        return
    if args.rescore and args.device == "cuda":
        base.setup()
    elif args.rescore:
        import torch
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
    rows = [r for stage in STAGES for r in base.records(stage)]
    rows.sort(key=lambda r: (STAGES.index(r["stage"]), r["gate_type"], r["gate_scale"], r["seed"]))
    fits, pips = collect(rows, base.lock()["width"], base.ROOT,
                         rescore_device=args.device if args.rescore else None)
    frames = aggregate(fits, pips)
    for name, frame in dict(fits=fits, inputs=pips, **frames).items():
        write(out/(name+".csv"), frame)
    rebuild(out, check=True)


if __name__ == "__main__":
    main()
