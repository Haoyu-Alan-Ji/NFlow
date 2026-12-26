"""Recompute the full exploratory width curve without opening large fits or changing the lock."""
import argparse

import numpy as np
import pandas as pd

from . import base as b, tables, trend


def read_series(out, name):
    data = tables.read(out/(name+".csv"))
    original = data[data.stage == "main"]
    extra = tables.read(out/("trend_extra_"+name+".csv"))
    if (len(original) != 3*len(b.FORMAL) or len(extra) != len(b.FORMAL)*len(trend.EXTRA)
            or not (extra.gate_type == b.SMOOTH).all() or not extra.gate_scale.isin(trend.EXTRA).all()):
        raise ValueError("Separate the original experiment from the additional widths")
    return pd.concat([original, extra], ignore_index=True).sort_values(
        ["gate_type", "gate_scale", "seed"], ignore_index=True)


def check_series(fits, pips):
    keys = [(b.REQU, 1.)]+[(b.SMOOTH, w) for w in trend.WIDTHS]
    expected = {(k, w, seed) for k, w in keys for seed in b.FORMAL}
    actual = set(fits[["gate_type", "gate_scale", "seed"]].itertuples(index=False, name=None))
    if len(fits) != len(expected) or expected != actual:
        raise ValueError("Expected a single original gate and all widths for each formal seed")
    if not ((fits.stage == "main") & (fits.dgp == "sine") & (fits.steps == 2000) &
            (fits.draws == 500) & fits.status.isin(["ok", "failed"])).all():
        raise ValueError("The extra comparison must use the same sine protocol")
    for r in fits.itertuples(index=False):
        if (r.locked != int(r.gate_type == b.SMOOTH and r.gate_scale == 2.)
                or r.label != tables.label("sine", r.gate_type, r.gate_scale)):
            raise ValueError("Changed gate or lock in exploratory series")
    if not np.isfinite(fits.loc[fits.status == "ok", tables.METRICS].to_numpy(float)).all():
        raise ValueError("A successful fit has a non-finite metric")
    tables.check_pips(fits, pips)


def width_changes(fits):
    """Paired contrasts between adjacent widths and against the two widths of special interest."""
    frames = {w: f.set_index("seed").sort_index() for w, f in
              fits[fits.gate_type == b.SMOOTH].groupby("gate_scale")}
    widths = sorted(frames)
    comparisons = set(zip(widths[1:], widths[:-1]))
    comparisons.update((max(w, ref), min(w, ref)) for ref in (2., 3.) for w in widths if w != ref)
    changes = []
    for left, right in sorted(comparisons):
        a, c = frames[left], frames[right]
        valid = (a.status == "ok") & (c.status == "ok")
        for metric in ("r2", "train_r2", "mse", "tpr", "fp", "fn", "path_density",
                       "first4_recall", "last6_recall", "no_path", "near_constant", "negative"):
            delta = (a[metric] - c[metric])[valid]
            changes.append(dict(width=left, reference=right, metric=metric, n_total=len(a),
                                n_failed=int((~valid).sum()), higher=int((delta > 0).sum()),
                                same=int((delta == 0).sum()), lower=int((delta < 0).sum()),
                                **tables.mean_ci(delta)))
    return pd.DataFrame(changes)


def aggregate(fits, pips):
    check_series(fits, pips)
    summary = tables.summaries(fits)
    # Keep every finite outcome in the primary averages, including disconnected networks.
    diagnostics = fits[fits.status == "ok"].groupby(tables.KEY, sort=False).agg(
        median_r2=("r2", "median"), median_fp=("fp", "median"), median_fn=("fn", "median"),
        with_no_path=("no_path", lambda x: int((x > 0).sum())),
        zero_dparam_count=("dparam", lambda x: int((x == 0).sum()))).reset_index()
    summary = summary.merge(diagnostics, on=tables.KEY, how="left", validate="one_to_one")
    paired, contrasts = tables.comparisons(fits)
    return dict(summary=summary, paired=paired, contrasts=contrasts, changes=width_changes(fits))


def rebuild(out, check=False):
    for name, frame in aggregate(read_series(out, "fits"), read_series(out, "inputs")).items():
        path = out/("trend_"+name+".csv")
        if check:
            pd.testing.assert_frame_equal(frame, tables.read(path), check_dtype=False, atol=1e-12, rtol=1e-12)
            print("Verified", path.name, len(frame))
        else:
            tables.write(path, frame)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    rebuild(b.RESULTS, cli.parse_args().check)
