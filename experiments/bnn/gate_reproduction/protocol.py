"""Record original-gate replication and the width rule before running any Smooth Step arm."""
import argparse
import datetime
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import base as b, tables


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_once(name, body):
    path = b.DATA/name
    if path.exists():
        old = b.load(path)
        assert old["payload"] == body
    else:
        b.write_json(path, dict(recorded_utc=utc(), payload=body))


def control_table():
    rows = [r for stage in ("main", "transfer") for r in b.records(stage) if r["gate_type"] == b.REQU]
    for stage in ("main", "transfer"):
        assert sorted(r["seed"] for r in rows if r["stage"] == stage) == list(b.FORMAL)
    assert sum(r["pinned_replay"] for r in rows) == 3
    assert len({r["design_hash"] for r in rows}) == 40
    f, pip = tables.collect(rows, None, b.ROOT)
    tables.check_pips(f, pip)
    local = tables.summaries(f)
    hist = tables.read(b.RESULTS/"history.csv").assign(stage="historical")
    restored = tables.read(b.RESULTS/"archive_summary.csv")
    assert len(restored) == 1 and restored.iloc[0].n_total == 20
    metrics = ["r2", "mse", "tpr", "fpr", "fp", "fn", "accuracy", "dparam", "network_density", "path_density"]
    cols = ["dgp", "stage", "n_total", "n_valid", "n_failed"]
    cols += [f"{m}_{suffix}" for m in metrics for suffix in ("mean", "lo", "hi", "n")]
    out = pd.concat([frame[cols] for frame in (hist, restored, local)], ignore_index=True)
    for name in metrics:
        ref = hist.set_index("dgp")[name+"_mean"]
        out["vs_history_"+name] = out[name+"_mean"]-out.dgp.map(ref)
    return out


def freeze():
    path = b.DATA/"selection_rule.json"
    if not path.exists():
        assert not b.records("development")
        assert all(r["gate_type"] == b.REQU for st in ("main", "transfer") for r in b.records(st))
    table = control_table()
    tables.write(b.RESULTS/"requ_comparison.csv", table)
    print(table[["dgp", "stage", "r2_mean", "tpr_mean", "fp_mean", "path_density_mean"]].to_string(index=False))
    write_once(path.name, dict(development=list(b.DEV), formal=list(b.FORMAL), widths=list(b.WIDTHS),
                               direct=[1., 2.], fallback=2., rule="0 failures; >= TPR, <= FP and <= path "
                               "density vs development ReQU, then highest mean R2, then smaller width",
                               implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               control_table=hashlib.sha256((b.RESULTS/"requ_comparison.csv").read_bytes()).hexdigest()))


def check_control_table():
    p = b.load(b.DATA/"selection_rule.json")["payload"]
    assert hashlib.sha256((b.RESULTS/"requ_comparison.csv").read_bytes()).hexdigest() == p["control_table"]
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == p["implementation"]
    assert p["widths"] == list(b.WIDTHS) and p["development"] == list(b.DEV)
    assert (b.DATA/"branch_check.json").exists()


def choose(df):
    """Only paired development results may enter the choice."""
    assert set(df.stage) == {"development"} and set(df.dgp) == {"sine"}
    candidates = [(b.REQU, 1.)]+[(b.SMOOTH, w) for w in b.WIDTHS]
    assert len(df) == len(candidates)*len(b.DEV)
    rows = []
    for kind, width in candidates:
        group = df[(df.gate_type == kind) & (df.gate_scale == width)].sort_values("seed")
        assert tuple(group.seed) == b.DEV
        good = group[group.status == "ok"]
        metrics = ["r2", "train_r2", "mse", "tpr", "fpr", "fp", "fn", "dparam", "network_density",
                   "path_density", "x_open", "h1", "h2", "no_path", "train_s"]
        row = dict(gate_type=kind, gate_scale=width, n_total=len(group), failures=len(group)-len(good))
        row.update({k: float(good[k].mean()) for k in metrics})
        if len(good):
            row["tpr"] = float(np.rint(good.tpr*10).sum()/(10*len(good)))
        rows.append(row)
    ref = rows[0]
    if ref["failures"]:
        raise ArithmeticError("Development reference has failed fits")
    eligible = []
    for row in rows:
        row["eligible"] = int(row["gate_type"] == b.SMOOTH and not row["failures"] and
                              row["tpr"] >= ref["tpr"] and row["fp"] <= ref["fp"] and
                              row["path_density"] <= ref["path_density"])
        if row["eligible"]:
            eligible.append(row)
    chosen = min(eligible, key=lambda r: (-r["r2"], r["gate_scale"])) if eligible else next(r for r in rows if r["gate_type"] == b.SMOOTH and r["gate_scale"] == 2.)
    for row in rows:
        row["selected"] = int(row is chosen)
    if not eligible:
        assert chosen["gate_scale"] == 2.
    return pd.DataFrame(rows), chosen["gate_scale"], not bool(eligible)


def select():
    check_control_table()
    results, width, fallback = choose(pd.DataFrame(b.records("development")))
    path = b.DATA/"lock.json"
    if not path.exists():
        assert all(r["gate_type"] == b.REQU for st in ("main", "transfer") for r in b.records(st))
    cols = dict(width=width, fallback=fallback, main=sorted({1., 2., width}), transfer=[width],
                seeds=list(b.DEV), formal=list(b.FORMAL),
                reason="predeclared midpoint match" if fallback else "best R2 among eligible widths",
                development=results.astype(object).where(pd.notna(results), None).to_dict("records"))
    if path.exists():
        existing = b.lock()
        del existing["locked_utc"]
        assert existing == cols
    else:
        b.write_json(path, dict(locked_utc=utc(), **cols))
    tables.write(b.RESULTS/"width_choice.csv", results)
    tables.write(b.RESULTS/"lock.csv", pd.DataFrame([dict(locked_utc=b.lock()["locked_utc"], width=width,
                                                        fallback=int(fallback), reason=cols["reason"])]))
    print("Locked", b.lock()["locked_utc"], width, cols["reason"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "select"))
    command = parser.parse_args().action
    freeze() if command == "freeze" else select()
