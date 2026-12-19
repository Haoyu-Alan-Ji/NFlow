"""Regenerate compact tables without training. CSV column labels count inputs from one."""
import argparse
import json

import torch  # Load the same runtime as the fits before the scientific Python stack.
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from ..run import read
from . import engine as e, design
from .study import folder, RESULTS, choices

MEASURES = ["r2", "sse", "sst", "mse", "y_mse", "pred_sd", "auprc", "tpr", "fdp",
            "fpr", "n_selected", "exact", "empty", "full", "no_path", "path_density"]
DIAGNOSTICS = ["ll", "kl", "elbo"]
TIMES = ["setup_s", "donor_s", "transfer_s", "capture_s", "updates_s", "train_s",
         "readout_s", "total_s", "diagnostic_s"]
DELTAS = ["r2", "mse", "y_mse", "auprc", "tpr", "fdp", "n_selected", "no_path",
          "pred_sd", "exact", "true_selected", "false_selected", "complete_components"]


def save_table(name, df):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS/(name + ".csv")
    payload = df.to_csv(index=False, float_format="%.15g", lineterminator="\n").encode("utf8")
    if not path.exists():
        path.write_bytes(payload)
    elif path.read_bytes() != payload:
        raise ValueError(f"Refusing to replace differing output {path}")
    print(name, len(df))


def ranges(df, groups, metrics):
    summary = df.groupby(groups, sort=False)[metrics].agg(["median", "min", "max"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    return summary.reset_index()


def ids(mask):
    return " ".join(map(str, np.flatnonzero(mask)+1))


def transitions(first, last, actual):
    return dict(retained=(first & last & actual).sum(), found=(~first & last & actual).sum(),
                lost=(first & ~last & actual).sum(), missed=(~first & ~last & actual).sum(),
                corrected=(first & ~last & ~actual).sum(), added_fp=(~first & last & ~actual).sum(),
                kept_fp=(first & last & ~actual).sum())


def summary_row(record, data, i):
    pip = record["pip"][i]
    selected = pip > .5
    true = np.isin(np.arange(len(pip)), data["active"])
    gate = record["group_gate"][i, :len(pip)]
    cfg = json.loads(record["config"])
    return dict(epoch=record["steps"][i], **{k: record[k][i] for k in MEASURES + DIAGNOSTICS},
                near_constant=record["pred_sd"][i] < cfg["near_constant_sd"],
                true_selected=(selected & true).sum(), false_selected=(selected & ~true).sum(),
                complete_components=selected[data["groups"]].all(axis=1).sum(),
                truth=ids(true), selected=ids(selected), gate_true=gate[true].mean(),
                gate_null=gate[~true].mean(), pip_true=pip[true].mean(), pip_null=pip[~true].mean())


def detail(keys, data, rec, path):
    p = data["X"].shape[1]
    actual = np.isin(np.arange(p), data["active"])
    q0, q1 = rec["pip"][[0, -1]]
    initial, final = q0 > .5, q1 > .5
    rank = lambda scores: rankdata(-scores, method="average")
    inputs = pd.DataFrame(dict(**keys, column=np.arange(p)+1, active=actual, default_pip=rec["p0"],
                               target=rec["target"], pip0=q0, rank0=rank(q0), select0=initial,
                               pip0_mc=rec["group_pip"][0, :p], gate0=rec["group_gate"][0, :p],
                               pip=q1, rank=rank(q1), select=final, gate=rec["group_gate"][-1, :p]))
    move = dict(**keys, changed=rec["changed"], auprc0=rec["auprc"][0], auprc=rec["auprc"][-1],
                init_tp=(initial & actual).sum(), init_fp=(initial & ~actual).sum(),
                **transitions(initial, final, actual), final_tp=(final & actual).sum(),
                final_fp=(final & ~actual).sum(), r2=rec["r2"][-1])
    if keys["method"] != "Default":
        score = read(path/"score.npz")
        a = score["score"]
        # Descriptive only. These labels are never used in mapping or fitting.
        flagged = a > (0 if "s" in score else .5)
        inputs["score"], inputs["score_rank"], inputs["flagged"] = a, rank(a), flagged
        for k in ("G", "D", "u", "s", "rho"):
            if k in score:
                inputs[k] = score[k]
        move.update(score_ap=average_precision_score(actual, a), flag_tp=(flagged & actual).sum(),
                    flag_fp=(flagged & ~actual).sum(), flags=ids(flagged),
                    tied=np.ptp(a) == 0, flagged_components=flagged[data["groups"]].all(axis=1).sum())
        for tag, target in [("flag_to_init", initial), ("flag_to_final", final)]:
            move.update({tag+"_"+k: n for k, n in transitions(flagged, target, actual).items()})
    return inputs, move


def paired(left, right, on):
    baseline = right.set_index(on)
    diffs = []
    for _, row in left.iterrows():
        ref = baseline.loc[tuple(row[k] for k in on)]
        diff = {k: row[k] for k in ("stage", "shape", "seed", "method")}
        for k in DELTAS:
            diff[k] = row[k]
            diff["base_"+k] = ref[k]
            diff["delta_"+k] = float(row[k])-float(ref[k])
        diffs.append(diff)
    return pd.DataFrame(diffs)


def layer_summary(rec, p):
    """Draw-wise probability that a whole layer lacks an open source."""
    xi = rec["xi"]
    v = xi[:, -p-42:-2]
    active = v > np.repeat(xi[:, -2:], [p, 40], axis=1)
    empty = np.stack([~a.any(axis=1) for a in np.split(active, [p, p+20], axis=1)])
    np.testing.assert_allclose(empty.any(axis=0).mean(), rec["no_path"][-1], atol=1e-7)
    return dict(zip(("no_input", "no_hidden1", "no_hidden2"), empty.mean(axis=1)))


def compile_stage(stage):
    is_b = stage == "B"
    rows, series, inputs, moves = [], [], [], []
    for block in (["B"] if is_b else ["A1", "A2", "A3"]):
        for shape in (choices() if is_b else design.SHAPES[block]):
            for seed in (e.SEEDS_B if is_b else e.SEEDS_A):
                dest = folder(block, shape, seed)
                data = read(dest/"data.npz")
                for method in (e.METHODS if is_b else ["Default"]):
                    path = dest/method
                    rec = read(path/"fit.npz", skip=("trace",))
                    keys = dict(stage=block, shape=shape, seed=seed, method=method)
                    if tuple(rec["steps"]) != e.STEPS:
                        raise ValueError(path)
                    for i in range(len(e.STEPS)):
                        series.append(dict(**keys, **summary_row(rec, data, i)))
                    rows.append(dict(**series[-1], **{k: rec[k] for k in TIMES}, **layer_summary(rec, data["X"].shape[1]),
                                     signal_var=data["signal_var"], component_var=data["population_component_var"],
                                     p=data["X"].shape[1], groups=" | ".join(" ".join(map(str, g+1))
                                                                           for g in data["groups"])))
                    cols, move = detail(keys, data, rec, path)
                    inputs.append(cols)
                    moves.append(move)
    frame = pd.DataFrame(rows)
    save_table(stage+"_fits", frame)
    save_table(stage+"_diagnostics", pd.DataFrame(series))
    save_table(stage+"_inputs", pd.concat(inputs, ignore_index=True))
    save_table(stage+"_summary", ranges(frame, ["stage", "shape", "method"], MEASURES + [
        "true_selected", "false_selected", "complete_components", "train_s", "total_s"]))
    if is_b:
        changes = pd.DataFrame(moves)
        save_table("B_changes", changes)
        save_table("B_change_summary", ranges(changes, ["shape", "method"],
                   ["score_ap", "flag_tp", "flag_fp", "init_tp", "init_fp", "auprc0", "retained",
                    "found", "lost", "corrected", "added_fp", "final_tp", "final_fp"]))
        d = paired(frame[frame.method != "Default"], frame[frame.method == "Default"], ["shape", "seed"])
    else:
        d = paired(frame[frame.stage == "A3"], frame[frame.stage == "A2"], ["shape", "seed"])
    save_table(stage+"_paired", d)
    save_table(stage+"_paired_summary", ranges(d, ["shape", "method"], ["delta_"+k for k in DELTAS]))


def time_table():
    rows = []
    shape = choices()[1]
    for seed in e.SEEDS_B:
        dest = folder("B", shape, seed)
        for method in e.METHODS[1:]:
            r = read(dest/"time"/(method+".npz"), skip=("xi", "trace"))
            donor = read(dest/method/"fit.npz", skip=("xi", "trace"))
            row = dict(shape=shape, seed=seed, method=method,
                       **{k: r[k] for k in ("extra", "overhead_s", "extra_s", "load_and_capture_s",
                                            "default_total_s", "method_total_s")})
            for k in MEASURES:
                row[k] = donor[k][-1]
                row["continued_"+k] = r[k]
                row["delta_"+k] = float(row[k])-float(r[k])
            row["continued_selected"] = ids(r["pip"] > .5)
            rows.append(row)
    frame = pd.DataFrame(rows)
    save_table("B_time", frame)
    save_table("B_time_summary", ranges(frame, ["method"], ["extra", "overhead_s", "extra_s",
               "default_total_s", "method_total_s", "delta_r2", "delta_auprc", "delta_tpr", "delta_fdp"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("A", "B", "time"))
    stage = parser.parse_args().stage
    time_table() if stage == "time" else compile_stage(stage)
