"""Rebuild tidy CSVs from cached fits only. All positions in tables start at one."""
import argparse
import json

import torch
import numpy as np
import pandas as pd

from ..run import read
from . import engine as e
from .measure import structure

KEYS = ["shape", "seed", "branch"]
METRICS = ["r2", "no_path", "path_density", "pred_sd", "mse", "y_mse", "auprc", "tpr", "fdp",
           "n_selected", "exact", "empty", "full", "no_input", "no_hidden1", "no_hidden2",
           "both", "hidden_only", "excess", "B", "V", "R", "ll", "ll_row", "kl", "elbo",
           "train_pred_sd", "train_corr_y", "train_corr_signal", "train_signal_r2", "train_signal_mse"]


def write(name, rows):
    frame = pd.DataFrame(rows)
    e.RESULTS.mkdir(parents=True, exist_ok=True)
    out = e.RESULTS/(name+".csv")
    tmp = out.with_suffix(".tmp")
    frame.to_csv(tmp, float_format="%.12g", index=False, lineterminator="\n")
    tmp.replace(out)
    print(name, len(frame))
    return frame


def previous():
    rows = []
    for shape in (*e.SHAPES, "cosine"):
        for seed in e.SEEDS:
            data, old, cfg = e.old_case(shape, seed)
            xi = old["xi"]
            a = xi[:, -62:-2] > np.repeat(xi[:, -2:], [20, 40], axis=1)
            stats = structure(a.reshape(500, 3, 20).sum(axis=2), (20,)*3)
            np.testing.assert_allclose(stats["no_path"], old["no_path"][-1], atol=1e-7)
            rows.append(dict(shape=shape, seed=seed, r2=old["r2"][-1], pred_sd=old["pred_sd"][-1],
                             **{k:v for k,v in stats.items() if np.ndim(v)==0}))
    write("previous", rows)
    write("prior", [dict(branch=b, **e.starts.prior(b)) for b in ("D", "Layer", "Node")])


def unpack(keys, fit, data):
    p = len(fit["step"])
    columns = {k: v for k,v in fit.items() if isinstance(v,np.ndarray) and v.shape == (p,)
               and not k.startswith(("ab_", "grad_", "init_"))}
    for k, v in fit.items():
        if k.startswith("layer_") or (k.startswith("hidden_") and k != "hidden_only") or k == "c":
            for j, x in enumerate(v.T):
                columns[k+"_"+str(j+1)] = x
    columns["iid_connected"] = 32*(1-fit["no_path"])
    columns["iid_zero"] = fit["no_path"]**32
    columns["selected"] = [" ".join(map(str, np.where(x>.5)[0]+1)) for x in fit["pip"]]
    columns["true_selected"] = (fit["pip"][:, data["active"]]>.5).sum(1)
    columns["false_selected"] = fit["n_selected"]-columns["true_selected"]
    columns["train_B_null"] = data["y"][data["train"][:100]].astype(float).var()
    columns["train_B_gain"] = columns["train_B_null"]-fit["B"]
    columns["train_R_gain"] = columns["train_B_null"]-fit["R"]
    return pd.DataFrame(dict(**keys, **columns))


def initial(keys, fit):
    cfg = json.loads(fit["config"])
    summary = dict(**keys, n_thresholds=cfg["layout"]["R"], parameters=cfg["parameters"],
                   **{k[5:]:v for k,v in fit.items() if k.startswith("init_") and np.ndim(v)==0},
                   pip_mc=fit["node_pip"][0].mean(), gate_mc=fit["node_gate"][0].mean(),
                   kl_mc=fit["kl"][0])
    for name in ("transition", "closed", "above"):
        summary[name+"_mc"] = fit["layer_"+name][0, 1:].mean()
    for i,w in enumerate(fit["init_weight_sd"]):
        summary["sd_w"+str(i+1)] = w
    return summary


def effects(keys, fit):
    for i, step in enumerate(fit["ab_step"]):
        t = np.flatnonzero(fit["step"] == step)[0]
        for j in range(40):
            info = dict(**keys, step=step, layer=1+j//20, node=1+j%20,
                        **{k[8:]:v[i, j] for k,v in fit.items() if k.startswith("ab_node_")})
            for k,v in fit.items():
                if k.startswith("node_"):
                    info[k[5:]] = v[t, j]
            for suffix in ("", "_cond"):
                info["check_ll"+suffix] = fit["ab_h2_ll_check"+suffix][i, j-20] if j>=20 else np.nan
            for next_step in (50, 60, 80, 100, 120, 200, 1000):
                if next_step <= step:
                    continue
                q = np.flatnonzero(fit["step"] == next_step)[0]
                info[f"gate_{next_step}"] = fit["node_gate"][q,j]
                info[f"pip_{next_step}"] = fit["node_pip"][q,j]
            yield info


def grad_rows(keys, fit):
    for i,step in enumerate(fit["grad_step"]):
        for name in ("ll","negkl"):
            tau = fit["grad_"+name+"_tau"][i]
            v = fit["grad_"+name+"_v"][i]
            for l, part in enumerate(v.reshape(2,20), start=1):
                yield dict(**keys, step=step, term=name, layer=l, tau=tau, v_mean=part.mean(),
                           v_norm=np.linalg.norm(part), v_positive=(part>0).sum(),
                           **{f"v{j+1}":a for j,a in enumerate(part)})


def intervals(keys, fit, prefix):
    trace = fit["trace"]
    if keys["branch"] in e.FORKS:
        trace = np.vstack([prefix, trace])
    np.testing.assert_array_equal(trace[:,0], np.arange(1,1001))
    if not np.isfinite(trace).all():
        raise ValueError(keys)
    for lo,hi in zip(e.DENSE[:-1],e.DENSE[1:]):
        t = trace[lo:hi].astype(float)
        row = dict(**keys, first=lo+1, last=hi, steps=len(t), connected=t[:,5].mean(),
                   zero_steps=(t[:,5]==0).sum(), zero_fraction=(t[:,5]==0).mean(),
                   natural_connected=t[:,6].mean(), natural_zero=(t[:,6]==0).sum(),
                   grad_norm=t[:,2].mean(), clip=(t[:,2]>5).mean(), elbo=t[:,1].mean(),
                   ll=t[:,3].mean(), kl=t[:,4].mean())
        for j, v in enumerate(t[:,7:].T, 1):
            row[f"cap_steps_{j}"] = (v<1).sum()
            row[f"c_min_{j}"] = v.min()
        yield row


def paired(final):
    master = final.set_index(KEYS)
    out = []
    for (shape,seed,branch), row in master.iterrows():
        if branch == "D":
            continue
        for ref in (["D","P95A"] if branch=="P95B" else ["D"]):
            baseline = master.loc[(shape,seed,ref)]
            res = dict(shape=shape, seed=seed, branch=branch, reference=ref)
            for k in METRICS:
                res["delta_"+k] = float(row[k])-float(baseline[k])
            out.append(res)
    return pd.DataFrame(out)


def summarize(d, names, measures):
    frame = d.groupby(names, sort=False)[measures].agg(["median", "min", "max"])
    frame.columns = [k+"_"+label for k,label in frame.columns]
    return frame.reset_index()


def collect():
    starts, stream, timing, nodes, grads, chunks = [], [], [], [], [], []
    for shape in e.SHAPES:
        for seed in e.SEEDS:
            case = e.DATA/shape/str(seed)
            data = read(case/"data.npz")
            for branch in e.BRANCHES:
                dest = case/branch
                keys = dict(shape=shape, seed=seed, branch=branch)
                fit = read(dest/"fit.npz", skip=("xi", "reference"))
                if branch == "D":
                    prefix = fit["trace"][:40]
                if branch not in e.FORKS:
                    starts.append(initial(keys, fit))
                stream.append(unpack(keys, fit, data))
                chunks.extend(intervals(keys, fit, prefix))
                trace = fit["trace"]
                timing.append(dict(**keys, updates=len(trace), reused=1000-len(trace),
                                   **{k:fit[k] for k in ("setup_s","train_s","diagnostic_s","checkpoint_s")},
                                   clip_rate=(trace[:,2]>5).mean(), mean_grad=trace[:,2].mean(),
                                   any_cap_steps=(trace[:,7:]<1).any(1).sum(),
                                   **{k:v for k,v in fit.items() if k.startswith("diff_")}))
                if branch in ("D","N2000"):
                    nodes.extend(effects(keys, fit))
                if branch == "D":
                    grads.extend(grad_rows(keys, fit))
    write("initial", starts)
    write("cost", timing)
    write("training", chunks)
    write("node_effects", nodes)
    write("gradients", grads)
    all_rows = write("trajectory", pd.concat(stream,ignore_index=True))
    final = all_rows[(all_rows.step==1000) & ~all_rows.applied].copy()
    assert len(final)==225 and not final.duplicated(KEYS).any()
    write("final", final[KEYS+METRICS+["sse","sst","true_selected","false_selected","selected"]])
    write("summary", summarize(final, ["shape","branch"], METRICS))
    pairs = write("paired", paired(final))
    by = ["shape","branch","reference"]
    summary = summarize(pairs, by, ["delta_"+name for name in METRICS])
    points = pairs.pivot(index=by, columns="seed", values=["delta_r2", "delta_no_path"])
    points.columns = [f"{k}_{s}" for k, s in points.columns]
    write("paired_summary", summary.merge(points.reset_index(), on=by, validate="one_to_one"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", action="store_true")
    args = parser.parse_args()
    previous()
    if not args.previous:
        collect()
