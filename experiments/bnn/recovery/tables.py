"""Read fixed-draw archives without fitting. The seed is always the pairing unit."""
import argparse
import json

import numpy as np
import pandas as pd

from . import protocol as p
from .rates import multipliers
from .diagnostics import cosine

KEY = ["shape","n","seed","branch"]
SCORE = ["r2","mse","y_mse","pred_sd","no_path","path_density","n_selected","tpr","fdp",
         "auprc","full","empty","exact","no_input","no_hidden1","no_hidden2","both",
         "S","level","corr_signal","signal_r2","full_signal_r2","B","V","V_intercept","V_shape",
         "full_B","full_V","full_V_intercept","full_V_shape","full_R","ll","ll_row","kl","elbo"]
PROJ = ["population_r2","population_mse","constant_gain","covered_gain","remainder_gain",
        "g1","g2","g3","g4","g_ge3","g4_pair"]
WINDOWS = (0,40,80,119,120,150,500,1000)
RATE_BRANCHES = ("M50_Global","M50_Gate","M50_Scale","M50_Both","M50_Gradual")


def write(name, data):
    dest = p.RESULTS/(name+".csv")
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp = dest.with_suffix(".tmp")
    frame = pd.DataFrame(data)
    frame.to_csv(tmp, index=False, float_format="%.11g",lineterminator="\n")
    tmp.replace(dest)
    print(name,len(frame),flush=True)
    return frame


def trajectory(f, keys, cf):
    prefix = "cf_" if cf else ""
    columns = dict(**keys, cf=cf)
    # Avoid loading the saved networks and per-draw matrices for tabulation.
    for key in f.files:
        if key.startswith("cf_") != cf:
            continue
        k = key[len(prefix):]
        if k.startswith(("trace","init_","draw_","xi","iaf_","config","q0_loc","q0_sd","w_sd","w_eff_sd")):
            continue
        arr = f[key]
        if arr.shape == (len(p.STEPS),):
            columns[k] = arr
        elif arr.ndim==2 and arr.shape[0]==len(p.STEPS) and arr.shape[1] in (2,3):
            for j,v in enumerate(arr.T,1):
                columns[f"{k}_{j}"] = v
    columns["selected"] = [" ".join(map(str,np.flatnonzero(v>.5)+1)) for v in f[prefix+"pip"]]
    if keys["branch"].endswith("_CP"):
        for label in ("","full_","test_"):
            current = f[label+"mu"]
            removed = f["cf_"+label+"mu"]
            columns[label+"same_state_cos"] = [cosine(a,b) for a,b in zip(current,removed)]
    table = pd.DataFrame(columns)
    assert tuple(table.step)==p.STEPS
    for tag in ("","full_","test_"):
        arrays = lambda k: table[tag+k].to_numpy()
        np.testing.assert_allclose(arrays("V"),arrays("V_intercept")+arrays("V_shape"),rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(arrays("R"),arrays("B")+arrays("V"),rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(table.test_signal_r2,table.r2,atol=2e-5,rtol=3e-5)
    return table


def train_stats(f, keys, cfg):
    fields = [str(s) for s in f["trace_columns"]]
    tr = f["trace"]
    assert len(tr)==1000 and np.isfinite(tr).all()
    mat = dict(zip(fields,tr.T))
    expected = np.array([multipliers(cfg["scheme"],i) for i in range(1,1001)])
    np.testing.assert_allclose(tr[:,10:13],expected,rtol=1e-7)
    actual = mat["connected"]
    assert ((actual>=0)&(actual<=32)&(actual==actual.round())).all()
    dead = np.flatnonzero(actual==0)
    windows = []
    for lo, hi in zip(WINDOWS,WINDOWS[1:]):
        row = {k:vals[lo:hi].mean() for k,vals in mat.items()}
        windows.append(dict(**keys,first=lo+1,last=hi,steps=hi-lo,**row,
                            zero_steps=int(np.count_nonzero(actual[lo:hi]==0)),
                            clip_fraction=np.mean(mat["norm"][lo:hi]>5)))
    cost = dict(**keys,replay=cfg["history"] is not None,old_branch=cfg["history"],
                initial=cfg["initial"],scheme=cfg["scheme"],output=cfg["output"],
                first_zero=dead[0]+1 if len(dead) else np.nan,zero_steps=len(dead),
                clipped=(mat["norm"]>5).mean(),grad_norm=mat["norm"].mean(),
                **{k:f[k].item() for k in ("replay_readouts","train_s","diagnostic_s","setup_s","train_elbo_error",
                                            "init_margin_mean","init_pip_mean","init_gate_mean","init_kl")})
    return windows,cost


def collect(partial=False):
    parts, windows, costs = [],[],[]
    for case in p.CASES:
        shape,seed,n = case
        for name in p.BRANCHES:
            path = p.folder(*case)/name/"fit.npz"
            if partial and not path.is_file():
                continue
            with np.load(path,allow_pickle=False) as f:
                cfg = json.loads(str(f["config"]))
                keys = {k:cfg[k] for k in KEY}
                assert (keys["shape"],keys["seed"],keys["n"],keys["branch"])==(*case,name)
                parts.append(trajectory(f,keys,False))
                if cfg["output"]=="CP":
                    parts.append(trajectory(f,keys,True))
                stats,row = train_stats(f,keys,cfg)
                windows.extend(stats)
                costs.append(row)
    frame = pd.concat(parts,ignore_index=True)
    if not partial:
        assert len(costs)==450 and sum(r["replay"] for r in costs)==60
        assert len(frame)==540*len(p.STEPS) and len(windows)==450*(len(WINDOWS)-1)
    write("training",windows)
    write("fits",costs)
    write("trajectory",frame)
    return frame


def references(branch):
    """The same n, shape and seed in every contrast, including the original-output controls."""
    options = ["D"]
    if branch in RATE_BRANCHES:
        options.append("M50")
    if branch in ("M50_Gate","M50_Scale","M50_Both","M50_Gradual"):
        options.append("M50_Global")
    if branch in ("M50_Both","M50_Gradual"):
        options += ["M50_Gate","M50_Scale"]
    if branch=="M50_Gradual":
        options += ["M50_Both","D_Gradual"]
    if branch.endswith(("_Unit","_CP")):
        stem, kind = branch.rsplit("_",1)
        options.append(stem)
        if kind=="CP":
            options.append(stem+"_Unit")
        if stem=="M50_Gradual":
            options.extend(["M50","M50_"+kind])
        if stem=="M50":
            options.append("D_"+kind)
    return [name for name in dict.fromkeys(options) if name!=branch]


def contrasts(frame,metrics):
    index = frame.set_index(KEY)
    rows = []
    for (shape,n,seed,name), row in index.iterrows():
        for ref in references(name):
            compare = (shape,n,seed,ref)
            if compare not in index.index:
                continue
            base = index.loc[compare]
            diff = {"delta_"+k:float(row[k])-float(base[k]) for k in metrics}
            rows.append(dict(shape=shape,n=n,seed=seed,branch=name,reference=ref,**diff))
    return pd.DataFrame(rows)


def summarize(frame,group,metrics,special):
    grp = frame.groupby(group,sort=False)
    summary = grp[metrics].median().add_suffix("_median")
    summary.insert(0,"n_seeds",grp.size())
    points = frame.pivot(index=group,columns="seed",values=special)
    points.columns = [f"{k}_{j}" for k,j in points.columns]
    return summary.join(points).reset_index()


def final_tables(frame, partial=False):
    key = ["shape","n","branch"]
    final = frame.loc[~frame.cf & (frame.step==1000),KEY+SCORE+["R","selected","sse","sst"]].copy()
    scores = SCORE.copy()
    label = ["r2","no_path","n_selected"]
    if not partial:
        proj = pd.read_csv(p.RESULTS/"projection_scores.csv")
        proj = proj.query("study=='recovery' and step==1000 and not cf")
        assert len(proj)==450
        keep = PROJ+["population_r2_cv","population_r2_cv_se","population_r2_se","g_ge3_se","g4_pair_se","remainder_gain_se"]
        final = final.merge(proj[KEY+keep],on=KEY,how="left",validate="1:1")
        assert len(final)==450 and np.isfinite(final[["population_r2","r2","mse"]]).all().all()
        scores.extend(PROJ)
        label.append("population_r2")
    write("final", final)
    write("summary",summarize(final,key,scores,label))
    diff = write("paired", contrasts(final,scores))
    write("paired_summary",summarize(diff,key+["reference"],["delta_"+k for k in scores],
                                     ["delta_"+k for k in label]))
    f = frame[frame.branch.str.endswith("_CP")]
    common = KEY+["step"]
    metrics = ["r2","mse","B","V_intercept","V_shape","S","corr_signal","cos_40","full_B",
               "full_V_intercept","full_V_shape","full_S","full_corr_signal","full_cos_40",
               "layer_w_sd_3","layer_w_eff_sd_3","b3_sd","ll","kl","elbo","no_path"]
    both = f.loc[~f.cf,common+["t","same_state_cos","full_same_state_cos","test_same_state_cos"]+metrics].merge(f.loc[f.cf,common+metrics],
              on=common,validate="1:1",suffixes=("","_cf"))
    for k in metrics:
        both["delta_"+k] = both[k]-both[k+"_cf"]
        if "cos_40" not in k:
            late = both[both.step>=120]
            np.testing.assert_allclose(late[k],late[k+"_cf"],equal_nan=True,rtol=0,atol=0)
    write("exit",both)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true",help="Available fits only, without projection joins.")
    parser.add_argument("--join",action="store_true",help="Use the complete trajectory CSV to redo final joins.")
    args = parser.parse_args()
    frame = pd.read_csv(p.RESULTS/"trajectory.csv",dtype={"selected":str}) if args.join else collect(args.partial)
    final_tables(frame,args.partial)


if __name__ == "__main__":
    main()
