"""Compact tables and paired figures rebuilt solely from final archived draws."""
from collections import OrderedDict
from itertools import product

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .study import (FIVE, BASE, FIG, RESULT, original, load, schedule, cached, shapes)


def row(job):
    name,seed,method=job
    r=load(*job)
    out=dict(name=name,seed=seed,method=method,alpha=shapes.spec(name)["alpha"])
    for k in ("test_r2","train_r2","test_mse","noisy_mse","pred_sd","near_constant","ols_r2",
              "tpr","fdp","n_selected","exact","auprc","n_pairs","L_true","L_pred","L_mae",
              "D_true","D_pred","D_mae","U_true","U_pred","U_mae","outside","train_elbo","elbo_se",
              "dim","n_parameters","peak_bytes","seconds","selection_seconds"):
        if k in r:
            out[k]=r[k]
    if "pip" in r:
        out.update(all_selected=r["n_selected"]==200,none_selected=r["n_selected"]==0)
        for i,(both,joint) in enumerate(zip(r["both"],r["joint"]),1):
            out[f"pair{i}"]=int(both)
            out[f"joint{i}"]=joint
    if "diag_layer" in r:
        for i in (0,1):
            out[f"initial_pre_sd{i+1}"]=r["diag_layer"][0,i,1]
            out[f"initial_post_sd{i+1}"]=r["diag_layer"][0,i,2]
            out[f"initial_zero_or_saturated{i+1}"]=r["diag_layer"][0,i,3]
            out[f"final_zero_or_saturated{i+1}"]=r["diag_layer"][-1,i,3]
    out["no_path"]=r["diag_empty"][-1]
    out["density"]=r.get("path_density",r.get("diag_path_density",[.05 if method=="true_only" else 1])[-1])
    out["ll"]=r["diag_ll"][-1]
    out["kl"]=r["diag_kl"][-1]
    for i in range(3):
        out[f"active{i}"]=r["diag_active"][-1,i]
        out[f"closed{i}"]=r["diag_closed"][-1,i]
        if "diag_gate" in r:
            out[f"gate{i}"],out[f"gate_sq{i}"]=r["diag_gate"][-1,i]
    if "start_info" in r:
        import json
        info=json.loads(r["start_info"])
        if info.get("screen_pairs"):
            support=set(info["screen_columns"])
            true=set(range(10))
            out.update(screen_hits=sum(int(i%2==0 and j==i+1 and j<10) for i,j in info["screen_pairs"]),
                      screen_seconds=info["screen_seconds"],screen_size=len(support),
                      screen_tpr=len(true&support)/10,screen_fdp=len(support-true)/max(1,len(support)),
                      screen_exact=support==true)
    return out


def paired(df, name, left, right, by="method"):
    a=df[df[by]==left].set_index("seed")
    b=df[df[by]==right].set_index("seed")
    indices=a.index.intersection(b.index).sort_values()
    fields=["test_r2","tpr","fdp","exact","no_path","all_selected","D_mae","outside"]
    fields=[k for k in fields if k in df]
    if not len(indices):
        return []
    diff=a.loc[indices,fields].astype(float)-b.loc[indices,fields].astype(float)
    rows=[]
    # Resample each data seed as one block. No independent restart or pair units.
    ix=np.random.default_rng(691322).integers(len(indices),size=(10000,len(indices)))
    for k in fields:
        val=diff[k].to_numpy()
        if np.isnan(val).any():
            continue
        mean=val[ix].mean(1)
        rows.append(dict(name=name,left=left,right=right,metric=k,n=len(val),mean=val.mean(),
                         low=np.quantile(mean,.025),high=np.quantile(mean,.975),
                         minimum=val.min(),maximum=val.max(),**{str(s):v for s,v in zip(indices,val)}))
    return rows


def records(stage):
    if stage=="A":
        levels=(*shapes.CURVE,*shapes.ADDED)
        return list(product(levels,FIVE,("base",)))
    if stage=="B1":
        return list(product(("sine",),FIVE,("base","all_on","true_only","fixed")))
    if stage=="B":
        stages=["B1","B2","B3","geometry","restarts","Bcheck","Bextra"]
        jobs=[*records("B1"), *product(("product_sine","half_turn"),FIVE,("base",))]
        for s in stages:
            jobs.extend(job for job in schedule(s) if cached(*job).exists() and job[-1]!="replay")
        return list(OrderedDict.fromkeys(jobs))
    if stage=="C":
        jobs=list(product(("sine","product_sine"),FIVE,("base",)))
        for s in ("C1","C2","C9","concentration","Cextend"):
            try:
                jobs.extend(job for job in schedule(s) if cached(*job).exists())
            except ValueError:
                continue
        return list(OrderedDict.fromkeys(jobs))
    if stage=="position":
        return [(n,s,m[5:]) for n,s,m in schedule(stage)]+schedule(stage)
    jobs=schedule(stage)
    return list(OrderedDict.fromkeys([(name,seed,"base") for name,seed,_ in jobs]+jobs))


def contrasts(frame,stage):
    rows=[]
    if stage in ("A","confirm"):
        for method,g in frame.groupby("method",sort=False):
            for left,right in (("half_inc","half_turn"),("tanh_inc","tanh_turn"),("steep","tanh_inc"),
                              ("sign","steep"),("sign","tanh_inc"),("linear","sine"),
                              ("quadratic","sine"),("linear","quadratic")):
                rows+=paired(g,method,left,right,by="name")
    for name,g in frame.groupby("name",sort=False):
        for method in g.method.unique():
            if method!="base":
                rows+=paired(g,name,method,"base")
        for left,right in (("fixed_correct","fixed_wrong"),("estimated","wrong"),("estimated","estimated_wrong"),
                           ("estimated","screen_random"),("fixed","true_only"),("true_only","all_on"),
                           ("z3","tau3"),("k2","tau3"),("k12","tau3"),("z19","z3"),
                           ("layer_estimated","layer"),("layer3","z3"),("layer3","layer"),
                           ("fixed_tanh","fixed_correct"),("fixed_wide","fixed_correct"),
                           ("fixed_partial","fixed_correct"),("fixed_matched","fixed_correct"),
                           ("screen_fixed","estimated"),("perm_estimated","estimated"),
                           ("perm_screen_fixed","screen_fixed")):
            rows+=paired(g,name,left,right)
    return pd.DataFrame(rows)


def dotplot(ax,df,levels,metric,title,category="method",join=False):
    indexed=df.pivot(index="seed",columns=category,values=metric).reindex(columns=levels)
    x=np.arange(len(levels))
    for off,(seed,y) in zip(np.linspace(-.16,.16,len(indexed)),indexed.iterrows()):
        ax.plot(x+off,y.astype(float),ls="-" if join else "none",marker="o",lw=.7,ms=4,
                color="#438BB4",alpha=.6)
    ax.scatter(x,indexed.astype(float).mean(),s=38,c="#A33D1B",zorder=3,marker="D")
    ax.set_xticks(x,levels,rotation=33,ha="right",fontsize=8)
    ax.set_title(title,fontsize=10,loc="left")
    ax.grid(axis="y",color="#DEE4EB")
    ax.set_axisbelow(True)
    ax.spines[["right","top"]].set_visible(False)


def plot(df,stage):
    if stage=="confirm":
        from .holdplot import plot as hold
        return hold(df)
    if stage=="B":
        from .bplot import main
        return main()
    if stage=="C":
        from .cplot import plot as plot_c
        return plot_c(df)
    if stage=="A":
        levels=list(shapes.ADDED)
        fig=Figure(figsize=(12,7),layout="constrained")
        axes=fig.subplots(2,2)
        for ax,k,title in zip(axes.flat,["test_r2","D_mae","exact","no_path"],
                ["Test signal R²","Absolute error in D, averaged over five pairs",
                 "Exactly ten true inputs, no extras (0 or 1)","No complete path / 500 draws"]):
            dotplot(ax,df,levels,k,title,"name",True)
        fig.suptitle("Unknown support  ·  Blue lines link the same seed, diamonds average five seeds",fontsize=13)
    elif stage=="D":
        names=list(df.name.unique())
        fig=Figure(figsize=(13,3.8*len(names)),layout="constrained")
        axes=fig.subplots(len(names),3,squeeze=False)
        for subaxes,name in zip(axes,names):
            g=df[df.name==name]
            levels=list(g.method.unique())
            for ax,k,title in zip(subaxes,("test_r2","fdp","no_path"),
                        ("Test signal R²","False discoveries / selected inputs","No complete path / 500 draws")):
                dotplot(ax,g,levels,k,f"{name}   ·   {title}",join=stage=="confirm")
        fig.suptitle("Each point is a data seed, diamonds are means. Fixed masks have no selection score.",fontsize=13)
    else:
        return
    fig.savefig(FIG/f"{stage}.png",dpi=160)


def summarize(stage):
    RESULT.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True,parents=True)
    frame=pd.DataFrame([row(job) for job in records(stage)])
    diff=contrasts(frame,stage)
    frame.to_csv(RESULT/f"{stage}.csv",index=False,float_format="%.9g")
    if len(diff):
        diff.to_csv(RESULT/f"{stage}_paired.csv",index=False,float_format="%.9g")
    plot(frame,stage)
    print(frame.groupby(["name","method"],sort=False)[["test_r2","tpr","fdp","exact","D_mae","no_path"]]
          .mean().round(4).to_string())
