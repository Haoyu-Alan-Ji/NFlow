"""Regenerate tidy paired, function, cost and transfer tables from the local archives."""
import argparse
from collections import defaultdict
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from . import common as c, design, estimate as est, evaluate, paired, predictors, run
from ..recovery.projection_predict import decoder

KEYS = ["study","shape","n","seed"]
ORDER = ["P1","P2","P3","N0","N2","N6","N1","N3","N4","N5","N7","N8","N9","T2","T6"]


def publish(name, data):
    frame = data if isinstance(data,pd.DataFrame) else pd.DataFrame(data)
    target = c.RESULTS/(name+".csv")
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp = target.with_suffix(".tmp")
    frame.to_csv(tmp,index=False,lineterminator="\n",float_format="%.10g")
    tmp.replace(target)
    print(name,len(frame),flush=True)
    return frame


def selection(fit, key):
    sel = json.loads(str(fit["selection"]))
    k = key["method"]
    for candidate, scores in sel["scores"].items():
        for i, value in enumerate(scores):
            yield dict(**key,candidate=candidate,degree=6 if candidate=="joint" else int(candidate),
                       rho=est.RHO[i] if k=="P1" and candidate!="0" else np.nan,
                       selected=sel["selected"]==[candidate,i],path=sel["path"]==[candidate,i],
                       joint=sel["joint"]==[candidate,i],pooled_mse=value,
                       **{f"mse_{j+1}":5*row[i]/key["n"] for j,row in enumerate(sel["fold_sse"][candidate])})


def coefficients(fit, key):
    t,b = fit["terms"],fit["beta"]
    frame = pd.DataFrame(np.vstack(([-1,0,-1,0],t)),columns=["j","r","k","s"])
    for k,v in reversed(list(key.items())):
        frame.insert(0,k,v)
    frame["beta"] = np.r_[fit["intercept"],b]
    for k in ("pip","mean_active","sd_active"):
        if k in fit:
            frame[k] = np.r_[np.nan,fit[k]]
    return frame


def exact_work(dst):
    # The expensive fold, degree and full-data estimators were shared across
    # all requests for a given condition. Count each actual call only once.
    out = []
    for i in range(6):
        with np.load(dst/"poly"/(f"fold{i}.npz" if i<5 else "full.npz")) as archive:
            out.append({k:float(archive[k]) for k in archive.files if k.endswith("_s")})
    return out


def incremental(fit, method, work, charged):
    """Each shared operation goes to its first user in P1, P2, P3 order."""
    if method=="truth":
        return 0.
    k = method.split("_")[0]
    keys = ("P2","P3") if k=="P3" else (k,)
    total = float(fit["post_s"])
    if not charged:
        total += float(fit["dictionary_s"])
    for i,p in enumerate(work):
        stages = est.CANDIDATES if i<5 else est.plan(str(fit["candidate"]))
        operations = ["standardize_s"]+[v+s+"_s" for v in keys for s in stages if s!="0"]
        for op in operations:
            if op=="P1joint_s" and "P16_s" in p:
                op="P16_s"
            if (i,op) not in charged:
                total+=p[op]
                charged.add((i,op))
    return total


def poly_cost(fit, method, work, charged):
    out = {k:float(fit[k]) for k in ("fit_s","cv_s","refit_s","dictionary_s","actual_s")}
    out.update(candidate=str(fit["candidate"]),degree=int(fit["degree"]),
               rho=float(fit.get("rho",np.nan)),constant=not np.any(fit["beta"]))
    k, _, v = method.partition("_")
    if v:
        # Standalone path omits the cold D6 competitor. Fixed sixth-degree
        # P2/P3 require no CV; P1 still needs fold-local penalty selection.
        if v=="joint":
            out["cv_s"] = sum(est.times(p,k,["joint"]) for p in work[:-1]) if k=="P1" else 0.
        else:
            out["cv_s"] = sum(est.times(p,k,est.CANDIDATES[:-1]) for p in work[:-1])
        out["fit_s"] = out["dictionary_s"]+out["cv_s"]+out["refit_s"]
    out["actual_s"] = incremental(fit,method,work,charged)
    return out


@torch.no_grad()
def check_transfer(case, data, a, result, method, initial, device):
    # Post hoc only, on the very same independent points used before training.
    x = a["check_x"]
    target = design.values(design.components(data),x).sum(1)
    y = a["check_y"]
    def summarize(mu, key):
        return {key+"_teacher_mse":float(np.mean((mu-y)**2)),
                key+"_check_r2":float(1.-np.mean((target-mu)**2)/2.25)}
    start = perf_counter()
    xi = torch.as_tensor(result["xi"],device=device)
    dec = decoder(20,device)
    mu = np.concatenate([dec(block,xi).double().mean(0).cpu().numpy()
                         for block in torch.as_tensor(x,device=device).split(512)])
    out = dict(nodes=int(a["nodes"]), check_rows=len(x), check_s=float(a["check_s"]),
               teacher_check_r2=1.-np.mean((target-y)**2)/2.25,
               final_check_s=perf_counter()-start,**summarize(mu,"final"))
    for key in ("B0","B1","B2","B3"):
        if key in a:
            out.update(summarize(a[key+"_pred"],key))
            out[key+"_draw_mse"] = float(a[key+"_draw_mse"])
            np.testing.assert_allclose(out[key+"_teacher_mse"],a[key+"_mse"],atol=1.e-10)
    return out


def neural(fit, case, method, data, cached, device, rows, key):
    out = {k:float(fit[k]) for k in ("pre_s","init_s","setup_s","cp_s","natural_s","train_s",
           "diagnostic_s","readout_s","fit_s","budget_s","difference_s","extra_s","resume_s",
           "incremental_s") if k in fit}
    out.update(steps=int(fit["steps"]),actual_s=float(fit.get("incremental_s",fit["train_s"])))
    if method.startswith("T"):
        return out
    source,b,mode = run.comparisons(case)[method]
    out.update(teacher=source,initial=b or "B0",mode=mode,start_fallback=int(fit["start_fallback"]),
               guide_fallback=int(fit["guide_fallback"]))
    if b:
        a = cached[source]
        out.update(structure_s=float(a["structure_s"]) if b!="B2" else 0.,
                   function_s=float(a[b+"_s"]) if b!="B1" else 0.,init_setup_s=float(a["setup_s"]))
        detail = check_transfer(case,data,a,fit,method,b,device)
        rows["transfer"].append(dict(**key,source=source,initial=b,mode=mode,**detail))
        out.update(transfer_mse=detail[b+"_teacher_mse"],last_teacher_mse=detail["final_teacher_mse"],
                   initial_check_r2=detail[b+"_check_r2"],final_check_r2=detail["final_check_r2"])
        if mode=="natural":
            out["actual_s"] += out["init_s"] if b=="B3" or case[0]=="formal" else out["function_s"]
    for j,step in enumerate(fit["step"]):
        rows["trajectory"].append(dict(**key,step=step,t=fit["t"][j],lam=fit["lam"][j],
                auxiliary=int(fit["auxiliary"][j]),objective=fit["objective"][j],kl=fit["kl"][j],
                loglik_or_aux=fit["ll"][j],path_density=fit["path_density"][j],
                no_path=fit["no_path"][j],input_pip_sum=fit["group_pip"][j,:20].sum()))
    return out

def batch_cost(dst,work,initial,methods,study,case):
    # Unique computation for this condition. Counterfactual standalone costs
    # in costs.csv always include the estimator, even when no extra call ran.
    def stage(p):
        return sum(v for k,v in p.items() if k!="P1joint_s" or "P16_s" not in p)
    out = dict(cv_s=sum(stage(p) for p in work[:5]),refit_s=stage(work[-1]),post_s=0.,
               dictionary_s=float(c.read(dst/"poly"/"dictionary.npz")["dictionary_s"]),
               start_setup_s=0.,structure_s=0.,function_s=0.,start_check_s=0.,
               setup_s=0.,cp_s=0.,natural_s=0.,readout_s=0.,diagnostic_s=0.,
               incremental_s=0.,resume_s=0.,evaluation_s=0.)
    for p in predictors.names(study):
        with np.load(dst/"poly"/(p+".npz")) as f:
            out["post_s"]+=float(f.get("post_s",0.))
    for a in initial.values():
        out["start_setup_s"]+=a["setup_s"]
        out["structure_s"]+=a["structure_s"]
        out["function_s"]+=a.get("B3_s",0.)+a.get("B2_s",0.)
        out["start_check_s"]+=a["check_s"]
    for k in methods:
        with np.load(run.path(case,k)) as f:
            for name in ("setup_s","cp_s","natural_s","readout_s","diagnostic_s","incremental_s"):
                out[name]+=float(f.get(name,0.))
            if k=="T2":
                out["resume_s"]=float(f["resume_s"])
    for p in (dst/"scores").glob("*.npz"):
        with np.load(p) as f:
            out["evaluation_s"]+=float(f["evaluation_s"])
    out["component_sum_s"]=sum(out.values())
    return out


def collect(study, rows, device):
    for case in c.cases(study):
        dst = c.folder(*case)
        data = c.read(dst/"data.npz")
        key = dict(zip(("study","shape","seed","n"),case))
        methods = run.comparisons(case)
        initial = {p.stem:c.read(p) for p in (dst/"starts").glob("*.npz")}
        work = exact_work(dst)
        charged = set()
        for i,item in enumerate(work):
            rows["stage_cost"].append(dict(**key,fold=i,**item))
        if run.timed(case):
            methods.update(T2=None,T6=None)
        rows["batch_costs"].append(dict(**key,**batch_cost(dst,work,initial,methods,study,case)))
        for name in [*predictors.names(study),*methods]:
            info = dict(**key,method=name)
            score = c.read(dst/"scores"/(name+".npz"))
            values,degree,groups,ranks = evaluate.rows(score)
            if name not in methods:
                fit = c.read(dst/"poly"/(name+".npz"))
                costs = poly_cost(fit,name,work,charged)
                if name in ("P1","P2","P3"):
                    rows["selection"].extend(selection(fit,info))
                if "_" not in name:
                    rows["coef_"+name].append(coefficients(fit,info))
            else:
                fit = c.read(run.path(case,name),skip=("early_xi","trace"))
                costs = neural(fit,case,name,data,initial,device,rows,info)
            costs["total_s"] = costs["fit_s"]+costs.get("readout_s",0.)+values["evaluation_s"]
            rows["costs"].append(dict(**info,**costs,evaluation_s=values["evaluation_s"]))
            rows["fits"].append(dict(**info,**values,**costs))
            for label,part in (("degree",degree),("components",groups),("ranking",ranks)):
                rows[label].extend({**info,**record} for record in part)
            for i,loss in enumerate(score["loss"]):
                rows["integration"].append(dict(**info,scramble=i,mse=loss,f2=score["f2"][i]))
        if case[-1]==2000:
            print("collected",case,flush=True)


def summarize(frame):
    measures = ["population_r2","test_r2","population_r2_cv","population_r2_se","population_mse",
                "g_ge3_main","g1_main","g2_main","g2_pair","g4_pair","g6_pair","remainder_gain",
                "fit_s","n_selected","tpr","fdp","ap","pair_tpr","pair_fdp","pair_exact",
                "pair_ap","energy_ap","pair_energy_ap","path_density","h1","h2",
                "initial_check_r2","final_check_r2","transfer_mse","last_teacher_mse"]
    for keys,group in frame.groupby(["study","shape","n","method"],sort=False):
        out = dict(zip(("study","shape","n","method"),keys),count=len(group))
        for k in measures:
            items = group[k].dropna().astype(float)
            if len(items):
                out[k] = items.median()
                if k in ("population_r2","fit_s","tpr","fdp","pair_fdp"):
                    out[k+"_mean"] = items.mean()
        for k in ("all_selected","empty","exact","constant","start_fallback","guide_fallback"):
            out[k] = group[k].astype(float).sum(min_count=1)
        yield out


def oracle_table(frame):
    for study,shape,seed,n in c.cases("oracle"):
        f = frame[(frame["shape"]==shape)&(frame["seed"]==seed)&(frame["n"]==n)]
        for sample,label in (("development","estimated"),("oracle","restricted"),("oracle","truth")):
            block = f[f.study==sample].set_index("method")
            for p in (("truth",) if label=="truth" else ("P2","P3")):
                b,g = (("N2","N5") if p=="P2" else ("N6","N9")) if sample=="development" else (p+"_B3",p+"_C2")
                a = block.loc[b]
                v = block.loc[g]
                yield dict(shape=shape,n=n,seed=seed,source=label,method=p,
                    direct=block.loc[p,"population_r2"],degree=block.loc[p,"degree"],
                    B3_initial_check=a.initial_check_r2,B3_initial_teacher_mse=a.transfer_mse,
                    natural=a.population_r2,C2=v.population_r2,
                    natural_teacher_mse=a.last_teacher_mse,C2_teacher_mse=v.last_teacher_mse,
                    natural_minus_direct=a.population_r2-block.loc[p,"population_r2"],
                    C2_minus_natural=v.population_r2-a.population_r2)


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--development",action="store_true")
    arg.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = arg.parse_args()
    rows = defaultdict(list)
    for study in c.STUDIES[:2] if args.development else c.STUDIES:
        collect(study,rows,args.device)
    for label,items in rows.items():
        if label.startswith("coef_"):
            publish(label,pd.concat(items,ignore_index=True))
        elif label!="fits":
            publish(label,items)
    f = publish("fits",rows["fits"])
    publish("summary",list(summarize(f)))
    points,summary = paired.build(f)
    publish("pairs",points)
    publish("paired_summary",summary)
    publish("oracle",list(oracle_table(f)))
    if not args.development:
        publish("equal_time",f[f.method.isin(["T2","T6"])])
    print("Fits per study",f.groupby("study").size().to_dict())


if __name__=="__main__":
    main()
