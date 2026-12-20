"""Execute development before freezing. Training gets only X, y, seed and a location."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import base as c, prepare, evaluate, network, training
from ..fit import fingerprint
from ..poly_transfer import common as old, run as legacy
from ..run import read, save


def methods(case, width):
    result = ["plain"]
    if width == 20:
        result += ["old_mean", "old_cp"]
    result += ["total","total_hold","component","component_hold"]
    if width == 20 and case[0] == "development":
        result += ["m50_total","m50_component","alternate_component"]
    return result


def branch(method, chosen):
    if method in ("plain", "old_mean", "old_cp"):
        return "", ""
    how = chosen
    if method.startswith("m50_"):
        how = "plain"
    elif method.startswith("alternate"):
        how = "algebra" if chosen == "greedy" else "greedy"
    return how, "component" if "component" in method else "total"


def setup_info(teacher, rec):
    return dict(candidate=str(rec["candidate"]), fallback=bool(teacher.constant),
                teacher_s=float(rec["fit_s"]), cv_s=float(rec["cv_s"]),
                refit_s=float(rec["refit_s"]), dictionary_s=float(rec["dictionary_s"]))


def first_score(case, data, teacher, rec, comp, cfg):
    path = c.folder(case)/"scores/teacher.npz"
    info = dict(setup_info(teacher,rec), method="teacher", width=0,
                actual_s=float(rec["fit_s"]), fit_s=float(rec["fit_s"]),
                peak_mb=float(rec["peak_mb"]), K=len(comp.keys))
    def direct():
        return dict(evaluate.score(data, teacher=teacher, formal=case[0]=="formal"),
                    info=json.dumps(info))
    return old.get(path, cfg, direct)


def meta(case, width, method, chosen, teacher, rec, comp, detail):
    path = c.folder(case)/f"w{width}"/"starts"
    how, kind = branch(method,chosen)
    info = dict(setup_info(teacher,rec), method=method, width=width, strategy=how,
                K=len(comp.keys), component_s=0.,structure_s=0.,prefit_s=0.,solve_s=0.)
    if method == "plain":
        for k in ("teacher_s","cv_s","refit_s","dictionary_s"):
            info[k] = 0.
    peak = 0. if method=="plain" else float(rec["peak_mb"])
    loc = None
    if method == "old_mean":
        a = read(path/"old.npz")
        loc = a["B2"]
        info.update(prefit_s=float(a["B2_s"]+a["setup_s"]))
        peak = max(peak,a["peak_mb"])
    if how and not teacher.constant:
        init, a = read(path/f"{how}.npz"), read(path/f"{how}_{kind}.npz")
        np.testing.assert_array_equal(init["loc"], a["initial"])
        info.update(component_s=float(detail["component_s"]),structure_s=init["structure_s"],
                    prefit_s=a["prefit_s"], solve_s=a["solve_s"],
                    prefit_total_mse=a["total_mse"], merge_error=a["merge_error"],
                    prefit_component_mse=a["component_mse"] if kind=="component" else None)
        loc = a["loc"]
        peak = max(peak, init["peak_mb"], a["peak_mb"])
    # One estimator per data set, one construction per width and strategy, one
    # solve per supervision type. Each method also carries its standalone cost.
    actual = 0.
    if method == "old_mean":
        actual = info["prefit_s"]
    if how and not method.endswith("_hold"):
        actual = info["prefit_s"] + info["solve_s"]
        if method in ("total", "m50_total","alternate_component"):
            actual += info["structure_s"]
        if method=="total" and width==20:
            actual += info["component_s"]
    info["peak_mb"] = peak
    return info, loc, actual


def add_cost(info, fit, actual, reused):
    for key in ("phase1_s", "phase2_s", "phase3_s"):
        info[key] = float(fit["phase_s"][int(key[5])-1])
    for key in ("train_s","setup_s","readout_s","diagnostic_s","protected_diff","free_diff"):
        info[key] = float(fit[key])
    for step, delta in zip((1,101,201),fit["release_delta"]):
        info["release"+str(step)] = float(delta)
    info["peak_mb"] = max(info["peak_mb"], float(fit["peak_mb"]))
    info["fit_s"] = sum(info[k+"_s"] for k in
        ("teacher","component","structure","prefit","solve","train","readout"))
    info["actual_s"] = actual + (0. if reused else info["train_s"]+info["readout_s"])
    info["reused"] = reused
    info["protected"] = bool(fit["protect"])


def offline(case, width, fit, detail, data, info, scores, target, cfg, starts):
    def measure(xi):
        return evaluate.score(data,xi=xi,width=width,formal=case[0]=="formal")
    def diagnostics():
        draws = dict(zip(training.STEPS,(*fit["early_xi"],fit["xi"]),strict=True))
        dyn = evaluate.dynamics(detail["check_x"],detail["check_y"],draws,width=width)
        for k in ("no_path","path_density"):
            np.testing.assert_allclose(fit[k],dyn[k],atol=2e-7)
        return dict(measure(fit["xi"]), info=json.dumps(info),
                    **{"dyn_"+k:v for k,v in dyn.items()},
                    objective=fit["objective"], kl=fit["kl"], auxiliary=fit["auxiliary"])
    xi = fit["early_xi"][0]
    sig = fingerprint(xi)
    start_path = scores/(target+"_start.npz")
    start = old.get(start_path,dict(cfg,target=sig),
                    lambda:starts[sig] if sig in starts else measure(xi))
    starts[sig] = start
    old.get(scores/(target+".npz"),dict(cfg,target=fingerprint(fit["xi"]),initial=sig),diagnostics)

def run_case(case, width, chosen):
    start = c.clock()
    prepare.prepare(case,width,chosen)
    data, x, y, teacher, rec = c.inputs(case)
    seed = case[2]
    cfg = prepare.context(case,x,y,teacher)
    comp, detail = prepare.archive(case,teacher,cfg)
    ev = dict(cfg, evaluation=c.hashes("network","evaluate"),
              previous_evaluation=old.sources(legacy.EVALUATION),
              truth=fingerprint(data["X"],data["signal"],data["groups"],data["test"]))
    first_score(case,data,teacher,rec,comp,ev)
    root = c.folder(case)
    dest = root/f"w{width}"/"bnn"
    scores = root/"scores"/f"w{width}"
    starts = {}
    streams = None
    first = {}
    for method in methods(case,width):
        t0 = c.clock()
        info, loc, actual = meta(case,width,method,chosen,teacher,rec,comp,detail)
        reused = teacher.constant and method not in ("plain","old_cp")
        protect = method.endswith("_hold") and not reused
        key = "plain" if reused else method
        fit_cfg = dict(cfg, model=network.settings(seed,width), width=width, method=key,
                       protect=protect, sources=c.hashes("training","network"),
                       start=None if loc is None or reused else fingerprint(loc))
        def train():
            if key=="old_cp":
                return training.fit_cp(x,y,seed,teacher)
            return training.fit(x,y,seed,loc,width,protect)
        fit = old.get(dest/(key+".npz"),fit_cfg,train)
        ids = tuple(str(fit[k]) for k in ("order_hash","eps_hash","start_rng","end_rng"))
        if streams is not None and streams != ids:
            raise ValueError("Unmatched random streams")
        streams = ids
        init = (str(fit["init_hash"]),fingerprint(fit["early_xi"][0]))
        if method.endswith("_hold") and first[method[:-5]] != init:
            raise ValueError("Branches did not start with the same complete state")
        first[method] = init
        add_cost(info,fit,actual,reused)
        offline(case,width,fit,detail,data,info,scores,method,dict(ev,fit=fit_cfg),starts)
        del fit
        print(*case,width,method,round(c.clock()-t0,2),flush=True)
    print("COMPLETE",*case,width,round(c.clock()-start,2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=["development","formal"])
    args = parser.parse_args()
    old.setup()
    if args.study == "development":
        for case in c.cases(args.study):
            prepare.prepare(case,20)
        choice = prepare.choose()
        print("STRUCTURE",choice["choice"],choice["means"],flush=True)
        for case in c.cases(args.study):
            run_case(case,20,choice["choice"])
        from .protocol import width_decision
        trigger = width_decision()
        print("WIDTH",trigger,flush=True)
        if trigger["expand"]:
            for case in c.cases(args.study):
                run_case(case,64,choice["choice"])
    else:
        from .protocol import verify
        settings = verify()
        for case in c.cases(args.study):
            for width in settings["widths"]:
                run_case(case,width,settings["structure"]["choice"])


if __name__=="__main__":
    main()
