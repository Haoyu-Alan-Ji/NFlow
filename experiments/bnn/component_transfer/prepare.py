"""Cache the teacher, its raw components, each structural start and each set of heads."""
import json
from pathlib import Path

import numpy as np
import torch

from . import base as c, prefit, structure
from ..poly_transfer import common as old, formal, run as legacy, starts
from ..fit import fingerprint
from ..run import read


def cache(path, cfg, fn):
    def timed():
        torch.cuda.reset_peak_memory_stats()
        out = fn()
        out["peak_mb"] = torch.cuda.max_memory_allocated()/2**20
        return out
    return old.get(path, cfg, timed)


def context(case, x, y, teacher):
    return dict(case=list(case), data=fingerprint(x,y), runtime=old.runtime(),
                teacher=fingerprint(teacher.terms, teacher.beta, np.asarray(teacher.intercept)),
                streams=c.streams(case[2]), settings=c.PARAMS,
                previous=old.sources(legacy.SOURCES+("formal",)))


def archive(case, teacher, cfg):
    t = c.clock()
    comp = structure.Components(teacher)
    seconds = c.clock()-t
    def raw():
        points, ref = starts.auxiliary(teacher, c.PARAMS["check"], cfg["streams"]["check"])
        y = comp.values(points)
        err = np.max(np.abs(ref-comp.intercept-y.sum(1)))
        np.testing.assert_allclose(ref,comp.intercept+y.sum(1),atol=1e-10,rtol=1e-11)
        return dict(**comp.archive(), check_x=points, check_y=ref, check_components=y,
                    component_s=seconds, reconstruction_error=err)
    detail = old.get(c.folder(case)/"poly/components.npz",
                     dict(cfg, source=c.hashes("structure","prepare")), raw)
    return comp, detail


def warm(case, width, strategy, x, y, comp, cfg, heads):
    if comp.constant:
        return
    root = c.folder(case)/f"w{width}"/"starts"
    config = dict(cfg, width=width, strategy=strategy,
                  sources=c.hashes("structure","prefit","network","prepare"))
    seed = case[2]
    state = cache(root/(strategy+".npz"), config,
                  lambda:prefit.initial(x,y,seed,width,comp,strategy))
    for kind in heads:
        location = state["loc"]
        cache(root/f"{strategy}_{kind}.npz", dict(config, kind=kind, start=fingerprint(location)),
              lambda:prefit.prepare(x,y,seed,width,comp,location,kind=="component"))


def prepare(case, width, chosen=None):
    _, x, y, teacher, _ = c.inputs(case)
    cfg = context(case,x,y,teacher)
    comp, _ = archive(case,teacher,cfg)
    if width == 20:
        cache(c.folder(case)/"w20/starts/old.npz",
              dict(cfg,source=c.hashes("prepare")),lambda:formal.prepare(x,y,case[2],teacher))
    if chosen is None:
        if case[0] != "development" or width != 20:
            raise ValueError("Only the initial development phase compares constructions")
        for strategy in ("algebra","greedy","plain"):
            heads = ("component","total") if strategy=="plain" else ("component",)
            warm(case,width,strategy,x,y,comp,cfg,heads)
    else:
        warm(case,width,chosen,x,y,comp,cfg,("component","total"))


def choose():
    out = []
    for case in c.cases("development"):
        path = c.folder(case)
        if case[-1] != 2000 or not np.any(read(path/"poly/teacher.npz")["beta"]):
            continue
        row = dict(shape=case[1],seed=case[2])
        for k in ("algebra","greedy","plain"):
            rec = read(path/f"w20/starts/{k}_component.npz")
            row[k] = rec["selection_loss"]
            row[k+"_s"] = (read(path/f"w20/starts/{k}.npz")["structure_s"]
                            + rec["prefit_s"] + rec["solve_s"])
        out.append(row)
    avg = {k:float(np.mean([r[k] for r in out])) for k in out[0] if k not in ("shape","seed")}
    key = "_s" if abs(avg["algebra"]-avg["greedy"])<=c.DEV_RULE["tie"] else ""
    choice = min(("algebra","greedy"), key=lambda s:avg[s+key])
    if not np.isfinite(list(avg.values())).all():
        raise ValueError("Bad validation scores")
    return dict(choice=choice, means=avg, data=out)


if __name__=="__main__":
    old.setup()
    for item in c.cases("development"):
        t = c.clock()
        prepare(item,20)
        print(*item,"starts",round(c.clock()-t,2),flush=True)
    result = choose()
    print(result["choice"], result["means"])
