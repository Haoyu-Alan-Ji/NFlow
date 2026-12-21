"""Run all four environments from the component_transfer archive, in place and resumably."""
import json
import time
import traceback

import numpy as np
import torch

from ..component_transfer import network, protocol
from ..component_transfer.base import clock
from ..fit import fingerprint, key, software
from ..poly_transfer import common
from ..run import read, save
from . import base, evaluate, model, training


def settings():
    prior = protocol.verify()
    if list(base.SEEDS) != prior["seeds"]:
        raise RuntimeError("Not paired with 6.2")
    return dict(base=base.BASE, source={p:common.digest(base.HERE/(p+".py"))
                for p in ("base","model","training","packed","evaluate","run")},
                history=key(prior), dgp=prior["dgp"], teacher=prior["teacher"],
                envs=base.ENVS, seeds=base.SEEDS, steps=base.BUDGETS,
                runtime=software("cuda"), auxiliary="support and total degree, all nonzero means",
                gaussian="prior N(0,1); identity slabs; single Gaussian likelihood variance 1",
                scaling="q sd = max(exp(-5),0.1 sqrt(gain/max(1,sum(beta^2)))) gain 2,2,1",
                optimizer="Adam 0.0003 default betas, full batch 32 draws, clip norm 5, fused on augmented",
                iaf="6 original MADEs, 2x128, strips of 16 for augmented, no deleted active connections",
                streams=dict(seed_offsets=prior["streams"], jitter_A=8100000,
                             train_A=8200000, evaluation_A=8300000, common_draws=True),
                evaluation=dict(sobol=5383120, points=16384, scrambles=8, draws=500,
                                population_variance=2.25, gate="V>tau", test_rows=25),
                timing="synchronized cumulative creation + graph + Adam, excluding I/O, diagnostics, "
                       "posterior readout and independent scoring; fit adds required teacher and G")


def freeze():
    cfg = settings()
    path = base.DATA/"protocol.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if key(json.loads(path.read_text(encoding="utf8"))) != key(cfg):
            raise RuntimeError("Changed source or protocol. Preserve the archived run.")
    else:
        with path.open("x", encoding="utf8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False, sort_keys=True)
    print("frozen", key(cfg), flush=True)
    return key(cfg)


def identify(case, width, method):
    _, shape, seed, n = case
    return dict(shape=shape, width=width, seed=seed, n=n, method=method)


def compare_plain(case, width, trace, xi, signature):
    path = base.previous.folder(case)/f"w{width}/bnn/plain.npz"
    with np.load(path) as old:
        np.testing.assert_array_equal(old["trace"][:, :4], trace.numpy())
        np.testing.assert_array_equal(old["xi"], xi.numpy())
        assert str(old["end_rng"]) == signature["rng"]
        assert str(old["order_hash"]) == signature["order"]


def train(case, width, method, x, y, teacher, rec, tag):
    seed = case[2]
    ident = identify(case, width, method)
    dest = base.folder(case)/method
    assisted = method == "assisted"
    energy = float(teacher.beta@teacher.beta) if assisted else 0.
    static = dict(tag=tag, train=fingerprint(x, y), teacher=fingerprint(teacher.terms, teacher.beta),
                  spec=network.settings(seed, width), **ident)
    static["spec"]["train"].update(epochs=2000, warmup=0)
    static["spec"]["layout"]["k"] = len(model.components(teacher).keys) if assisted else 0
    signature = key(static)
    saved = None
    for step in reversed(base.BUDGETS):
        path = dest/f"{step}.pt"
        if path.exists():
            saved = training.load(path)
            if saved["info"]["signature"] != signature or saved["info"]["step"] != step:
                raise RuntimeError(f"Incompatible checkpoint {path}")
            if step == 2000:
                if not (dest/"1000.pt").exists():
                    raise FileNotFoundError("Missing first checkpoint")
                return
            break
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = clock()
    comp = model.components(teacher) if assisted else None
    g = comp.values(x) if assisted else None
    feature_s = clock()-t0 if assisted else 0.
    if assisted:
        np.testing.assert_allclose(g.sum(1)+teacher.intercept, teacher(x), rtol=1e-11, atol=1e-11)
    t0 = clock()
    run = training.Run(x, y, seed, width, g, energy, restore=saved)
    train_s = clock()-t0
    setup_peak = (torch.cuda.max_memory_allocated()-baseline)/2**20
    counts = model.dimensions(run.net)
    meta = dict(static=static, signature=signature)
    sd1, sd3 = model.scales(energy) if counts["k"] else (0., 0.)
    cost = dict(**counts, teacher_s=float(rec["fit_s"]) if assisted else 0.,
                feature_s=feature_s, feature_energy=energy, init_sd_hidden=sd1, init_sd_out=sd3)
    if saved is not None:
        train_s = saved["info"]["cost"]["train_s"]
        cost = saved["info"]["cost"]
        trace = saved["trace"].clone()
        del saved
    else:
        trace = torch.empty(0, 4)
    for step in base.BUDGETS:
        if run.step >= step:
            continue
        torch.cuda.reset_peak_memory_stats()
        before = clock()
        part = run.advance(step-run.step)
        train_s += clock()-before
        peak = (torch.cuda.max_memory_allocated()-baseline)/2**20
        trace = torch.cat((trace, part.cpu()))
        cost.update(train_s=train_s, fit_s=cost["teacher_s"]+cost["feature_s"]+train_s,
                    train_peak_mb=max(setup_peak, cost.get("train_peak_mb", 0.), peak))
        before = clock()
        xi = run.posterior()
        cost.update(readout_s=clock()-before,
                    peak_mb=max((torch.cuda.max_memory_allocated()-baseline)/2**20,
                                cost["train_peak_mb"], cost.get("peak_mb", 0.), float(rec["peak_mb"]) if assisted else 0.))
        sig = run.signature()
        if step == 1000 and not assisted:
            compare_plain(case, width, trace, xi, sig)
        info = dict(**meta, step=step, streams=sig, cost=cost, draws_hash=fingerprint(xi.numpy()))
        training.save(dest/f"{step}.pt", run, info, xi, trace)
        print("fit", *case[1:], width, method, step, round(train_s, 2), counts["k"],
              "peak", round(cost["train_peak_mb"]), flush=True)
        del xi


def score(case, width, method, step, data, teacher, rec, tag):
    ident = identify(case, width, method)
    dest = base.folder(case)
    path = dest/"scores"/f"{method}_{step}.npz"
    if path.exists():
        with np.load(path) as a:
            assert str(a["protocol"]) == tag
        return
    cost = {}
    if method in ("teacher", "component_hold"):
        result = evaluate.reference(case, width, method)
        if method == "teacher":
            cost.update(teacher_s=float(rec["fit_s"]), fit_s=float(rec["fit_s"]),
                        peak_mb=float(rec["peak_mb"]), k=len(model.components(teacher).keys))
    else:
        saved = training.load(dest/method/f"{step}.pt")
        info = saved["info"]
        if info["static"]["tag"] != tag or info["step"] != step:
            raise RuntimeError("Misaligned score and checkpoint")
        xi = saved["draws"].numpy()
        assert fingerprint(xi) == info["draws_hash"]
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        result = evaluate.score(data, teacher, xi, width, case[1], method=="assisted")
        cost = dict(info["cost"], evaluation_s=clock()-start,
                    eval_peak_mb=torch.cuda.max_memory_allocated()/2**20)
        result["draws_hash"] = info["draws_hash"]
        if method=="plain" and step==1000:
            old = evaluate.reference(case, width, method)
            for k in old.keys() & result.keys():
                np.testing.assert_allclose(result[k], old[k], atol=1e-10, rtol=1e-10)
    save(path, protocol=tag, step=step, **ident, **result, **cost)


def main():
    common.setup()
    tag = freeze()
    for case, width in base.cases():
        data, x, y, teacher, rec = base.inputs(case)
        for method, step in (("teacher", 0), ("component_hold", 1000)):
            score(case, width, method, step, data, teacher, rec, tag)
        for method in ("plain", "assisted"):
            try:
                train(case, width, method, x, y, teacher, rec, tag)
                for step in base.BUDGETS:
                    score(case, width, method, step, data, teacher, rec, tag)
            except FloatingPointError as exc:
                path = base.folder(case)/method
                path.mkdir(parents=True, exist_ok=True)
                (path/f"failure_{time.time_ns()}.txt").write_text(traceback.format_exc(), encoding="utf8")
                for step in base.BUDGETS:
                    target = path.parent/"scores"/f"{method}_{step}.npz"
                    if target.exists():
                        continue
                    if (path/f"{step}.pt").exists():
                        try:
                            score(case,width,method,step,data,teacher,rec,tag)
                            continue
                        except FloatingPointError:
                            pass
                    save(target, **identify(case,width,method), step=step, failure=str(exc), protocol=tag)
                print("FAILED",case,method,exc,flush=True)
        print("complete", case, flush=True)


if __name__ == "__main__":
    main()
