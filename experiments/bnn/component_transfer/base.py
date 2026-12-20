"""File layout and independent MFVB teachers. No learner accepts a shape label."""
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..fit import ROOT, fingerprint
from ..run import read, save
from ..poly_transfer import basis, design, estimate, common as old, predictors, starts

HERE = Path(__file__).resolve().parent
DATA = ROOT / "data/bnn/component_transfer"
RESULTS = ROOT / "results/bnn/component_transfer"
FIGURES = ROOT / "figures/bnn/component_transfer"
BASE = "3d51a8ab34659803b7fadcb5c49e70dfef22a388"
SHAPES = ("square", "product", "sin_product", "mixed")
DEV = (811, 812, 813)
SIZES = (2000, 100)
DEV_RULE = dict(floor=1e-12, tie=1e-10, teacher=0.80, gap=0.10)
PARAMS = dict(steps=100, batch=256, bases=256, lr=.01, ridge=.001, eta=1.,
              structure=4096, solve=4096, check=2048, validation_draws=500,
              protect=[100, 200], updates=1000, active_fraction=.75)
BOOT = 6394711


def streams(seed):
    return dict(starts.streams(seed), final_solve=seed+3400000,
                validation=seed+3500000, validation_bases=seed+3600000)


def cases(study):
    if study == "development":
        shapes, seeds = SHAPES, DEV
    elif study == "formal":
        from .protocol import verify
        shapes, seeds = design.SHAPES, verify()["seeds"]
    else:
        raise ValueError(study)
    for n in SIZES:
        for seed in seeds:
            for shape in shapes:
                yield study, shape, seed, n


def folder(case):
    study, shape, seed, n = case
    return DATA / study / shape / str(seed) / str(n)


def dataset(case):
    study, shape, seed, n = case
    if case not in cases(study):
        raise ValueError(case)
    path = folder(case) / "data.npz"
    d = design.generate(shape, seed, n)
    d["fold"] = basis.folds(n, seed)
    if not path.exists():
        save(path, **d)
    else:
        archived = read(path)
        for k, v in d.items():
            np.testing.assert_array_equal(archived[k], v)
    return d


@lru_cache(None)
def hashes(*modules):
    return {name: old.digest(HERE / (name + ".py")) for name in ("base",) + modules}


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def estimate_teacher(x, y, folds, seed, dest):
    """Refit only MFVB. Validation responses are used only by the OOF selector."""
    cfg = dict(seed=seed, fingerprint=fingerprint(x, y, folds), runtime=old.runtime(),
               settings=estimate.vem.SETTINGS, path=list(estimate.PATH), tol=estimate.TOL,
               implementation=hashes(), sources=old.sources(predictors.SOURCES),
               selection="5-fold pooled MSE, fold-specific center/SD, intercept, expansion, cold D6")
    path = dest / "teacher.npz"
    def fit():
        t0 = clock()
        torch.cuda.reset_peak_memory_stats()
        terms = basis.indices()
        a = basis.dictionary(x, terms)
        dictionary_s = clock()-t0
        parts = []
        for i in range(5):
            parts.append(old.get(dest / f"fold{i}.npz", dict(cfg, fold=i),
                         lambda: estimate.fit_fold(a, y, terms, seed, i, np.flatnonzero(folds!=i),
                         np.flatnonzero(folds==i), {"P2": estimate.CANDIDATES})))
        start = clock()
        sel = estimate.select(parts, y, "P2")
        cv_s = sum(estimate.times(p, "P2", estimate.CANDIDATES) for p in parts) + clock()-start
        request = estimate.plan(sel["selected"][0])
        full = old.get(dest / "refit.npz", dict(cfg, request=request),
                       lambda: estimate.fit_fold(a, y, terms, seed, 5, np.arange(len(y)),
                                                 np.empty(0,int), {"P2": request}))
        start = clock()
        fitted = estimate.freeze(full, terms, "P2", sel["selected"])
        refit_s = estimate.times(full, "P2", request) + clock()-start
        if len(fitted["beta"]):
            np.testing.assert_allclose(fitted["beta"], fitted["pip"]*fitted["mean_active"],
                                       rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(basis.Teacher.load(fitted)(x),
            full["response"] + ((a - full["mean"])/full["scale"])[:, :len(fitted["beta"])]
            @ fitted["standardized"], atol=1e-10)
        return dict(**fitted, selection=json.dumps(sel), dictionary_s=dictionary_s, cv_s=cv_s,
                    refit_s=refit_s, fit_s=dictionary_s+cv_s+refit_s, elapsed_s=clock()-t0,
                    peak_mb=torch.cuda.max_memory_allocated()/2**20)
    return old.get(path, cfg, fit)


def inputs(case):
    data = dataset(case)
    tr = data["train"]
    x, y = data["X"][tr], data["y"][tr].astype(float)
    record = estimate_teacher(x, y, data["fold"], case[2], folder(case)/"poly")
    return data, x, y, basis.Teacher.load(record), record


if __name__ == "__main__":
    old.setup()
    for case in cases("development"):
        *_, a = inputs(case)
        print(*case, a["candidate"], round(float(a["fit_s"]), 2), flush=True)
