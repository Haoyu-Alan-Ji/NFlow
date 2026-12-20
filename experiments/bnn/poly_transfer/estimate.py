"""Paired, fold-local estimation. This module has no access to simulator metadata."""
from time import perf_counter
import json

import numpy as np
from scipy.linalg import eigh

from . import basis, dss, vem

PATH = (1, 2, 3, 4, 6)
CANDIDATES = ("0", "1", "2", "3", "4", "6", "joint")
RHO = np.logspace(-5, 2, 8)
TOL = 1.e-10


def ridge(x, y):
    """Primal or dual eigensystem, all penalties in the MSE convention."""
    primal = x.shape[0] >= x.shape[1]
    gram = x.T @ x if primal else x @ x.T
    eig, u = eigh(gram, overwrite_a=True, check_finite=False)
    z = u.T @ (x.T @ y if primal else y)
    coef = u @ (z[:, None]/(eig.clip(min=0)[:, None]+len(y)*RHO))
    return coef if primal else x.T @ coef


def choose(scores, candidates=CANDIDATES):
    best = min(float(np.min(scores[c])) for c in candidates)
    if not np.isfinite(best):
        raise FloatingPointError("Invalid CV score")
    # Tie: constant, lower degree, then cold sixth before warm sixth.
    for c in ("0", "1", "2", "3", "4", "joint", "6"):
        if c in candidates:
            ids = np.flatnonzero(np.asarray(scores[c]) <= best+TOL*max(1.,abs(best)))
            if len(ids):
                return c, int(ids[-1])  # stronger penalty last


def plan(c):
    return (c,) if c in ("joint", "0") else tuple(str(d) for d in PATH if d <= int(c))


def amount(terms, c):
    degree = 6 if c == "joint" else int(c)
    return int(np.count_nonzero(terms[:,1]+terms[:,3] <= degree))


def polyseed(seed, fold, c):
    return 4_000_000 + seed*100 + fold*10 + CANDIDATES.index(c)


def fit_fold(a, y, terms, seed, fold, train, validate, requests, ridge_on=True):
    """Construct the entire path afresh per split. No validation rows in the state."""
    start = perf_counter()
    center = basis.Center.fit(a[train], y[train])
    x = center.transform(a[train])
    z = y[train]-center.intercept
    valid = center.transform(a[validate])
    out = dict(mean=center.mean, scale=center.scale, response=center.intercept, train=train, valid=validate,
               standardize_s=perf_counter()-start)
    prev2 = prev3 = None
    for c in CANDIDATES:
        run = [key for key, candidates in requests.items() if c in candidates]
        if not run:
            continue
        m = amount(terms, c)
        t, xf, xv = terms[:m], np.ascontiguousarray(x[:, :m]), valid[:, :m]
        if c == "joint":
            prev2 = prev3 = None
        if c == "0":
            for key in run:
                out[key+c+"_oof"] = np.full((len(validate),1),center.intercept)
            continue
        fits = {}
        if "P1" in run and ridge_on:
            before = perf_counter()
            shared = c == "joint" and "P16_b" in out
            b = out["P16_b"] if shared else ridge(xf,z)
            fits["P1"] = b
            out["P1"+c+"_s"] = out["P16_s"] if shared else perf_counter()-before
        if "P2" in run or "P3" in run:
            before = perf_counter()
            if prev2 is not None:
                assert np.array_equal(t[:len(prev2["pip"])], old_terms)
            prev2 = vem.fit(xf,z,prev2)
            old_terms = t.copy()
            fits["P2"] = (prev2["pip"]*prev2["mean_active"])[:,None]
            out["P2"+c+"_s"] = perf_counter()-before
            for k in ("pip","mean_active","sd_active","pi_hat","slab_prior_var","neg_elbo_bound"):
                out["P2"+c+"_"+k] = prev2[k]
        if "P3" in run:
            before = perf_counter()
            prev3 = dss.fit(xf,z,t,polyseed(seed,fold,c),prev3,donor=prev2,return_events=fold==5)
            fits["P3"] = prev3["beta"][:,None]
            out["P3"+c+"_s"] = perf_counter()-before
            out["P3"+c+"_pip"] = prev3["pip"]
            out["P3"+c+"_meta"] = json.dumps(prev3["meta"])
            if fold == 5:
                out["P3"+c+"_events"] = np.packbits(prev3["events"],axis=0)
        for key, b in fits.items():
            start = perf_counter()
            out[key+c+"_oof"] = center.intercept+xv @ b
            out[key+c+"_b"] = b
            out[key+c+"_s"] += perf_counter()-start
            if not np.isfinite(b).all():
                raise FloatingPointError((key,c))
    return out


def select(parts, y, method):
    errors = {}
    for c in CANDIDATES:
        errors[c] = [np.square(part[method+c+"_oof"]-y[part["valid"],None]).sum(axis=0)
                     for part in parts]
    mse = {c:np.sum(v,axis=0)/len(y) for c,v in errors.items()}
    if not all(np.isfinite(v).all() for v in mse.values()):
        raise FloatingPointError("Invalid OOF scores")
    return dict(selected=choose(mse), path=choose(mse,CANDIDATES[:-1]), joint=choose(mse,("joint",)),
                scores={c:v.tolist() for c,v in mse.items()},
                fold_sse={c:np.asarray(v).tolist() for c,v in errors.items()})


def times(part, method, candidates):
    keys = ("P2","P3") if method == "P3" else (method,)
    selected = set(candidates)
    if method == "P1" and "6" in selected:
        # Ridge has no inherited state; CV evaluates identical D6 candidates once.
        selected.discard("joint")
    return float(part["standardize_s"]+sum(part[k+c+"_s"] for c in sorted(selected)
                                          for k in keys if c != "0"))


def freeze(full, terms, method, choice):
    c, ix = choice
    m = amount(terms,c)
    t = terms[:m]
    key = method+c
    center = basis.Center(full["mean"], full["scale"], full["response"])
    b = full[key+"_b"][:,ix] if m else np.empty(0)
    intercept, beta = center.invert(b)
    out = dict(terms=t, intercept=intercept, beta=beta, standardized=b, candidate=c,
               degree=6 if c == "joint" else int(c), rho=RHO[ix] if method=="P1" and m else np.nan)
    if method != "P1":
        pip = full[key+"_pip"] if m else np.empty(0)
        events = None
        if m and method == "P3":
            events = np.unpackbits(full[key+"_events"],axis=0,count=dss.SETTINGS["draws"]).astype(bool)
            np.testing.assert_array_equal(events.mean(0), pip)
        out.update(pip=pip,group_pip=basis.groups(t,pip,events))
        if m and method == "P2":
            out.update(mean_active=full[key+"_mean_active"]/center.scale[:m],
                       sd_active=full[key+"_sd_active"]/center.scale[:m])
    return out
