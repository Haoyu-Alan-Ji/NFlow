"""Summaries by total Legendre degree and size of support.

Reported integration errors are delete-one-scramble jackknife SEs, holding
the joint network draws fixed. Coefficient squares use distinct-scramble
products, so no positive plug-in bias is added to the high-order energies.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import projection_math as pm


@lru_cache(None)
def partitions(study, shape, seed):
    from .projection import terms
    _, alpha, c = terms("A1" if study == "A1" else "A2", shape, seed)
    alpha = np.vstack([np.zeros((1, alpha.shape[1]), dtype=alpha.dtype), alpha])
    d, k = alpha.sum(1), np.count_nonzero(alpha, axis=1)
    order_masks = {}
    for i in range(1, pm.MAX_DEGREE+1):
        for j in np.unique(k[d == i]):
            order_masks[i, int(j)] = np.where((d == i) & (k == j))[0]
    groups = dict(constant_gain=d == 0, covered_gain=d > 0, g_main=k == 1, g_pair=k == 2,
                  g_ge3=d >= 3, g4_pair=(d == 4) & (k == 2),
                  **{f"g{i}": d == i for i in range(1, pm.MAX_DEGREE+1)})
    reported = {}
    for i in np.flatnonzero((np.abs(c) > 1e-11) | (d == 0)):
        term = " ".join(f"x{j+1}^{alpha[i,j]}" for j in np.flatnonzero(alpha[i])) or "1"
        reported[i] = dict(term=term, d=d[i], k=k[i], c=c[i])
    return order_masks, groups, reported


@lru_cache(None)
def _sobol_inputs(p):
    return np.stack([pm.sobol(p, r) for r in range(pm.SCRAMBLES)])


@lru_cache(None)
def truth_squares(study, shape, seed):
    """Same quadrature as the raw loss. Does not reevaluate any posterior."""
    data = pm.design.generate("A1" if study == "A1" else "A2", shape, seed)
    p = data["X"].shape[1]
    x = _sobol_inputs(p).reshape(-1, p)
    y = pm.target(shape, data["groups"], x).reshape(pm.SCRAMBLES, -1)
    return np.square(y).mean(1)


def summarize(job, a, mse):
    # Rows 1..r leave out one entire scramble at a time. Boundary and
    # uncovered scores are recomputed within each replicate before forming SE.
    r = len(a)
    if r != pm.SCRAMBLES or a.shape[1] != len(job.c):
        raise ValueError(f"Wrong coefficient dimensions for {job.path}")
    masks, groups, reported = partitions(job.study, job.shape, job.seed)
    gains = np.stack([pm.statistics(a, job.c)] +
                     [pm.statistics(np.delete(a, i, axis=0), job.c) for i in range(r)])
    loss = np.r_[mse.mean(), (mse.sum()-mse)/(r-1)]
    score = {"population_mse": loss, "population_r2": 1-loss/pm.VAR}
    # Sensitivity check only. Remove the error of integrating f* squared,
    # whose population expectation is known. Keep the primary decomposition
    # on the direct 1-MSE/F scale.
    f2 = truth_squares(job.study, job.shape, job.seed)
    control = np.r_[f2.mean(), (f2.sum()-f2)/(r-1)] - (pm.VAR+job.c[0]**2)
    score["population_r2_cv"] = score["population_r2"]+control/pm.VAR
    score.update({key: gains[:, mask].sum(1) for key, mask in groups.items()})
    score["remainder_gain"] = score["population_r2"]-score["constant_gain"]-score["covered_gain"]
    np.testing.assert_allclose(score["covered_gain"], sum(score[f"g{i}"] for i in range(1, 11)),
                               rtol=1e-11, atol=1e-13)
    result = dict(**job.keys, n_terms=len(job.alpha), scrambles=r, points_each=2**pm.POWER[job.width],
                  t=(job.step-40)/80 if job.branch == "M50_CP" and not job.cf and job.step<120 else 1.)
    for key, value in score.items():
        result[key] = value[0]
        result[key+"_se"] = pm.standard_error(value[1:])
    by_degree = []
    for (d, k), ix in masks.items():
        values = gains[:, ix].sum(1)
        by_degree.append(dict(**job.keys, d=d, k=k, n_terms=len(ix),
                              delta=np.square(job.c[ix]).sum()/pm.VAR,
                              gain=values[0], gain_se=pm.standard_error(values[1:])))
    coefs = []
    average, error = a.mean(0), a.std(0, ddof=1)/np.sqrt(r)
    for j, term in reported.items():
        coefs.append(dict(**job.keys, **term, a=average[j], a_se=error[j],
                          a_minus_c=average[j]-job.c[j], gain=gains[0, j],
                          gain_se=pm.standard_error(gains[1:, j])))
    return result, by_degree, coefs


def collect(records, partial=False):
    scores, degree, coefficients, seen = [], [], [], set()
    elapsed = 0.
    for job, _ in records:
        with np.load(job.path) as d:
            job.validate(d)
            np.testing.assert_array_equal(job.alpha, d["alpha"])
            np.testing.assert_allclose(job.c, d["truth"], rtol=0, atol=1e-13)
            result, by, rows = summarize(job, d["a"], d["loss"])
            if job.path not in seen:
                elapsed += d["seconds"].item()
                seen.add(job.path)
        scores.append(result)
        degree.extend(by)
        coefficients.extend(rows)
    frame = pd.DataFrame(scores)
    if not partial:
        assert len(seen) == 993 and len(frame) == 1008
        current = frame.query("study == 'recovery'")
        assert len(current.query("step == 1000")) == 450
        assert len(current.query("cf")) == 60
        assert not current.duplicated(["shape", "seed", "n", "branch", "cf", "step"]).any()
        pm.write_frame("scores", frame)
        pm.write_frame("degree", pd.DataFrame(degree))
        pm.write_frame("coefficients", pd.DataFrame(coefficients))
    print(f"{len(seen)} unique readouts in {elapsed:.2f} seconds, excluding I/O")
    print(frame[["population_r2_se", "population_r2_cv_se", "covered_gain_se", "g_ge3_se", "g4_pair_se",
                 "remainder_gain_se"]].quantile([.5,.95,1]).to_string())
    return frame
