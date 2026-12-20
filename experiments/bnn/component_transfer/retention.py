"""Post hoc signed alignment on true orders and error on teacher-selected wrong pairs."""
from collections import Counter

import numpy as np
import pandas as pd

from . import base as c, protocol, tables
from ..recovery.projection_math import cross_square


def names(groups):
    return " ".join(f"{j}" if k<0 else f"{j}+{k}" for j,k in sorted(groups))


def retention(case, width, strategy):
    study,shape,seed,n = case
    path = c.folder(case)
    d = c.read(path/"scores/teacher.npz")
    folder = path/f"scores/w{width}"
    start = c.read(folder/"component_hold_start.npz")
    last = c.read(folder/"component_hold.npz")
    j,r,k,s = d["terms6"].T
    truth = d["c6"]
    correct = {tuple(sorted(g)) if len(g)==2 and min(g)>=0 else (g[0],-1) for g in d["groups"]}
    u,v = np.triu_indices(20,1)
    picked = set(zip(u[d["pair_pip"]>.5],v[d["pair_pip"]>.5]))
    wrong = picked - correct
    error_idx = np.array([(a,b) in wrong for a,b in zip(j,k)])
    assert not truth[error_idx].any()
    structure = path/f"w{width}/starts/{strategy}.npz"
    assignments = Counter(map(tuple,c.read(structure)["support"])) if structure.exists() else Counter()
    row = dict(study=study,shape=shape,n=n,seed=seed,width=width,
               true_supports=names(correct),chosen_pairs=names(picked),wrong_pairs=names(wrong),
               true_hinges=sum(assignments[p] for p in correct), hinges=sum(assignments.values()),
               supports=" ".join(f"{names([g])}×{count}" for g,count in sorted(assignments.items())),
               n_wrong_pairs=len(wrong))
    for label, raw in (("teacher",d),("start",start),("final",last)):
        np.testing.assert_array_equal(raw["c6"],truth)
        a = raw["a6"]
        row[label+"_selected_wrong_mse"] = cross_square(a[:,error_idx]).sum()
        row[label+"_true6_mse"] = cross_square(a[:,truth!=0]-truth[truth!=0]).sum()
        if label=="teacher":
            row["teacher_exact_selected_wrong_mse"] = np.square(raw["exact6"][error_idx]).sum()
        # Signed least-squares amplitude along each true order. No hard
        # thresholding or grouping by the fitted network's performance.
        for dgr in (1,2,3,4,5,6):
            order = (r+s==dgr)
            beta = truth[order]
            if np.any(beta):
                row[f"{label}_amplitude{dgr}"] = a.mean(0)[order]@beta/(beta@beta)
    return row


def main():
    cfg=protocol.verify()
    rows=[retention(case,w,cfg["structure"]["choice"]) for study in ("development","formal")
          for case in c.cases(study) for w in cfg["widths"]]
    tables.publish(c.RESULTS,"retention",pd.DataFrame(rows))


if __name__=="__main__":
    main()
