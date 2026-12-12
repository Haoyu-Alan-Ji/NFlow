"""Paired conditional coefficient and inclusion diagnostics for the p>n tuning panel.

R saves the decoded V*ReLU(W-W0), not latent V. For R, a nonzero saved
coefficient identifies a draw with an open gate. Conditional moments below use
the decoded coefficient given an open gate, and require at least 50 such draws.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from Python.metric import _active_pairs
from test.AAAI.camera_ready_hpc.data import file_digest, read_json
from test.AAAI.unified_camera_ready.score import read_reference


ROOT = Path(__file__).resolve().parents[3]
AREA = ROOT / "data/ratflow/unified_revision"
MIN_DRAWS = 50


def inspect(candidate, fixed_epoch):
    coordinates, pairs, supports, missing = [], [], [], []
    for seed in range(400,410):
        run = AREA / f"p_gt_n/runs/{candidate}/seed_{seed}"
        if fixed_epoch is None:
            if not (run/"checkpoint_scores.csv").exists():
                missing.append(seed)
                continue
            scored = pd.read_csv(run / "checkpoint_scores.csv")
            selected = scored.loc[scored.selected]
            if len(selected) != 1:
                missing.append(seed)
                continue
            epoch = int(selected.iloc[0].epoch)
        else:
            epoch = fixed_epoch
        posterior = run / f"epoch_{epoch:04d}/posterior.npz"
        if not posterior.is_file():
            missing.append(seed)
            continue
        case = read_json(AREA / f"inputs/p_gt_n/seed_{seed}/case.json")
        with np.load(ROOT/case["data"]) as z, np.load(posterior) as draw:
            truth = z["beta_true"]
            beta, active = draw["B"], draw["A"].astype(bool)
        reference_path = ROOT/case["reference"]
        if file_digest(reference_path) != case["reference_sha256"]:
            raise ValueError(f"Reference differs for seed {seed}")
        reference = read_reference(reference_path, len(truth))
        if beta.shape != reference.shape or active.shape != beta.shape or np.any(beta[~active] != 0):
            raise ValueError(f"Expected aligned hard coefficient draws at {posterior}")
        r_active = reference != 0.
        fq = active.mean(axis=0)
        rq = r_active.mean(axis=0)
        fit_effect = (np.abs(beta)>.05).mean(axis=0)
        r_effect = (np.abs(reference)>.05).mean(axis=0)
        mask = truth != 0
        keys = dict(candidate=candidate, seed=seed, epoch=epoch)
        supports.append(dict(**keys, fit_support=int((fq>.5).sum()), ref_effect_support=int((r_effect>.5).sum()),
                             fit_TP=int(((fq>.5)&mask).sum()), ref_effect_TP=int(((r_effect>.5)&mask).sum()),
                             fit_FP=int(((fq>.5)&~mask).sum()), ref_effect_FP=int(((r_effect>.5)&~mask).sum()),
                             fit_active_effect_pip=fit_effect[mask].mean(), ref_active_effect_pip=r_effect[mask].mean(),
                             fit_null_effect_pip=fit_effect[~mask].mean(), ref_null_effect_pip=r_effect[~mask].mean()))
        for j in np.flatnonzero(mask):
            fit_b = beta[active[:,j],j].astype(float)
            ref_b = reference[r_active[:,j],j]
            row = dict(**keys, j=int(j)+1, truth=truth[j], fit_gate_PIP=fq[j], ref_nonzero_PIP=rq[j],
                       fit_effect_PIP=fit_effect[j], ref_effect_PIP=r_effect[j], fit_n=len(fit_b), ref_n=len(ref_b))
            if min(len(fit_b),len(ref_b)) >= MIN_DRAWS:
                fm, rm = fit_b.mean(), ref_b.mean()
                fs, rs = fit_b.std(ddof=1), ref_b.std(ddof=1)
                row.update(fit_cond_mean=fm, ref_cond_mean=rm, fit_cond_sd=fs, ref_cond_sd=rs,
                           signed_mean_ref_minus_fit=np.sign(truth[j])*(rm-fm),
                           ref_over_fit_sd=rs/fs if fs else np.nan,
                           ref_over_fit_abs_mean=abs(rm/fm) if abs(fm)>=.05 and np.sign(fm)==np.sign(rm) else np.nan)
            coordinates.append(row)
        for j,k in _active_pairs(truth, 10):
            fv, rv = active[:,j]&active[:,k], r_active[:,j]&r_active[:,k]
            row = dict(**keys, j=int(j)+1,k=int(k)+1, fit_joint_open_n=fv.sum(), ref_joint_open_n=rv.sum())
            if min(fv.sum(),rv.sum()) >= MIN_DRAWS:
                f = beta[fv][:,[j,k]]
                r = reference[rv][:,[j,k]]
                if min(f.std(0).min(),r.std(0).min())>0:
                    fc,rc = np.corrcoef(f.T)[0,1],np.corrcoef(r.T)[0,1]
                    row.update(fit_cond_corr=fc,ref_cond_corr=rc,abs_cond_corr_difference=abs(fc-rc))
            pairs.append(row)
    return [pd.DataFrame(t) for t in (coordinates,pairs,supports)], missing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate")
    p.add_argument("--epoch",type=int)
    p.add_argument("--save",action="store_true")
    args = p.parse_args()
    (c,pairs,s), missing = inspect(args.candidate,args.epoch)
    if missing:
        print(f"Missing trained/selected checkpoints for seeds {missing}")
    if s.empty:
        return
    if args.save:
        if missing or args.epoch:
            raise ValueError("Save the complete selected-checkpoint panel only")
        target = AREA / "p_gt_n/moments" / args.candidate
        target.mkdir(parents=True,exist_ok=True)
        for name, t in [("active_coordinates",c),("active_pairs",pairs),("support",s)]:
            t.to_csv(target / f"{name}.csv", index=False)
    cols = ["signed_mean_ref_minus_fit", "ref_over_fit_abs_mean", "ref_over_fit_sd"]
    print("Matched active coefficients and adequate draws", c[cols].count().to_dict(), "of",len(c))
    dat = c.groupby("seed")[cols].median()
    print("Within-seed medians and median across seeds:")
    print(dat.to_string(float_format="%.3f"))
    print(dat.median().to_dict())
    print("Seeds with smaller fit SD:", int(dat.ref_over_fit_sd.gt(1).sum()), "of",len(dat))
    print("Support and mean coefficient-magnitude PIPs across seeds:")
    print(s.drop(columns=["candidate","epoch","seed"]).mean().to_string(float_format="%.4f"))
    if "abs_cond_corr_difference" in pairs:
        print("Pairs with adequate jointly open draws:",pairs.abs_cond_corr_difference.count(),"of",len(pairs))
        print("Median across seedwise median absolute conditional correlation error:",
              pairs.groupby("seed").abs_cond_corr_difference.median().median())


if __name__ == "__main__":
    main()
