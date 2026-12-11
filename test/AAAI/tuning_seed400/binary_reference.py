"""Compare reference and fitted inclusion probabilities on the seed-400 binary data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from binary_fit import PREFLIGHT, WITHDRAWN, OUT


def summarize(setting):
    src = WITHDRAWN if setting == "logistic" else PREFLIGHT
    with np.load(src/"config/data"/f"{setting}.npz") as z:
        data = dict(z)
    p = data["X"].shape[1]
    target = (data["beta_true"] != 0 if setting == "logistic"
              else np.arange(p) < int(data["noise_start"]))
    ref_key = ("logistic_baseline" if setting == "logistic"
               else "logistic_gse32448_tumor_genes40_noise30")
    rd = src/"ess/_mcmc_original_R"/ref_key/"seed_400"
    ref = pd.read_csv(rd/"mcmc_beta_draws.csv.gz").drop(columns="draw_id").to_numpy()
    ref_pip = (np.abs(ref)>.05).mean(axis=0)
    chain_pips = []
    idx = np.concatenate([data["val"], data["test"]])
    x = data["X"][idx].astype(float)
    mh_prob = np.zeros(len(idx))
    for i in range(1,9):
        chain = np.load(src/"mcmc"/setting/f"chain_{i}.npy", mmap_mode="r")[10000:]
        assert chain.shape == (40000,2*p+1)
        counts = np.zeros(p, dtype=np.int64)
        for chunk in np.array_split(chain,10):
            active = chunk[:,p:2*p] > chunk[:,2*p:]
            counts += active.sum(axis=0)
            mh_prob += expit(x @ (chunk[:,:p]*active).T).sum(axis=1)/(8*len(chain))
        chain_pips.append(counts/len(chain))
    hard_pip = np.mean(chain_pips,axis=0)
    rows = []

    def add(name, pip, probability, beta=None):
        losses = -np.log(np.where(data["y"][idx]==1, probability, 1-probability))
        val, test = np.split(losses,[len(data["val"])])
        rows.append(dict(name=name, selected_target=(pip[target]>.5).sum(),
                         selected_null=(pip[~target]>.5).sum(), expected_size=pip.sum(),
                         PIP_RMSE_to_hard_MH=np.sqrt(np.mean((pip-hard_pip)**2)),
                         PIP_RMSE_to_ReLU_ESS=np.sqrt(np.mean((pip-ref_pip)**2)),
                         median_target_beta_sd=(np.median(np.std(beta[:,target],axis=0)) if beta is not None else np.nan),
                         val_nll=val.mean(),test_nll=test.mean()))

    add("ReLU_ESS",ref_pip,expit(x@ref.T).mean(axis=1), ref)
    add("hard_MH",hard_pip,mh_prob)
    rows[-1].update(chain_min_expected_size=np.sum(chain_pips,axis=1).min(),
                    chain_max_expected_size=np.sum(chain_pips,axis=1).max())
    draws = [(f"archived_{m}", src/"vi"/setting/f"{m}_5000.npz") for m in ("rat","mfvb")]
    draws += [(f.parent.name,f) for f in sorted((OUT/setting).glob("*/posterior.npz")) if (f.parent/"fit.json").is_file()]
    for name,path in draws:
        with np.load(path) as q:
            beta = np.asarray(q["B"],dtype=float)
            add(name,q["pip"],expit(x@beta.T).mean(axis=1),beta)
    out = OUT/setting/"reference_diagnostics.csv"
    pd.DataFrame(rows).to_csv(out.with_suffix(".partial.csv"),index=False,float_format="%.10g")
    out.with_suffix(".partial.csv").replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=("logistic","gse32448"))
    args = parser.parse_args()
    with threadpool_limits(1):
        summarize(args.setting)
