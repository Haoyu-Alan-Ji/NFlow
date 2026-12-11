"""Measure final-draw variability with the fitted models and the R reference held fixed."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from seed400_paths import PREFLIGHT, ROOT

sys.path.insert(0, str(PREFLIGHT / "config"))
from vi_fit import archive_source

METHODS = {"baseline": ("rat","mfvb"), "weak_signal": ("rat","mfvb","odd_even"),
           "low_snr": ("rat","mfvb","thinner")}


def main(setting, variant, fit_root):
    from Python.model import build_flow_vi
    from Python.metric import kde_skl_1d, kde_skl_2d, _active_pairs
    from Python.framework import sample_posterior_latents
    data = PREFLIGHT / "config/data" / f"{setting}.npz"
    with np.load(data) as pack:
        x, y = (torch.from_numpy(pack[k][pack["train"]]).float() for k in ("X","y"))
        truth, sigma2 = pack["beta_true"], float(pack["sigma2"])
    refs = pd.read_csv(PREFLIGHT/"ess/references.csv").set_index("setting")
    ref = pd.read_csv(PREFLIGHT/refs.at[setting,"path"]/"mcmc_beta_draws.csv.gz").drop(columns="draw_id").to_numpy()
    original = pd.read_csv(PREFLIGHT/"results/posterior_5000/scores.csv").set_index(["setting","method"])
    pairs = _active_pairs(truth,10)
    vi = PREFLIGHT/"vi"/setting
    rows = []
    for method in (("rat",) if variant else METHODS[setting]):
        candidate = fit_root/setting/variant if variant else None
        if method == "mfvb":
            with np.load(vi/"mfvb.parameters.npz") as pack:
                q = dict(pack)
        else:
            if candidate:
                meta = json.loads((candidate/"fit.json").read_text())
                cfg, temp, state = meta["model_config"], meta["selected_temperature"], candidate/"weights.pt"
            else:
                cfg = json.loads((vi/f"{method}.json").read_text())["config"]["model_config"]
                temp, state = .1, vi/f"{method}.pt"
            model = build_flow_vi(x,y,sigma2,temp,"gaussian",K_q=cfg["K_q"],K_g=cfg["K_g"],
                                  coupling_type=cfg["coupling_type"],hidden_units=64,num_hidden_layers=2)
            model.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
        for seed in range(130400,130405):
            if seed == 130400:
                with np.load(candidate/"posterior.npz" if candidate else vi/f"{method}_5000.npz") as pack:
                    beta = pack["B"]
            elif method == "mfvb":
                rng = np.random.default_rng(seed)
                active = rng.random((5000,len(truth))) < q["pip"]
                beta = (active*rng.normal(q["mean_active"],q["sd_active"],size=active.shape)).astype(np.float32)
            else:
                torch.manual_seed(seed)
                with torch.no_grad():
                    beta = sample_posterior_latents(model,5000)["beta_hard"].numpy()
            marg = []
            for j in np.flatnonzero(truth):
                try:
                    marg.append(kde_skl_1d(beta[:,j],ref[:,j]))
                except (ValueError,np.linalg.LinAlgError):
                    marg.append(np.nan)
            joint = []
            for j,k in pairs:
                try:
                    joint.append(kde_skl_2d(beta[:,[j,k]],ref[:,[j,k]]))
                except (ValueError,np.linalg.LinAlgError):
                    joint.append(np.nan)
            row = dict(setting=setting,method=method,draw_seed=seed,draws=len(beta),
                       marginal_SKL=np.nanmedian(marg),pairwise_SKL=np.nanmedian(joint),
                       marginal_valid=np.isfinite(marg).sum(),pair_valid=np.isfinite(joint).sum())
            if seed == 130400:
                for key in ("marginal_SKL","pairwise_SKL"):
                    expected = pd.read_csv(candidate/"score.csv").at[0,key] if candidate else original.at[(setting,method),key]
                    np.testing.assert_allclose(row[key],expected,rtol=1e-7)
            rows.append(row)
    parent = fit_root/setting
    out = (parent/variant if variant else parent)/"resampling.csv"
    pd.DataFrame(rows).to_csv(out,index=False,float_format="%.10g")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting",choices=METHODS)
    parser.add_argument("--variant")
    parser.add_argument("--fit-root",type=Path,default=ROOT/"data/ratflow/tuning_seed400")
    args=parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as code, threadpool_limits(1):
        archive_source(code)
        main(args.setting,args.variant,args.fit_root)
