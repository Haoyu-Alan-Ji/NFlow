"""Read the MFVB-mapped RAT posterior before its first optimizer step."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from transfer_rat import DEST, PREFLIGHT, ROOT, archive_source, relative, sha256, transfer


@torch.no_grad()
def generate(setting, stage):
    from Python.framework import build_flow_vi, set_all_seeds

    src = PREFLIGHT / "vi" / setting
    old = json.loads((src/"rat.json").read_text(encoding="utf-8"))
    config = old["config"]["model_config"]
    data_file = PREFLIGHT / "config/data" / f"{setting}.npz"
    set_all_seeds(old["seed"])
    tau = old["config"]["schedule_config"]["tau_start"]
    with np.load(data_file,allow_pickle=False) as data:
        tr = data["train"]
        model = build_flow_vi(X=torch.from_numpy(data["X"][tr]).float(),
                              y=torch.from_numpy(data["y"][tr]).float(),
                              sigma2=float(data["sigma2"]), tau=tau, family=old["family"],
                              **{k:config[k] for k in ("K_q","K_g","coupling_type","conditioner_type",
                                                      "hidden_units","num_hidden_layers","scale_clip",
                                                      "affine_layers_per_step","beta_mode")})
    details = transfer(model, src/"mfvb.parameters.npz", "mfvb_to_rat")
    torch.manual_seed(130400)
    _, mapped_base = model.q0.rsample(5000)
    z, logdet = model.posterior_flow(mapped_base,return_logdet=True)
    assert torch.equal(mapped_base,z) and not torch.count_nonzero(logdet)
    decoded = model.generative_model.decode(z)
    b = decoded["beta_hard"].numpy()
    a = decoded["active"].bool().numpy()
    draws = dict(B=b,A=a,pip=a.mean(0))
    meta = dict(setting=setting,arm="mapped_before_training",method="rat",family=old["family"],
                K=config["K_flow"],tau=tau,epochs=0,seed=old["seed"],split_seed=old["split_seed"],
                draws=5000,draw_seed=130400,threads=torch.get_num_threads(),
                source_revision=old["source_revision"],model_config=config,dataset=relative(data_file),
                dataset_sha256=sha256(data_file),all_draws_identity_flow=True,
                max_absolute_logdet=0.0,max_coordinate_transport=0.0,**details)
    if setting=="p_gt_n":
        k80 = ROOT/"data/ratflow/tuning_seed400/p_gt_n/k80_mfvb_start/posterior.npz"
        with np.load(k80,allow_pickle=False) as prev:
            for name, arr in draws.items():
                np.testing.assert_array_equal(arr,prev[name])
        meta.update(bitwise_equal_to_K80=relative(k80))
    np.savez_compressed(stage/"posterior.npz",**draws)
    (stage/"fit.json").write_text(json.dumps(meta, indent=2,allow_nan=False),encoding="utf-8")


def run(setting):
    from score_fit import evaluate

    dest = DEST/setting/"mapped_before_training"
    if (dest/"fit.json").is_file():
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        # Scoring imports the current Python package. Fit and score in separate
        # processes so the archived model cannot resolve to the current package.
        subprocess.run([sys.executable,__file__,"--generate",setting,tmp],check=True)
        with threadpool_limits(1):
            stats = evaluate(setting,"rat",stage/"posterior.npz")
        pd.DataFrame([dict(arm=dest.name, **stats)]).to_csv(stage/"score.csv", index=False,float_format="%.12g")
        os.rename(stage,dest)
    print(setting,"pairwise",stats["pairwise_SKL"],"marginal",stats["marginal_SKL"],"selected",
          stats["selected_original_or_active"],stats["selected_control_or_null"],flush=True)


if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="--generate":
        with tempfile.TemporaryDirectory() as workspace:
            archive_source(workspace)
            from rebuttal27.runner import set_threads
            set_threads(8)
            generate(sys.argv[2],Path(sys.argv[3]))
    else:
        for setting in ("p_gt_n","gse32448"):
            run(setting)
