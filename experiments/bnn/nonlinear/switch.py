"""Restore the recorded epoch-300 states and intervene only on the decoder."""
import csv
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
import numpy as np

from ..homogeneous import training as ht
from ..run import read, save
from .measure import counterfactual, readout
from .study import FIVE, FOCUS, BASE, RESULT, archive, cached, shapes, load


def frozen(path, data, seed):
    fit=read(path)
    cfg=json.loads(fit["config"])
    model,opt,checks=ht.initialize_fit(data,cfg)
    for k,v in checks.items():
        assert fit[k]==v
    out={}
    for epoch in (0,300):
        if epoch==300:
            trace,_=ht.restore(path.with_name("epoch300.pt"),model,opt,cfg)
            np.testing.assert_array_equal(trace.numpy(),fit["history"][:300])
            assert ht.rng_hash(model.X.device)==fit["warm_rng_hash"]
        before=ht.rng_hash(model.X.device)
        z,q=ht.diagnostic_draws(model,cfg)
        values=counterfactual(model,data,z,q)
        assert ht.rng_hash(model.X.device)==before
        if epoch==300:
            if "switch_pred" in fit:
                for i,b in enumerate(("all_on","normal")):
                    _,_,test=readout(model,data,z,q,b)
                    np.testing.assert_array_equal(test,fit["switch_pred"][i])
            else:
                pos=fit["diag_epoch"]==300
                np.testing.assert_allclose(values["r2"][[0,-1]],fit["diag_r2"][pos],atol=1e-6)
        out.update({f"cf{epoch}_"+k:v for k,v in values.items()})
    if "draws" in fit:
        # Decoder has no trained parameters. xi fully specifies a network.
        z,q=(torch.as_tensor(fit[k],device=model.X.device) for k in ("draws","logq"))
        v=counterfactual(model,data,z,q)
        out.update({"cf2000_"+k:v for k,v in v.items() if k!="kl"})
    return out


def collect():
    torch.use_deterministic_algorithms(True)
    rows=[]
    for name in FOCUS:
        for seed in FIVE:
            path=archive(name,seed) if name!="half_turn" else cached(name,seed,"base")
            dest=BASE/"switch"/name/f"{seed}.npz"
            if dest.exists():
                fit=read(dest)
            else:
                fit=frozen(path,shapes.generate(seed,name),seed)
                save(dest,**fit,source=str(path))
            if name=="sine" and cached(name,seed,"replay").exists():
                fit.update({k:v for k,v in load(name,seed,"replay").items() if k.startswith("cf2000_")})
            for epoch in (0,300,2000):
                prefix=f"cf{epoch}_"
                if prefix+"r2" not in fit:
                    continue
                for i,mode in enumerate(("all_on","input","hidden","normal")):
                    row=dict(name=name,seed=seed,epoch=epoch,mode=mode)
                    for k in ("train_r2","r2","var","empty","draw_var","within_var","path_density"):
                        row[k]=fit[prefix+k][i]
                    for k in ("active","closed","gate","layer"):
                        for j,x in enumerate(fit[prefix+k][i]):
                            if k=="gate":
                                row[f"gate{j}"],row[f"gate2_{j}"]=x
                            elif k=="layer":
                                row[f"pre_sd{j+1}"],row[f"activation_sd{j+1}"],row[f"zero_fraction{j+1}"]=x[1:4]
                            else:
                                row[f"{k}{j}"]=x
                    rows.append(row)
    RESULT.mkdir(exist_ok=True,parents=True)
    with (RESULT/"switch.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(len(rows),"paired frozen evaluations")


if __name__=="__main__":
    collect()
