"""Run one fixed binary RAT candidate using the archived binary flow trainer and a same-seed MFVB fit."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit, ndtri
import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@torch.no_grad()
def initialize(model, donor, cfg, seed, out):
    with np.load(donor/"mfvb.parameters.npz", allow_pickle=False) as z:
        q, m, s = [z[k] for k in ("pip","mean_active","sd_active")]
    p=len(q)
    q0=expit(cfg["a"]*logit(q.clip(1e-6,1-1e-6))+cfg["b"]).clip(1e-6,1-1e-6)
    threshold_sd=cfg["threshold_sd"]
    margin=math.hypot(1.,threshold_sd)
    t=-margin*ndtri(q0.mean())
    loc=np.r_[cfg["m"]*m,t+margin*ndtri(q0),t]
    sd=np.r_[cfg["s"]*s,np.ones(p),threshold_sd]
    model.q0.loc.copy_(model.q0.loc.new_tensor(loc))
    model.q0.raw_log_scale.copy_(model.q0.raw_log_scale.new_tensor(np.log(sd)))
    np.savez_compressed(out/"initialization.npz",donor_pip=q,target_pip=q0,loc=loc,log_sd=np.log(sd))


def main(args):
    snapshot=args.snapshot.resolve()
    sys.path.insert(0,str(snapshot))
    from test.AAAI.camera_ready_hpc import vi
    task=read(args.task)
    cfg=read(args.config)
    donor=read(args.donor/"fit.json")
    seed=int(task["seed"])
    if not (400<=seed<=409 and task["setting"]=="logistic_raw_scale" and task["method"]=="rat"):
        raise ValueError("Unexpected setting, seed or method")
    if (donor["setting"],donor["seed"],donor["method"],donor["data_sha256"]) != (task["setting"],seed,"mfvb",digest(args.data)):
        raise ValueError("MFVB does not match the data, setting and seed")
    if not (cfg["K"]>=2 and cfg["epochs"]>=cfg["min_epoch"]>=cfg["spacing"] and
            cfg["epochs"]%cfg["spacing"]==0 and cfg["lr"]>0 and cfg["s"]>0 and cfg["a"]>0):
        raise ValueError("Invalid binary flow configuration")
    with np.load(args.donor/"mfvb.parameters.npz") as par, np.load(args.donor/"posterior.npz") as post:
        rng=np.random.default_rng(seed+130000)
        active=rng.random(post["B"].shape)<par["pip"]
        beta=(active*rng.normal(par["mean_active"],par["sd_active"],size=active.shape)).astype(np.float32)
        np.testing.assert_array_equal(post["B"],beta)
        np.testing.assert_array_equal(post["A"],active)
        np.testing.assert_array_equal(post["pip"],active.mean(0))
    tau0,tau1=cfg["T_start"],cfg["T_end"]
    def tau(epoch):
        if tau0==tau1: return tau1
        f=np.clip((epoch-cfg["warmup"])/(cfg["anneal_end"]-cfg["warmup"]),0.,1.)
        return tau0*(tau1/tau0)**f
    row=task["row"].copy()
    row.update(K=str(cfg["K"]),temperature=f"{tau0} to {tau1}",
               initialization=f"same-seed MFVB conditional logit scale {cfg['a']}, shift {cfg['b']}; slab mu x{cfg['m']}, SD x{cfg['s']}")
    row["learning rate"]=str(cfg["lr"])
    row["training budget"]=f"{cfg['epochs']} fixed; {cfg['elbo']} ELBO draws/step"
    row["checkpoint rule"]=f"Minimum validation posterior-predictive NLL, eligible from {cfg['min_epoch']}, every {cfg['spacing']} epochs"
    args.out.mkdir(parents=True,exist_ok=True)
    actual_task=args.out/"task.json"
    actual_task.write_text(json.dumps(dict(task,row=row,final_config=cfg),indent=2)+"\n")
    # Reuse original sampling, posterior NLL, clipping, hard decoding, timing and checkpoint restore.
    # Only substitute the configured fields of the original template, donor and schedule.
    edits=[
      ('depth, epochs, draws = int(row["K"]), int(template["epochs"]), int(template["elbo_samples"])',
       'depth, epochs, draws = int(row["K"]), cfg["epochs"], cfg["elbo"]'),
      ('template["K"] != depth or template["learning_rate"] != float(row["learning rate"])',
       'cfg["K"] != depth or cfg["lr"] != float(row["learning rate"])'),
      ('row["temperature"] != "0.7 through 100; geometric to 0.1 at 500; hold 0.1"',
       'row["temperature"] != str(cfg["T_start"])+" to "+str(cfg["T_end"])'),
      ('sigma2=1., tau=.7,','sigma2=1., tau=cfg["T_start"],'),
      ('    optimizer=torch.optim.Adam','    initialize(model, donor_path, cfg, seed, fit_dir)\n    optimizer=torch.optim.Adam'),
      ('return .1 if epoch>=500 else .7*(.1/.7)**max(0.,(epoch-100)/400.)','return tau_fn(epoch)'),
      ('if epoch%50:', 'if epoch%cfg["spacing"]:'),
      ('if epoch and (best is None','if epoch>=cfg["min_epoch"] and (best is None'),
      ('selected_checkpoint=best[1]//50','selected_checkpoint=best[1]//cfg["spacing"]')]
    vi.binary_flow=vi.guarded_function(vi.binary_flow,edits,dict(cfg=cfg,initialize=initialize,
                              donor_path=args.donor,fit_dir=args.out,tau_fn=tau))
    run=vi.guarded_function(vi.run,[
         ('setting in ("p_gt_n","gse32448")','setting=="logistic_raw_scale"'),
         ('threads=int(template["threads"])','threads=1'),
         ('meta.update(setting=setting,method=method','meta.update(final_config=cfg, candidate=cfg["id"], setting=setting,method=method')],dict(cfg=cfg))
    args.task=actual_task
    run(args)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("snapshot","task","data","donor","config","out"):
        p.add_argument("--"+key,type=Path,required=True)
    main(p.parse_args())
