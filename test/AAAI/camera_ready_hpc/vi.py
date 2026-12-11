"""Fit one frozen camera-ready configuration from its precomputed data and split."""
import argparse
import copy
import hashlib
import inspect
import json
import math
import os
import platform
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "AAAI27_rebuttal_verified"
ARCHIVE_SHA = "31fb5f3056c439b3b3e1e2246636fb0bb4fa69d0"
DRAWS = 5000


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Timing:
    def __init__(self):
        self.wall = {}
        self.cpu = {}

    @contextmanager
    def measure(self, phase):
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            yield
        finally:
            self.wall[phase] = self.wall.get(phase, 0.) + time.perf_counter() - wall
            self.cpu[phase] = self.cpu.get(phase, 0.) + time.process_time() - cpu


class SelectedState(dict):
    """Keep the winning state under the archived trainer's rounded ordering."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.rank = cfg, None

    def __setitem__(self, index, value):
        m = value["meta"]
        score, loss = np.round([m["checkpoint_score"], m["loss"]], self.cfg.history_round_digits)
        if not np.isfinite([score, loss]).all():
            raise FloatingPointError("Nonfinite checkpoint rank")
        rank = (m["epoch"] < self.cfg.recovery_min_epoch, score, loss, m["epoch"], index)
        if self.rank is None or rank < self.rank:
            self.clear()
            super().__setitem__(index, value)
            self.rank = rank


def edit_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError(f"Archived fit instrumentation does not match {before!r}")
    return source.replace(before, after)


def guarded_function(original, edits, context):
    source = inspect.getsource(original)
    for old, new in edits:
        source = edit_once(source, old, new)
    namespace = {**original.__globals__, **context}
    exec(compile(source, str(inspect.getsourcefile(original)), "exec"), namespace)
    return namespace[original.__name__]


@torch.no_grad()
def transfer(model, parameters, support_only):
    """Seed-400 threshold mapping; retain default slab for the GSE gate transfer."""
    with np.load(parameters, allow_pickle=False) as z:
        prob = z["pip"].clip(1e-6, 1-1e-6)
        mean, sd = z["mean_active"], z["sd_active"]
    if not np.isfinite([prob, mean, sd]).all() or np.any(sd <= 0):
        raise ValueError("Invalid same-fit MFVB parameters")
    p = len(prob)
    threshold_sd = .25
    margin_sd = math.hypot(1., threshold_sd)
    threshold = -margin_sd * ndtri(prob.mean())
    if not support_only:
        model.q0.loc[:p].copy_(torch.from_numpy(mean))
        model.q0.raw_log_scale[:p].copy_(torch.from_numpy(np.log(np.sqrt(prob * sd**2 + (1-prob)))))
    model.q0.loc[p:].copy_(torch.from_numpy(np.r_[threshold + margin_sd * ndtri(prob), threshold]))
    model.q0.raw_log_scale[p:].copy_(torch.from_numpy(np.log(np.r_[np.ones(p), threshold_sd])))


def stagewise(data, task, template, donor, timing):
    from Python import framework as fw
    from Python.config import StagewiseAnnealConfig
    from Python.model import build_flow_vi

    row, seed = task["row"], task["seed"]
    arch = template.get("model_config") or template["config"]["model_config"]
    sched = template.get("schedule") or template["config"]["schedule_config"]
    config = StagewiseAnnealConfig(**{**sched, "diag_R_final": DRAWS})
    depth, temperature = int(row["K"]), float(row["temperature"])
    if not (depth == arch["K_flow"] and depth == arch["K_q"] + arch["K_g"]
            and config.tau_start == config.tau_end == temperature
            and config.base_lr == float(row["learning rate"])
            and config.stage_lr_decay == float(row["lr_stage_decay"])
            and config.min_lr_scale == float(row["lr_floor_fraction"])):
        raise ValueError("Frozen matrix disagrees with its fitted schedule")
    fixed = template.get("stage_lengths", template.get("fixed_stage_epochs"))
    if bool(fixed) != row["training budget"].startswith("Fixed"):
        raise ValueError("Frozen matrix stage-length mode mismatch")
    if fixed and (sum(fixed) != int(re.search(r"= (\d+);",row["training budget"])[1])
                  or len(fixed) != config.n_anneal_stages+1 or fixed[0] != config.warmup_epochs):
        raise ValueError("Fixed stage lengths disagree with the frozen budget")
    if not fixed:
        budget = re.fullmatch(r"Warmup (\d+) \+ (\d+)×(\d+)–(\d+) adaptive; ELBO (\d+)", row["training budget"])
        actual = (config.warmup_epochs, config.n_anneal_stages, config.min_stage_epochs,
                  config.max_stage_epochs, config.num_samples)
        if not budget or tuple(map(int, budget.groups())) != actual:
            raise ValueError("Adaptive stage limits disagree with the frozen budget")
    if not (arch["coupling_type"] == {"rat":"semantic", "odd_even":"affine",
                                      "thinner":"semantic_affine_control"}[task["method"]]
            and arch["hidden_units"] == 64 and arch["num_hidden_layers"] == 2
            and arch["conditioner_type"] == "mlp" and arch["scale_clip"] == 2.
            and config.num_samples == 64 and config.eval_every == 25 and config.recovery_min_epoch == 100):
        raise ValueError("Unexpected archived architecture or checkpoint protocol")

    fw.set_all_seeds(seed)
    tr, va = data["train"], data["val"]
    def tensor(key, indices):
        return torch.as_tensor(np.ascontiguousarray(data[key][indices]), dtype=torch.float32)
    family, sigma2 = str(data["family"]), float(data["sigma2"])
    model = build_flow_vi(X=tensor("X",tr), y=tensor("y",tr), sigma2=sigma2,
                          tau=temperature, family=family, **{k:arch[k] for k in
                          ("K_q","K_g","coupling_type","conditioner_type","hidden_units",
                           "num_hidden_layers","scale_clip","affine_layers_per_step","beta_mode")})
    if donor is not None:
        transfer(model, donor / "mfvb.parameters.npz", task["setting"]=="gse32448")
    # Instrument the archived optimizer without introducing any extra evaluations
    # or random draws. Preserve all eligible checkpoint records and the winning weights.
    raw_steps = []
    edits = [("    checkpoints = {}", "    checkpoints = SelectedState(cfg)"),
             ("            needs_eval =", "            raw_steps.append((global_epoch, stage_index, tau_now, stage_lr, loss_val, grad_norm))\n            needs_eval ="),
             ("            rec = evaluate_checkpoint(", "            clock_before = time.perf_counter(), time.process_time()\n            rec = evaluate_checkpoint("),
             ("            ckpt_id += 1", "            add_eval_time(clock_before)\n            ckpt_id += 1")]
    if fixed:
        edits.append(("if not is_warmup and stage_can_advance(stage_records, epoch_in_stage, cfg):",
                      "if not is_warmup and epoch_in_stage == fixed_lengths[stage_index]:"))
    def add_eval_time(t):
        timing.wall["checkpoint_evaluation"] = timing.wall.get("checkpoint_evaluation", 0.) + time.perf_counter()-t[0]
        timing.cpu["checkpoint_evaluation"] = timing.cpu.get("checkpoint_evaluation", 0.) + time.process_time()-t[1]
    def select(*args, **kwargs):
        with timing.measure("checkpoint_ranking"):
            return fw.select_checkpoint_from_history(*args, **kwargs)
    train = guarded_function(fw.train_flow_stagewise, edits, dict(
        SelectedState=SelectedState, raw_steps=raw_steps, fixed_lengths=fixed,
        add_eval_time=add_eval_time, select_checkpoint_from_history=select))
    result = train(model=model,X_val=tensor("X",va),y_val=tensor("y",va),family=family,
                   sigma2=sigma2,cfg=config,device=torch.device("cpu"))
    selected = result["selected_ckpt_id"]
    checkpoint = result["checkpoints"][selected]
    with timing.measure("checkpoint_weight_restore"):
        fw.load_model_state(model,checkpoint["state"],device=torch.device("cpu"))
        model.generative_model.set_tau(checkpoint["meta"]["tau"])
    def draw():
        torch.manual_seed(seed+130000)
        samples = fw.sample_posterior_latents(model,DRAWS)
        b,a=samples["beta_hard"].numpy(),samples["active"].numpy().astype(bool)
        return b,a,a.mean(0)
    metrics=dict(model_config=arch, schedule=asdict(config), fixed_stage_epochs=fixed,
                 training_epochs=len(raw_steps), initialization_seed=seed, training_seed=seed,
                 selected_epoch=int(checkpoint["meta"]["epoch"]), selected_checkpoint=int(selected),
                 selected_temperature=float(checkpoint["meta"]["tau"]))
    trace=pd.DataFrame(raw_steps,columns=["epoch","stage","temperature","lr","negative_elbo","gradient_norm"])
    return draw, metrics, trace, result["history_df"], checkpoint["state"], None


def binary_flow(data, task, template, timing):
    from Python.model import build_flow_vi

    seed, row = task["seed"], task["row"]
    depth, epochs, draws = int(row["K"]), int(template["epochs"]), int(template["elbo_samples"])
    if (template["K"] != depth or template["learning_rate"] != float(row["learning rate"]) or
            row["temperature"] != "0.7 through 100; geometric to 0.1 at 500; hold 0.1" or
            not row["checkpoint rule"].startswith("Minimum validation posterior-predictive NLL") or
            template["initialization"] != "sparse" or str(epochs) not in row["training budget"]):
        raise ValueError("Binary fit and frozen matrix do not agree")
    tr, va = data["train"], data["val"]
    x,y = (torch.tensor(data[k][tr], dtype=torch.float32) for k in ("X","y"))
    xv,yv = (torch.tensor(data[k][va], dtype=torch.float64) for k in ("X","y"))
    torch.manual_seed(seed)
    model=build_flow_vi(X=x, y=y, sigma2=1., tau=.7, family="logistic", beta_mode="sigmoid",
                        K_q=depth//2, K_g=depth-depth//2, coupling_type=template["coupling"],
                        conditioner_type=template["conditioner"],hidden_units=template["width"],
                        num_hidden_layers=template["hidden_layers"],scale_clip=template["scale_clip"])
    with torch.no_grad():
        model.q0.loc.zero_()
        model.q0.raw_log_scale.zero_()
        model.q0.raw_log_scale[-1] = math.log(template["initial_threshold_sd"])
        model.q0.loc[-1] = -math.hypot(1.,template["initial_threshold_sd"]) * ndtri(1/math.sqrt(x.shape[1]))
    optimizer=torch.optim.Adam(model.parameters(),lr=float(row["learning rate"]))
    torch.manual_seed(seed+240000)
    def temperature(epoch):
        return .1 if epoch>=500 else .7*(.1/.7)**max(0.,(epoch-100)/400.)
    @torch.no_grad()
    def readout():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+130000)
            z,_=model.sample_posterior(DRAWS)
            decoded=model.generative_model.decode(z)
        return decoded["beta_hard"],decoded["active"].bool()
    trajectory, history, best = [], [], None
    for epoch in range(epochs+1):
        tau=temperature(epoch)
        model.generative_model.set_tau(tau)
        if epoch:
            optimizer.zero_grad(set_to_none=True)
            loss=model.neg_elbo(draws)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite binary ELBO at {epoch}")
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(), template["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            trajectory.append((epoch,tau,float(row["learning rate"]),loss.item(),norm.item()))
        if epoch%50:
            continue
        with timing.measure("checkpoint_evaluation"):
            b,a=readout()
            signed=(2*yv[:,None]-1)*(xv@b.double().T)
            nll=-torch.sigmoid(signed).mean(1).log().mean().item()
            if not math.isfinite(nll):
                raise FloatingPointError(f"Nonfinite binary validation NLL at {epoch}")
            pip=a.float().mean(0)
            history.append((epoch,tau,nll,float(pip.sum()),int((pip>.5).sum())))
        with timing.measure("checkpoint_ranking"):
            if epoch and (best is None or nll<best[0]):
                best=(nll,epoch,copy.deepcopy(model.state_dict()))
    with timing.measure("checkpoint_weight_restore"):
        model.load_state_dict(best[2])
        model.generative_model.set_tau(temperature(best[1]))
    def draw():
        b,a=readout()
        b,a=b.numpy(),a.numpy()
        return b,a,a.mean(0)
    meta=dict(training_epochs=epochs, initialization_seed=seed,training_seed=seed+240000,
              selected_epoch=best[1],selected_checkpoint=best[1]//50,selected_temperature=temperature(best[1]),
              validation_nll=best[0],validation_draws=DRAWS,validation_seed=seed+130000,
              optimizer_betas=template["optimizer_betas"],elbo_samples=draws,gradient_clip=template["gradient_clip"])
    return (draw,meta,pd.DataFrame(trajectory,columns=["epoch","temperature","lr","negative_elbo","gradient_norm"]),
            pd.DataFrame(history,columns=["epoch","temperature","validation_nll","expected_size","count_above_half"]),
            best[2],None)


def mean_field(data, task, template, timing):
    from rebuttal27 import mfvb
    row, seed=task["row"],task["seed"]
    family=str(data["family"])
    steps=int(template.get("epochs_requested",template.get("epochs")))
    lr=float(row["learning rate"])
    if steps!=int(re.match(r"(\d+) Adam",row["training budget"])[1]) or lr!=template["learning_rate"]:
        raise ValueError("MFVB fit and frozen matrix disagree")
    tr=data["train"]
    inputs=dict(X=data["X"][tr],y=data["y"][tr],sigma2=float(data["sigma2"]),epochs=steps,
                lr=lr,seed=seed,draws=0,slab_var=1.)
    history,record={},[]
    best_epoch=None
    def remember_best(epoch):
        nonlocal best_epoch
        best_epoch=epoch
    if family=="gaussian":
        # Read the existing per-step bound before the original optimizer update.
        edits=[("            obj.backward()","            record.append(float(obj.detach()))\n            obj.backward()")]
        fn=guarded_function(mfvb._fit_mfvb_vem,edits,dict(record=record))
        fit=fn(**inputs,slab_mode="em",restarts=1)
        best_epoch=len(record)
    else:
        # Preserve the historical comparison of the pre-update bound and save
        # the *post-update* parameters, including the earliest-tie behavior.
        before="        if loss < best:"
        edits=[(before,"        record.append(loss)\n        ck_start = time.perf_counter(), time.process_time()\n"+before+
                        "\n            remember_best(epoch+1)"),
               ("        if print_every and", "        register_ranking(ck_start)\n        if print_every and")]
        def register_ranking(t):
            timing.wall["checkpoint_ranking"]=timing.wall.get("checkpoint_ranking",0.)+time.perf_counter()-t[0]
            timing.cpu["checkpoint_ranking"]=timing.cpu.get("checkpoint_ranking",0.)+time.process_time()-t[1]
        fn=guarded_function(mfvb._fit_mfvb_adam,edits,dict(record=record,remember_best=remember_best,
                                                            register_ranking=register_ranking))
        fit=fn(**inputs,family=family)
    parameters={k:fit[k] for k in ("pip","mean_active","sd_active")}
    def draw():
        rng=np.random.default_rng(seed+130000)
        pip=parameters["pip"]
        a=rng.random((DRAWS,len(pip)))<pip
        b=(a*rng.normal(parameters["mean_active"],parameters["sd_active"],size=a.shape)).astype(np.float32)
        return b,a,a.mean(0) if task["setting"]=="logistic_raw_scale" else pip
    history.update(selected_epoch=best_epoch,training_epochs=len(record),training_seed=seed,
                   initial_slab_prior_variance=1.,final_slab_prior_variance=fit["slab_prior_var"],
                   negative_bound=fit["neg_elbo_bound"],em_iterations=fit.get("em_iterations",0))
    trajectory=pd.DataFrame({"epoch":np.arange(1,len(record)+1),"negative_bound":record})
    return draw,history,trajectory,None,None,parameters


def fdp_cutoff(pip):
    levels,counts=np.unique(pip[pip>0],return_counts=True)
    levels,counts=levels[::-1],counts[::-1]
    feasible=np.flatnonzero(np.cumsum((1-levels)*counts)/np.cumsum(counts)<=.20+1e-12)
    if not len(feasible):
        return 1.
    i=feasible[-1]
    return float((levels[i]+(levels[i+1] if i+1<len(levels) else 0.))/2)


def run(args):
    if not (ARCHIVE/"rebuttal27/mfvb.py").is_file() or not (ARCHIVE/"Python/framework.py").is_file():
        raise FileNotFoundError(f"Missing archived implementation from {ARCHIVE_SHA}: {ARCHIVE}")
    sys.path.insert(0,str(ARCHIVE))
    from Python import framework as fw
    from rebuttal27 import mfvb
    for module in (fw,mfvb):
        if not Path(module.__file__).resolve().is_relative_to(ARCHIVE):
            raise ImportError(f"Wrong source snapshot: {module.__file__}")
    task=load_json(args.task)
    setting,method,seed,row=task["setting"],task["method"],int(task["seed"]),task["row"]
    if (row["setting_id"],row["method_id"])!=(setting,method):
        raise ValueError("Matrix row does not match task identity")
    template_path=ROOT/row["fit_config_source"]
    template=load_json(template_path)
    if not ARCHIVE_SHA.startswith(template["source_revision"]) or template["draws"]!=DRAWS:
        raise ValueError("Unexpected fitted source revision or draw budget")
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    files=("fit.json","posterior.npz","selected.pt","trajectory.csv","checkpoints.csv","mfvb.parameters.npz")
    if any((out/name).exists() for name in files):
        raise FileExistsError(f"Scientific outputs exist under {out}; retain them and use a new attempt directory.")
    timing=Timing()
    with timing.measure("data_load"):
        with np.load(args.data,allow_pickle=False) as z:
            data=dict(z)
        input_hash=digest(args.data)
    if data["X"].shape!=(int(row["n"]),int(row["p"])):
        raise ValueError("Data dimensions do not match the frozen matrix")
    design=load_json(args.data.with_name("data.json"))
    if (design["setting"],design["seed"],design["split_seed"],design["data_sha256"])!=(setting,seed,12345,input_hash):
        raise ValueError("Input data or split differs from this task")
    needs_donor=(method=="rat" and setting in ("p_gt_n","gse32448"))
    if needs_donor!=(args.donor is not None):
        raise ValueError("This frozen initialization requires exactly its own same-seed donor")
    if needs_donor:
        donor=load_json(args.donor/"fit.json")
        if (donor["method"],donor["setting"],donor["seed"],donor["data_sha256"])!=("mfvb",setting,seed,input_hash):
            raise ValueError("MFVB donor belongs to a different setting, data or seed")
    threads=int(template["threads"])
    if int(os.environ.get("SLURM_CPUS_PER_TASK",threads))<threads:
        raise RuntimeError("Too few allocated CPUs for this fit")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    with threadpool_limits(threads):
        with timing.measure("fitting_including_checkpoint"):
            if method=="mfvb":
                fitted=mean_field(data,task,template,timing)
            elif setting=="logistic_raw_scale" and method=="rat":
                fitted=binary_flow(data,task,template,timing)
            else:
                fitted=stagewise(data,task,template,args.donor,timing)
        draw,meta,trajectory,checkpoints,state,params=fitted
        with timing.measure("posterior_generation_5000"):
            b,a,pip=draw()
    if (b.shape!=a.shape or b.shape!=(DRAWS,data["X"].shape[1]) or not np.isfinite(b).all()
            or np.any(b[~a]) or not np.all((pip>=0)&(pip<=1))):
        raise ValueError("Nonfinite or invalid posterior")
    with timing.measure("serialization"):
        np.savez_compressed(out/"posterior.npz",B=b,A=a,pip=pip)
        trajectory.to_csv(out/"trajectory.csv",index=False)
        if checkpoints is not None:
            checkpoints.to_csv(out/"checkpoints.csv",index=False)
        if state is not None:
            torch.save(state,out/"selected.pt")
        if params is not None:
            np.savez_compressed(out/"mfvb.parameters.npz",**params)
    cutoff=fdp_cutoff(pip) if setting=="logistic_raw_scale" else .5
    for values in (timing.wall,timing.cpu):
        values["training_excluding_checkpoint"]=values["fitting_including_checkpoint"]-sum(
            values.get(k,0.) for k in ("checkpoint_evaluation","checkpoint_ranking","checkpoint_weight_restore"))
        for phase in ("checkpoint_evaluation","checkpoint_ranking","checkpoint_weight_restore","refitting"):
            values.setdefault(phase,None)
    selection=[timing.wall[k] for k in ("checkpoint_evaluation","checkpoint_ranking") if timing.wall[k] is not None]
    meta.update(setting=setting,method=method,seed=seed,split_seed=12345,draws=DRAWS,posterior_seed=seed+130000,
                data_sha256=input_hash,source_revision=ARCHIVE_SHA,frozen_matrix_row=row,
                source_fit_sha256=digest(template_path),threads=threads,device="cpu",torch_version=str(torch.__version__),
                python_version=platform.python_version(),family=str(data["family"]),
                checkpoint_rule=row["checkpoint rule"],selection_cutoff=cutoff,selection_rule=row["gate / decoder"],
                phase_seconds=timing.wall,phase_cpu_seconds=timing.cpu,fit_seconds=timing.wall["fitting_including_checkpoint"],
                generation_seconds=timing.wall["posterior_generation_5000"],
                checkpoint_selection_seconds=sum(selection) if selection else None,
                checkpoint_replay_seconds=timing.wall["checkpoint_weight_restore"],
                serialization_seconds=timing.wall["serialization"],donor_path=str(args.donor) if needs_donor else None,
                donor_parameters_sha256=digest(args.donor/"mfvb.parameters.npz") if needs_donor else None)
    # Write fit.json last. A missing marker leaves partial attempts distinguishable.
    tmp=out/"fit.partial.json"
    tmp.write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(out/"fit.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("task","out","data"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--donor",type=Path)
    run(parser.parse_args())
