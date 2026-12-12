"""Invoke the frozen runner, allowing only the candidate's checkpoint spacing."""
from common import *
from argparse import Namespace
sys.path.insert(0,str(SNAP))
from test.AAAI.camera_ready_hpc import vi
import numpy as np
import torch
from scipy.special import expit, logit, ndtri

def apply_donor(model, parameter_path, task, out):
    from Python import framework as fw
    pdoc=task["donor"]
    if sha(parameter_path)!=pdoc["parameter_sha256"] or sha(pdoc["fit_path"])!=pdoc["fit_sha256"]:
        raise ValueError("MFVB donor changed")
    if (pdoc["setting"],pdoc["seed"],pdoc["method"])!=(task["setting"],task["seed"],"mfvb"):
        raise ValueError("Wrong same-seed donor")
    scheme=task["initialization"]
    strength=task["init_strength"]
    with np.load(parameter_path,allow_pickle=False) as z:
        pip,mean,sd=[z[k] for k in ("pip","mean_active","sd_active")]
    p=len(pip)
    with torch.no_grad():
        old_loc=model.q0.loc.clone()
        old_scale=model.q0.raw_log_scale.clone()
        # Full is the exact historical support-plus-slab mapping. Gate keeps the native slab.
        vi.transfer(model,parameter_path,support_only=(scheme!="full"))
        slope,offset=task.get("gate_logit_slope",1.),task.get("gate_logit_offset",0.)
        target_pip=pip.clip(1e-6,1.-1e-6)
        if (slope,offset)!=(1.,0.):
            target_pip=expit(slope*logit(target_pip)+offset).clip(1e-6,1.-1e-6)
            margin_sd=math.hypot(1.,.25)
            threshold=-margin_sd*ndtri(target_pip.mean())
            loc=np.r_[threshold+margin_sd*ndtri(target_pip),threshold]
            model.q0.loc[p:].copy_(model.q0.loc.new_tensor(loc))
        if scheme in ("conditional","active"):
            idx=np.arange(p) if scheme=="conditional" else np.flatnonzero(pip>.5)
            model.q0.loc[idx]=model.q0.loc.new_tensor(mean[idx])
            model.q0.raw_log_scale[idx]=model.q0.raw_log_scale.new_tensor(np.log(sd[idx]))
        factor=task.get("slab_sd_factor",1.)
        mean_factor=task.get("slab_mean_factor",1.)
        if mean_factor!=1:
            idx=np.flatnonzero(pip>.5) if scheme=="active" else np.arange(p)
            model.q0.loc[idx]*=mean_factor
        if factor!=1:
            idx=np.flatnonzero(pip>.5) if scheme=="active" else np.arange(p)
            model.q0.raw_log_scale[idx]+=math.log(factor)
        if strength!=1:
            model.q0.loc.copy_(torch.lerp(old_loc,model.q0.loc,strength))
            model.q0.raw_log_scale.copy_(torch.lerp(old_scale,model.q0.raw_log_scale,strength))
        flags=[(module,module.training) for module in model.modules()]
        diagnostic_seed=task["seed"]+130000
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(diagnostic_seed)
            initial=fw.sample_posterior_latents(model,5000)["active"].numpy().astype(bool).mean(0)
        for module,training in flags:
            module.training=training
        np.savez_compressed(out/"initial_pip.npz", donor_pip=pip,gate_target_pip=target_pip,initial_pip=initial,
                            q0_loc=model.q0.loc.cpu().numpy(),q0_raw_log_scale=model.q0.raw_log_scale.cpu().numpy())
        write(out/"donor.json",dict(**pdoc,initialization=scheme,init_strength=strength,slab_sd_factor=factor,
              gate_logit_slope=slope,gate_logit_offset=offset,slab_mean_factor=mean_factor,diagnostic_seed=diagnostic_seed,
              diagnostic_draws=5000,initial_support_size=int((initial>.5).sum())))

class LossEMAState(vi.SelectedState):
    """Retain the minimum trailing ELBO weight state; do not mutate trainer history."""
    def __setitem__(self,index,value):
        m=value["meta"]
        ema,loss=np.round([m["loss_ema"],m["loss"]],self.cfg.history_round_digits)
        if not np.isfinite([ema,loss]).all(): raise FloatingPointError("Nonfinite negative ELBO checkpoint")
        rank=(m["epoch"]<self.cfg.recovery_min_epoch,ema,loss,m["epoch"],index)
        if self.rank is None or rank<self.rank:
            self.clear()
            dict.__setitem__(self,index,value)
            self.rank=rank

if __name__=="__main__":
    taskfile,data,out = map(Path,sys.argv[1:])
    candidate=load(taskfile)
    spacing=candidate["checkpoint_spacing"]
    min_epoch=candidate.get("checkpoint_min_epoch",100)
    edits=[('transfer(model, donor / "mfvb.parameters.npz", task["setting"]=="gse32448")',
            'apply_donor(model, donor / "mfvb.parameters.npz", task, diagnostic_dir)')]
    if candidate.get("fixed_endpoint_evaluation")=="each_stage_cap":
        edits.append(('    if fixed:\n        edits.append(',
                      '    if fixed:\n        edits.append(("stage_epoch_cap = cfg.warmup_epochs if is_warmup else cfg.max_stage_epochs","stage_epoch_cap = fixed_lengths[stage_index]"))\n        edits.append('))
    elbo_samples=candidate.get("elbo_samples",64)
    if elbo_samples!=64: edits.append(("config.num_samples == 64","config.num_samples == candidate_elbo_samples"))
    if candidate.get("selection_statistic","checkpoint_score")=="loss_ema":
        vi.SelectedState=LossEMAState
        # The stage-advance and learned-score calculations still see the original records.
        # Choose the winner only after the complete training history is assembled.
        edits.extend([
            ("return fw.select_checkpoint_from_history(*args, **kwargs)",
             'return fw.select_checkpoint_from_history(args[0].assign(checkpoint_score=args[0]["loss_ema"]), **kwargs)'),
            ('    return draw, metrics, trace, result["history_df"], checkpoint["state"], None',
             '    h=result["history_df"].copy()\n    h["learned_checkpoint_score"]=h["checkpoint_score"]\n    h["checkpoint_score"]=h["loss_ema"]\n    metrics["selection_statistic"]="loss_ema"\n    return draw, metrics, trace, h, checkpoint["state"], None')])
    start=candidate.get("temperature_start",float(candidate["row"]["temperature"]))
    end=float(candidate["row"]["temperature"])
    if start!=end:
        if not 0<end<start: raise ValueError("Invalid annealing endpoints")
        edits.extend([("config.tau_start == config.tau_end == temperature", "config.tau_start == candidate_start and config.tau_end == temperature"),
                      ("tau=temperature, family=family","tau=config.tau_start, family=family")])
    if spacing!=25: edits.append(("config.eval_every == 25","config.eval_every == candidate_spacing"))
    if min_epoch!=100: edits.append(("config.recovery_min_epoch == 100","config.recovery_min_epoch == candidate_min_epoch"))
    if edits:
        vi.stagewise=vi.guarded_function(vi.stagewise,edits,dict(candidate_spacing=spacing,candidate_min_epoch=min_epoch,candidate_start=start,
                                            candidate_elbo_samples=elbo_samples,apply_donor=apply_donor,diagnostic_dir=out))
    run=vi.guarded_function(vi.run,[
        ('setting in ("p_gt_n","gse32448")','setting in ("rho025","rho050","rho075") and 400 <= seed <= 409'),
        ('donor=load_json(args.donor/"fit.json")','donor=task["donor"]')],{})
    run(Namespace(task=taskfile,data=data,out=out,donor=Path(candidate["donor"]["parameter_path"]).parent))
