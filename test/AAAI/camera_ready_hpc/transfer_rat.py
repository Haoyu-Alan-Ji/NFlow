"""Seed-400 MFVB-to-RAT transfer under the standard RAT fit's realized schedule."""
import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import ndtri
import torch


from seed400_paths import PREFLIGHT, ROOT, WITHDRAWN_PREFLIGHT

BINARY = WITHDRAWN_PREFLIGHT
DEST = ROOT / "data/ratflow/initialization_transfer_seed400"
sys.path.insert(0, str(PREFLIGHT / "config"))
from vi_fit import SelectedState, archive_source


def relative(path):
    return path.relative_to(ROOT).as_posix()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def transfer(model, source, component):
    """Apply the q0 mapping used by highdim.py, without drawing random numbers."""
    with np.load(source, allow_pickle=False) as fit:
        raw_prob, mean, sd = (fit[k] for k in ("pip", "mean_active", "sd_active"))
    if not (np.isfinite([raw_prob, mean, sd]).all() and (sd > 0).all()
            and ((raw_prob >= 0) & (raw_prob <= 1)).all()):
        raise ValueError(f"Invalid source variational parameters: {source}")
    prob = raw_prob.clip(1e-6, 1-1e-6)
    threshold_sd = .25
    margin_sd = math.hypot(1., threshold_sd)
    threshold = -margin_sd * ndtri(prob.mean())
    slab_sd = np.sqrt(prob * sd**2 + (1-prob))
    p = len(prob)
    if component in ("mfvb_to_rat", "slab_only"):
        model.q0.loc[:p].copy_(torch.from_numpy(mean))
        model.q0.raw_log_scale[:p].copy_(torch.from_numpy(np.log(slab_sd)))
    if component in ("mfvb_to_rat", "support_only"):
        location = np.r_[threshold + margin_sd * ndtri(prob), threshold]
        scale = np.r_[np.ones(p), threshold_sd]
        model.q0.loc[p:].copy_(torch.from_numpy(location))
        model.q0.raw_log_scale[p:].copy_(torch.from_numpy(np.log(scale)))
    return dict(initialization_source=relative(source), initialization_sha256=sha256(source),
                source_PIP_range=[float(raw_prob.min()), float(raw_prob.max())],
                source_PIP_selected=int((raw_prob > .5).sum()), source_PIP_clip_count=int((raw_prob != prob).sum()),
                source_active_mean_range=[float(mean.min()),float(mean.max())],
                source_active_sd_range=[float(sd.min()),float(sd.max())],
                transfer_component=component, mapping="highdim.py mfvb_init", PIP_clip=[1e-6,1-1e-6],
                mapped_threshold_location=float(threshold), mapped_threshold_sd=threshold_sd, mapped_u_sd=1.,
                mapped_slab_variance="PIP * sd_active^2 + (1 - PIP)")


def run(setting, component, *, temperature=None, variant=None):
    from Python import config as cfg, framework as fw
    from Python.utils import make_split
    base = BINARY if setting == "logistic" else PREFLIGHT
    vi = base / "vi" / setting
    data_file = base / "config/data" / (setting + ".npz")
    with np.load(data_file, allow_pickle=False) as z:
        data = dict(z)
    old = json.loads((vi / "rat.json").read_text(encoding="utf-8-sig"))
    config = old["config"]
    arch = config["model_config"]
    original_history = pd.read_csv(vi / "rat.trajectory.csv")
    lengths = original_history.groupby("stage").epoch_in_stage.max().tolist()
    train, val, test = (data[k] for k in ("train","val","test"))
    n, p = data["X"].shape
    schedule_args = dict(config["schedule_config"], diag_R_final=5000)
    if temperature is not None:
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Expected a finite, positive temperature")
        schedule_args.update(tau_start=temperature, tau_end=temperature)
    schedule = cfg.StagewiseAnnealConfig(**schedule_args)
    split = cfg.SplitConfig(**config["split_config"])
    placement = data["placement"]
    for key, inds in make_split(n, split).items():
        np.testing.assert_array_equal(placement[inds], data[key])
    if torch.get_num_threads() != old["threads"] or old["seed"] != 400 or split.seed != 12345:
        raise ValueError("Standard fit protocol differs")
    if temperature is None:
        if variant is not None:
            raise ValueError("A new variant name is only used for a temperature comparison")
        dest = DEST / setting / component
    else:
        variant = variant or f"{component}_tau{temperature:.3f}"
        if variant in (".", "..") or Path(variant).name != variant:
            raise ValueError("Expected a single directory name for the variant")
        dest = ROOT / "data/ratflow/camera_ready_preflight_seed400/selected" / setting / variant
    if (dest / "fit.json").exists():
        if temperature is not None:
            saved = json.loads((dest/"fit.json").read_text(encoding="utf-8"))
            if (saved["arm"], saved["selected_temperature"]) != (component, temperature):
                raise ValueError(f"Existing fit uses different parameters: {dest}")
        print(f"Using existing fit {relative(dest)}", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    # The original trainer may advance early. Holding its realized stage lengths
    # fixed matches both the learning rates and evaluation epochs of A exactly.
    source = inspect.getsource(fw.train_flow_stagewise)
    replacements = {"    checkpoints = {}":"    checkpoints = SelectedState(cfg)",
                    "if not is_warmup and stage_can_advance(stage_records, epoch_in_stage, cfg):":
                    "if not is_warmup and epoch_in_stage == standard_lengths[stage_index]:"}
    for before, after in replacements.items():
        assert source.count(before) == 1
        source = source.replace(before, after)
    context = dict(vars(fw), SelectedState=SelectedState, standard_lengths=lengths)
    exec(source, context)
    init = dict(transfer_component="none")
    def build(**kwargs):
        model = fw.build_flow_vi(**kwargs)
        if component != "standard_replay":
            init.update(transfer(model, vi / "mfvb.parameters.npz", component))
        return model
    original_sample = fw.sample_posterior_latents
    def draw(model, R):
        if R == 5000:
            torch.manual_seed(130400)
        return original_sample(model, R)
    def fp32(arr):
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float32)
    truth = data["beta_true"] if data["beta_true"].size else np.zeros(p)
    with patch.object(fw, "train_flow_stagewise", context["train_flow_stagewise"]), patch.object(fw,"sample_posterior_latents",draw):
        result = fw.simflow_stagewise(
            X=fp32(data["X"][placement]), y=fp32(data["y"][placement]), beta_true=fp32(truth),
            sim_info=dict(seed=400, setting=setting, n=n, p=p, sigma2=float(data["sigma2"]), n_active=int(np.count_nonzero(truth))),
            build_flow_vi=build, seed=400, device=torch.device("cpu"), family=old["family"],
            **{k:arch[k] for k in ("beta_mode","coupling_type","conditioner_type","hidden_units","num_hidden_layers",
                                     "K_q","K_g","scale_clip","affine_layers_per_step")},
            schedule_cfg=schedule, split_cfg=split, save_cfg=cfg.SaveConfig(output_dir=None),
            compare_mcmc=False, show_start=False, show_final=False, mcmc_during_training=False)
    history, final = result["history_df"], result["final"]
    check = ["epoch","stage","epoch_in_stage","lr"]
    np.testing.assert_array_equal(history[check].values, original_history[check].values)
    expected_tau = original_history["tau"].values if temperature is None else np.full(len(history), temperature)
    np.testing.assert_array_equal(history["tau"].values, expected_tau)
    b, a = final["beta_samples"].numpy(), final["active_samples"].numpy().astype(bool)
    assert b.shape == a.shape == (5000, p) and np.isfinite(b).all() and np.all(b[~a] == 0)
    if component == "standard_replay" and temperature is None:
        with np.load(vi / "rat_5000.npz", allow_pickle=False) as previous:
            np.testing.assert_array_equal(a, previous["A"])
            np.testing.assert_array_equal(b, previous["B"])
    ck = int(result["selected_ckpt_id"])
    m = dict(setting=setting, method="rat", arm=component, seed=400, training_seed=400, split_seed=12345,
             source_revision=old["source_revision"], family=old["family"], K=arch["K_flow"], threads=old["threads"],
             dataset=relative(data_file), dataset_sha256=sha256(data_file), n=n,p=p,train=len(train),validation=len(val),test=len(test),
             draws=5000, posterior_seed=130400, posterior_coefficient=old["posterior_coefficient"],
             optimizer=old["optimizer"], optimizer_betas=old["optimizer_betas"], optimizer_eps=old["optimizer_eps"],
             prior=old["prior"], device="cpu", torch_version=str(torch.__version__), PIP=old["PIP"],
             schedule=result["run_manifest"]["schedule_config"], config=result["run_manifest"], stage_lengths=lengths,
             stage_timing="Fixed to standard RAT realized stage lengths", checkpoint_rule=old["checkpoint_rule"],
             training_epochs=int(history.epoch.max()), selected_epoch=int(final["selected_ckpt_meta"]["epoch"]),
             selected_checkpoint=ck, selected_temperature=float(final["selected_ckpt_meta"]["tau"]),
             fit_seconds=float(result["train_runtime_sec"]), standard_config=relative(vi / "rat.json"), **init)
    if temperature is not None:
        m.update(variant=variant, reference_temperature=float(old["selected_temperature"]),
                 initialization="Standard RAT" if component=="standard_replay" else component)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        d=Path(tmp)
        np.savez_compressed(d/"posterior.npz", B=b, A=a, pip=a.mean(0))
        torch.save(result["checkpoints"][ck]["state"], d/"selected.pt")
        history[["epoch","stage","tau","lr","loss","checkpoint_score","support_size","expected_support","gate_mean"]].to_csv(d/"trajectory.csv",index=False)
        (d/"fit.json").write_text(json.dumps(m,indent=2,allow_nan=False),encoding="utf-8")
        os.rename(d, dest)
    print(f"Finished {setting}/{component} at epoch {m['selected_epoch']}",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", nargs="+")
    parser.add_argument("--component", default="mfvb_to_rat", choices=("mfvb_to_rat","standard_replay","support_only","slab_only"))
    parser.add_argument("--temperature", type=float, help="Use a new fixed temperature at the original training budget")
    parser.add_argument("--variant", help="Output directory name for a new temperature fit")
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        archive_source(tmp)
        from rebuttal27.runner import set_threads
        set_threads(8)
        for setting in args.settings:
            run(setting,args.component, temperature=args.temperature, variant=args.variant)
