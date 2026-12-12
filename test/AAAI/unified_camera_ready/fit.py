"""One camera-ready flow fit, using an explicit cell config and a matched input case."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import psutil
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
FINAL = ROOT / "test/AAAI/final_10seed"
SNAP = ROOT / "data/ratflow/camera_ready_hpc_deploy/20261209_seed400_frozen/snapshot"
ARCHIVE = SNAP / "AAAI27_rebuttal_verified"
os.environ["NF10_SNAPSHOT"] = str(SNAP)
sys.path[:0] = [str(ARCHIVE), str(FINAL), str(SNAP)]
from Python import framework as fw
from Python.config import StagewiseAnnealConfig
from Python.model import build_flow_vi
from test.AAAI.camera_ready_hpc import vi
from fit_baseline import apply_donor, LossEMAState
from fit_logistic import initialize as initialize_binary

assert Path(fw.__file__).resolve().is_relative_to(ARCHIVE)
COUPLING = {"rat":"semantic", "affine":"affine", "semantic_affine_control":"semantic_affine_control"}
TRANSFORM = ("gate_logit_slope", "gate_logit_offset", "slab_mean_factor", "slab_sd_factor")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def peak_mib():
    if os.name == "nt":
        return psutil.Process().memory_info().peak_wset / 1024**2
    import resource
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def stagewise(c, data, donor, out):
    setting, seed = c["setting"], c["seed"]
    template = FINAL / "templates" / (("baseline" if setting == "p_gt_n" else setting) + ".json")
    src = read(template)
    stages = c["stage_lengths"]
    tau, k, spacing = c["temperature"], c["K"], c["checkpoint_spacing"]
    cfg = StagewiseAnnealConfig(**{**src["schedule"], "warmup_epochs":stages[0],
        "n_anneal_stages":len(stages)-1, "max_stage_epochs":max(stages[1:]),
        "min_stage_epochs":min(stages[1:]), "base_lr":c["learning_rate"],
        "stage_lr_decay":c["lr_stage_decay"], "min_lr_scale":c["lr_floor_fraction"],
        "tau_start":tau, "tau_end":tau, "num_samples":c["elbo_samples"],
        "recovery_min_epoch":c["checkpoint_min_epoch"], "eval_every":spacing,
        "checkpoint_every":spacing})
    fw.set_all_seeds(seed)
    arch = {key:src["model_config"][key] for key in ("conditioner_type","hidden_units","num_hidden_layers",
           "scale_clip","affine_layers_per_step","beta_mode")}
    arch.update(K_q=k//2, K_g=k-k//2, coupling_type=COUPLING[c["method"]])
    tr, va = data["train"], data["val"]
    def tensor(key, subset):
        return torch.tensor(data[key][subset], dtype=torch.float32)
    family, sigma2 = str(data["family"]), float(data["sigma2"])
    model = build_flow_vi(X=tensor("X",tr), y=tensor("y",tr), sigma2=sigma2, tau=tau,
                          family=family, **arch)
    donor_task = {**c, "donor":donor, "initialization":"conditional", "init_strength":1.}
    apply_donor(model, Path(donor["parameter_path"]), donor_task, out)
    trace = []
    statistic = c["checkpoint_statistic"]
    if statistic not in ("checkpoint_score", "loss_ema"):
        raise ValueError(statistic)
    # Use the original checkpoint features and ordering, and the same RNG-consuming
    # diagnostics at each stage's first, scheduled and last epoch.
    def select(history_df, **kwargs):
        if statistic == "loss_ema":
            history_df = history_df.assign(checkpoint_score=history_df.loss_ema)
        return fw.select_checkpoint_from_history(history_df, **kwargs)
    train = vi.guarded_function(fw.train_flow_stagewise, [
        ("    checkpoints = {}", "    checkpoints = Store(cfg)"),
        ("stage_epoch_cap = cfg.warmup_epochs if is_warmup else cfg.max_stage_epochs",
         "stage_epoch_cap = stage_lengths[stage_index]"),
        ("            needs_eval =", "            trace.append((global_epoch,stage_index,tau_now,stage_lr,loss_val,grad_norm))\n            needs_eval ="),
        ("if not is_warmup and stage_can_advance(stage_records, epoch_in_stage, cfg):",
         "if not is_warmup and epoch_in_stage == stage_epoch_cap:"),
    ], {"Store":LossEMAState if statistic == "loss_ema" else vi.SelectedState,
        "select_checkpoint_from_history":select, "stage_lengths":stages, "trace":trace})
    res = train(model=model, X_val=tensor("X",va), y_val=tensor("y",va), family=family,
                sigma2=sigma2, cfg=cfg, device=torch.device("cpu"))
    selected = res["selected_ckpt_id"]
    best = res["checkpoints"][selected]
    fw.load_model_state(model, best["state"], device=torch.device("cpu"))
    model.generative_model.set_tau(best["meta"]["tau"])
    def draw():
        torch.manual_seed(seed + 130000)
        z = fw.sample_posterior_latents(model, vi.DRAWS)
        b, a = z["beta_hard"].numpy(), z["active"].numpy().astype(bool)
        return b, a, a.mean(0)
    meta = dict(selected_checkpoint=int(selected), selected_epoch=int(best["meta"]["epoch"]),
                selected_temperature=float(best["meta"]["tau"]), selected_score=float(best["meta"][statistic]),
                training_seed=seed, schedule=asdict(cfg), architecture=arch,
                template_path=template.relative_to(ROOT).as_posix(), template_sha256=digest(template))
    hist = res["history_df"].copy()
    hist["selection_value"] = hist[statistic]
    return draw, meta, pd.DataFrame(trace, columns=["epoch","stage","temperature","lr","negative_elbo","gradient_norm"]), hist, best["state"]


def binary(c, data, donor, out):
    source = SNAP / "data/ratflow/logistic_selection_seed400/rat_native_anneal_k32/fit.json"
    original = read(source)
    binary_cfg = {**read(FINAL/"binary_config.json"), "a":c["gate_logit_slope"],
                  "b":c["gate_logit_offset"], "m":c["slab_mean_factor"], "s":c["slab_sd_factor"]}
    tau, lr = c["temperature"], c["learning_rate"]
    budget, spacing, minimum = sum(c["stage_lengths"]), c["checkpoint_spacing"], c["checkpoint_min_epoch"]
    if c["checkpoint_statistic"] != "validation_nll" or budget % spacing:
        raise ValueError("Invalid binary checkpoint protocol")
    # Reuse the selected binary trainer's hard validation samples, optimizer seed,
    # state restoration, validation tie rule and full-batch likelihood.
    task = {"seed":c["seed"], "row":{"K":str(c["K"]), "temperature":str(tau),
            "learning rate":str(lr), "training budget":str(budget),
            "checkpoint rule":"Minimum validation posterior-predictive NLL"}}
    template = {**original, "K":c["K"], "epochs":budget, "elbo_samples":c["elbo_samples"],
                "learning_rate":lr, "coupling":COUPLING[c["method"]]}
    binary_fn = vi.guarded_function(vi.binary_flow, [
        ('row["temperature"] != "0.7 through 100; geometric to 0.1 at 500; hold 0.1"',
         'float(row["temperature"]) != fixed_tau'),
        ('sigma2=1., tau=.7,','sigma2=1., tau=fixed_tau,'),
        ('    optimizer=torch.optim.Adam','    initialize_binary(model, donor_dir, donor_cfg, seed, fit_dir)\n    optimizer=torch.optim.Adam'),
        ('return .1 if epoch>=500 else .7*(.1/.7)**max(0.,(epoch-100)/400.)','return fixed_tau'),
        ('if epoch%50:', 'if epoch%spacing:'),
        ('if epoch and (best is None','if epoch >= minimum and (best is None'),
        ('selected_checkpoint=best[1]//50','selected_checkpoint=best[1]//spacing'),
    ], dict(fixed_tau=tau, spacing=spacing, minimum=minimum, initialize_binary=initialize_binary,
            donor_dir=Path(donor["parameter_path"]).parent, donor_cfg=binary_cfg, fit_dir=out))
    draw, meta, trace, hist, state, _ = binary_fn(data, task, template, vi.Timing())
    meta.update(selected_score=meta["validation_nll"], template_path=source.relative_to(ROOT).as_posix(),
                template_sha256=digest(source), architecture={"coupling_type":template["coupling"],
                "conditioner_type":template["conditioner"], "hidden_units":template["width"],
                "num_hidden_layers":template["hidden_layers"], "scale_clip":template["scale_clip"],
                "K_q":c["K"]//2, "K_g":c["K"]-c["K"]//2, "affine_layers_per_step":3})
    return draw, meta, trace, hist.assign(selection_value=hist.validation_nll), state


def fit(c, case, out, config_path):
    setting, method, seed = c["setting"], c["method"], c["seed"]
    coupling = COUPLING[method]
    expected_budget = 800 if method == "rat" else 1100
    assert setting == case["setting"] and seed == case["seed"] and 400 <= seed <= 409
    assert sum(c["stage_lengths"]) == expected_budget and min(c["stage_lengths"]) > 0 and c["K"] >= 2
    assert c.get("architecture", coupling) == coupling and c.get("full_budget", expected_budget) == expected_budget
    frozen_sources = read(FINAL/"source_hashes.json")
    for module in ("model", "framework", "config", "utils", "metric", "checkpoint_rule"):
        key = f"AAAI27_rebuttal_verified/Python/{module}.py"
        if digest(SNAP/key) != frozen_sources[key]:
            raise ValueError(f"Archived source changed: {key}")
    if method != "rat" and tuple(c[k] for k in TRANSFORM) != (1., 0., 1., 1.):
        raise ValueError("Architecture controls require direct same-seed MFVB initialization")
    sources = {k:(ROOT / case[k]).resolve() for k in ("data","reference","donor_parameters")}
    for k, path in sources.items():
        if digest(path) != case[k + "_sha256"]:
            raise ValueError(f"{setting} {k} differs from the recorded input")
    donor_file = sources["donor_parameters"]
    fit_file = (ROOT / case["donor_fit"]).resolve()
    donor_fit = read(fit_file)
    assert (donor_fit["setting"], donor_fit["seed"], donor_fit["method"]) == (setting,seed,"mfvb")
    donor = dict(setting=setting, seed=seed, method="mfvb", parameter_path=str(donor_file),
                 parameter_sha256=case["donor_parameters_sha256"], fit_path=str(fit_file),
                 fit_sha256=digest(fit_file), data_sha256=case["data_sha256"], reference_sha256=case["reference_sha256"])
    out.mkdir(parents=True, exist_ok=True)
    if any((out/name).exists() for name in ("fit.json","posterior.npz","selected.pt")):
        raise FileExistsError(f"Fit artifacts already exist: {out}")
    with np.load(sources["data"], allow_pickle=False) as z:
        data = dict(z)
    with np.load(donor_file, allow_pickle=False) as z:
        q, m, s = [z[key] for key in ("pip","mean_active","sd_active")]
        assert q.shape == m.shape == s.shape == (data["X"].shape[1],)
        assert np.isfinite([q,m,s]).all() and (s>0).all() and (q>=0).all() and (q<=1).all()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        start = time.perf_counter()
        runner = binary if setting == "logistic_raw_scale" else stagewise
        draw, meta, trace, hist, state = runner(c, data, donor, out)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        b, a, pip = draw()
        generation_seconds = time.perf_counter() - start
        peak = peak_mib()
    assert len(trace) == expected_budget and trace.epoch.tolist() == list(range(1, expected_budget+1))
    assert b.shape == a.shape == (5000, data["X"].shape[1]) and np.isfinite(b).all() and not b[~a].any()
    np.testing.assert_array_equal(pip, a.mean(0))
    cutoff = vi.fdp_cutoff(pip) if setting == "logistic_raw_scale" else .5
    np.savez_compressed(out/"posterior.npz", B=b, A=a, pip=pip)
    torch.save(state, out/"selected.pt")
    trace.to_csv(out/"trajectory.csv", index=False)
    hist.to_csv(out/"checkpoints.csv", index=False)
    meta.update(setting=setting, method=method, seed=seed, split_seed=12345, family=str(data["family"]),
                config=c, config_path=str(config_path), config_sha256=digest(config_path),
                coupling_type=coupling, native_donor=donor, source_revision=vi.ARCHIVE_SHA,
                training_epochs=len(trace), draws=len(b), initialization_seed=seed, posterior_seed=seed+130000,
                decoder="hard s*I(u>t)", selection_cutoff=cutoff, checkpoint_rule=c["checkpoint_statistic"],
                data_path=str(sources["data"]), data_sha256=case["data_sha256"],
                reference_path=str(sources["reference"]), reference_sha256=case["reference_sha256"],
                donor_parameters_sha256=donor["parameter_sha256"], posterior_sha256=digest(out/"posterior.npz"),
                weights_sha256=digest(out/"selected.pt"), fit_seconds=fit_seconds,
                generation_seconds=generation_seconds, total_seconds=fit_seconds+generation_seconds,
                peak_RSS_MiB=peak, device="cpu", threads=1, torch_version=str(torch.__version__),
                python_version=platform.python_version(), host=platform.node(),
                runtime_scope="Fresh process; full fitting incl initialization, evaluation and selected weights restore, plus 5000 hard draws; excludes serialization and scoring")
    pending = out / "fit.partial.json"
    pending.write_text(json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    pending.replace(out/"fit.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("config","case","out"):
        cli.add_argument("--"+key, type=Path, required=True)
    args = cli.parse_args()
    fit(read(args.config), read(args.case), args.out.resolve(), args.config.resolve())
