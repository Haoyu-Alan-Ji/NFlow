"""Recover fixed checkpoints on the historical, uncapped-signal logistic training path."""
import argparse
import json
import math
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import ndtri
import torch

from transfer_rat import ROOT, archive_source, relative, sha256


DATA = ROOT / "data/ratflow/logistic_signal_scale_seed400"
DEST = ROOT / "data/ratflow/logistic_skl_seed400"
PILOT = ROOT / "data/ratflow/logistic_selection_seed400/_pilots/stability_l1.npz"
EPOCHS = (101, 301, 501, 700)


@torch.no_grad()
def sample(fw, model, seed):
    torch.manual_seed(seed)
    draws = fw.sample_posterior_latents(model, R=5000)
    b = fw.hard_support_from_draws(draws, support_threshold=.5)["beta_hard_samples"].numpy()
    a = draws["active"].numpy().astype(bool)
    assert b.shape == a.shape == (5000, 100) and np.isfinite(b).all() and np.all(b[~a] == 0)
    return b, a, a.mean(0)


def repeat_readout(fw, model, output, previous):
    anchor = DEST / "historical_standard_k8_e301"
    meta = json.loads((anchor / "fit.json").read_text(encoding="utf-8"))
    checkpoint = output["checkpoints"][meta["checkpoint_id"]]
    assert checkpoint["meta"]["epoch"] == 301
    fw.load_model_state(model, checkpoint["state"], device=torch.device("cpu"))
    model.generative_model.set_tau(meta["selected_temperature"])
    with np.load(anchor / "posterior.npz", allow_pickle=False) as old:
        for key, values in zip(("B", "A", "pip"), sample(fw, model, previous["posterior_seed"])):
            np.testing.assert_array_equal(old[key], values)
    root = DEST / "readout_repeats"
    root.mkdir(exist_ok=True)
    for seed in (130401, 130402, 130403):
        out = root / str(seed)
        if (out / "fit.json").is_file():
            continue
        b, a, pip = sample(fw, model, seed)
        details = dict(original_fit=relative(anchor / "fit.json"), original_fit_sha256=sha256(anchor / "fit.json"),
                       runner_sha256=sha256(Path(__file__)), selected_epoch=301, training_seed=400, posterior_seed=seed,
                       draws=len(b), original_draw_seed_replay="B, A, PIP exactly equal", device="cpu", threads=previous["threads"])
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            staging = Path(tmp) / str(seed)
            staging.mkdir()
            np.savez_compressed(staging / "posterior.npz", B=b, A=a, pip=pip)
            (staging / "fit.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
            staging.rename(out)
        print("saved readout", seed, flush=True)


def run(mode):
    from Python import config, framework as fw
    from rebuttal27.runner import set_threads

    previous = json.loads((DATA / "rat/fit.json").read_text(encoding="utf-8"))
    source = DATA / "raw_scale.npz"
    if sha256(source) != previous["input_sha256"]:
        raise ValueError("The archived dataset has changed")
    names = {e: f"historical_{mode}_k8_e{e}" for e in EPOCHS}
    if mode == "readout301":
        if all((DEST / "readout_repeats" / str(s) / "fit.json").is_file() for s in (130401, 130402, 130403)):
            return
    elif all((DEST / name / "fit.json").is_file() for name in names.values()):
        return
    set_threads(previous["threads"])
    fw.set_all_seeds(previous["seed"], deterministic=False)
    with np.load(source, allow_pickle=False) as data:
        train, val = data["train"], data["val"]
        x, y = data["X"], data["y"]
        xt, yt = torch.tensor(x[train]).float(), torch.tensor(y[train]).float()
        xv, yv = torch.tensor(x[val]).float(), torch.tensor(y[val]).float()
        sigma2 = float(data["sigma2"])
    arch = previous["config"]["model_config"]
    schedule = config.StagewiseAnnealConfig(**previous["config"]["schedule_config"])
    model = fw.build_flow_vi(X=xt, y=yt, family="logistic", sigma2=sigma2, tau=schedule.tau_start,
                             **{k: arch[k] for k in ("K_q", "K_g", "beta_mode", "group_ids", "group_sizes",
                                "coupling_type", "conditioner_type", "scale_clip", "hidden_units",
                                "num_hidden_layers", "affine_layers_per_step")})
    init = dict(initialization="original zero means, log SD -2.5")
    if mode == "gatepilot":
        with np.load(PILOT, allow_pickle=False) as pilot:
            prob = .1 + .8 * pilot["prob"]
        # Identity-initialized flow and independent q0 coordinates at the historical SD.
        with torch.no_grad():
            p = xt.shape[1]
            torch.testing.assert_close(model.q0.raw_log_scale, torch.full_like(model.q0.raw_log_scale, -2.5))
            model.q0.loc[p:2*p].copy_(torch.from_numpy(math.sqrt(2.) * math.exp(-2.5) * ndtri(prob)))
        init.update(initialization="only q0 gate locations changed; q0 slab, threshold and all scales original",
                    formula="u_loc=sqrt(2)*exp(-2.5)*ndtri(0.1 + 0.8 * train_stability_frequency)",
                    pilot=relative(PILOT), pilot_sha256=sha256(PILOT))

    # Identical seven 100-step stages; collect all states with the archived trainer.
    before = time.perf_counter()
    with patch.object(fw, "stage_can_advance", return_value=False):
        output = fw.train_flow_stagewise(model, xv, yv, sigma2, "logistic", schedule, torch.device("cpu"))
    runtime = time.perf_counter() - before
    if mode == "readout301":
        repeat_readout(fw, model, output, previous)
        return
    history = output["history_df"]
    if mode == "standard":
        columns = ["epoch", "stage", "lr", "tau", "loss", "checkpoint_score"]
        older = pd.read_csv(DATA / "rat/trajectory.csv")[columns]
        history_max_diffs = {k: float(np.max(np.abs(older[k] - history[k]))) for k in columns}
        pd.testing.assert_frame_equal(older[columns[:4]], history[columns[:4]], check_dtype=False)
    DEST.mkdir(parents=True, exist_ok=True)
    for epoch, name in names.items():
        out = DEST / name
        if (out / "fit.json").exists():
            continue
        checkpoint_id = int(history.loc[history.epoch == epoch, "ckpt_id"].item())
        state = output["checkpoints"][checkpoint_id]["state"]
        fw.load_model_state(model, state, device=torch.device("cpu"))
        model.generative_model.set_tau(schedule.tau_start)
        b, a, pip = sample(fw, model, previous["posterior_seed"])
        meta = dict(variant=name, method="rat", family="logistic", K=8, seed=400, split_seed=12345,
                    train=len(xt), validation=len(xv), test=len(x)-len(xt)-len(xv), draws=len(b),
                    input=relative(source), input_sha256=sha256(source), runner_sha256=sha256(Path(__file__)),
                    original_metadata=relative(DATA / "rat/fit.json"), source_revision=previous["source_revision"],
                    config=previous["config"], optimizer=previous["optimizer"], optimizer_betas=previous["optimizer_betas"],
                    optimizer_eps=previous["optimizer_eps"], stage_lengths=[100]*7, training_epochs=700,
                    prior="archived joint target unchanged; standard normal base latent before generative flow",
                    checkpoint_rule="prespecified epoch", selected_epoch=epoch, checkpoint_id=checkpoint_id,
                    selected_temperature=.1, draw_type="hard", posterior_seed=previous["posterior_seed"],
                    device="cpu", threads=previous["threads"], torch_version=str(torch.__version__),
                    full_trajectory_seconds=runtime, **init)
        if mode == "standard" and epoch == previous["selected_epoch"]:
            with np.load(DATA / "rat/posterior.npz", allow_pickle=False) as saved:
                meta["replay"] = dict(history_max_diffs=history_max_diffs,
                                      B_equal=bool(np.array_equal(b, saved["B"])),
                                      B_max_diff=float(np.max(np.abs(b - saved["B"]))),
                                      A_equal=bool(np.array_equal(a, saved["A"])),
                                      PIP_max_diff=float(np.max(np.abs(pip - saved["pip"]))))
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            staging = Path(tmp) / name
            staging.mkdir()
            np.savez_compressed(staging / "posterior.npz", B=b, A=a, pip=pip)
            (staging / "fit.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
            staging.rename(out)
        print(name, "saved", meta.get("replay", ""), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("standard", "gatepilot", "readout301"))
    with tempfile.TemporaryDirectory() as code:
        archive_source(code)
        run(parser.parse_args().mode)
