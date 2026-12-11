"""Seed-400 p>n initialization comparisons using the saved rebuttal protocol."""
import argparse
import functools
import inspect
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import highdim
import vi_fit as replay

ROOT = highdim.ROOT
PREFLIGHT = highdim.PREFLIGHT
DEST = ROOT / "data/ratflow/initialization_transfer_seed400/p_gt_n"


def full():
    """Replay the archived K64 stage lengths, optimizer and model-selection rule."""
    dest = DEST / "mfvb_to_rat"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "fit.json").exists():
        return
    data_path = PREFLIGHT / "config/data/p_gt_n.npz"
    with np.load(data_path, allow_pickle=False) as npz:
        data = dict(npz)
    archive_prefix = PREFLIGHT / "vi/p_gt_n/rat"
    standard = pd.read_csv(archive_prefix.with_suffix(".trajectory.csv"), usecols=["stage","epoch","epoch_in_stage","lr","tau"])
    epochs = standard.groupby("stage", sort=True).epoch_in_stage.max().tolist()
    prefix = dest / "fit"
    historical = json.loads(archive_prefix.with_suffix(".json").read_text())
    assert sum(epochs) == historical["training_epochs"]
    with tempfile.TemporaryDirectory() as code:
        replay.archive_source(code)
        from Python import framework as fw
        from rebuttal27.runner import set_threads
        set_threads(historical["threads"])
        checkpoint = replay.StageResume(prefix)
        code_original = inspect.getsource(fw.train_flow_stagewise)
        stop_rule = "if not is_warmup and stage_can_advance(stage_records, epoch_in_stage, cfg):"
        assert code_original.count(stop_rule) == 1
        fixed = code_original.replace(stop_rule, "if not is_warmup and epoch_in_stage == archived_epochs[stage_index]:")
        # Saves RNGs and the optimizer only at stage boundaries; no change to the fit.
        fixed = checkpoint.adapt(fixed).replace("progress.", "transfer_checkpoint.")
        getsource = inspect.getsource

        def source_for_transfer(function):
            return fixed if function is fw.train_flow_stagewise else getsource(function)

        simflow = fw.simflow_stagewise
        init = {}

        def mapped_build(**kwargs):
            model = fw.build_flow_vi(**kwargs)
            init.update(highdim.initialize(model, fw.build_flow_vi, data, 64, "mfvb_init"))
            return model

        with patch.object(fw, "simflow_stagewise", functools.partial(simflow, build_flow_vi=mapped_build)), \
             patch.object(fw, "archived_epochs", epochs, create=True), \
             patch.object(fw, "transfer_checkpoint", checkpoint, create=True), \
             patch.object(replay.inspect, "getsource", source_for_transfer):
            (beta, active, pip), meta = replay.flow(data, "p_gt_n", "rat", prefix, SimpleNamespace(input_dir=data_path.parent))
    observed = pd.read_csv(prefix.with_suffix(".trajectory.csv"), usecols=list(standard))
    pd.testing.assert_frame_equal(standard, observed)
    assert beta.shape == active.shape == (5000, 500) and np.isfinite(beta).all() and (beta[~active] == 0).all()
    np.savez_compressed(dest / "posterior.npz", B=beta, A=active, pip=pip)
    meta.pop("historical_expected_epoch")
    meta.update(setting="p_gt_n", variant="mfvb_to_rat", method="rat", K=64,
                seed=400, split_seed=12345, posterior_seed=130400, draws=5000, threads=8, device="cpu",
                source_revision=historical["source_revision"], torch_version=str(torch.__version__),
                fixed_stage_epochs=epochs, reference_for_stage_lengths=archive_prefix.with_suffix(".trajectory.csv").relative_to(ROOT).as_posix(),
                input=data_path.relative_to(ROOT).as_posix(), input_sha256=highdim.digest(data_path), **init)
    prefix.with_suffix(".trajectory.csv").replace(dest / "trajectory.csv")
    prefix.with_suffix(".pt").replace(dest / "weights.pt")
    temp = dest / "metadata.partial.json"
    temp.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(dest / "fit.json")
    checkpoint.path.unlink(missing_ok=True)


def short(depth, mode):
    """Reuse the previous 200-step high-dimensional experiment without changing its RNG stream."""
    variant = {"standard": "standard_rat_k64_short" if depth == 64 else "standard_rat_k80",
               "support": "support_only_k64_short", "slab": "slab_only_k64_short"}[mode]
    if depth != 64 and mode != "standard":
        raise ValueError("Component comparisons are defined at K=64.")
    dest = DEST / variant
    if (dest / "fit.json").exists():
        return
    original_init = highdim.initialize

    @torch.no_grad()
    def initialize(model, build, data, k, _):
        p = model.generative_model.p
        default_loc = model.q0.loc.clone()
        default_log_sd = model.q0.raw_log_scale.clone()
        assert torch.all(default_loc == 0) and torch.all(default_log_sd == -2.5)
        info = dict(initialization="standard RAT zero location and log SD -2.5 for every base coordinate")
        if mode in ("support", "slab"):
            mapping = original_init(model, build, data, k, "mfvb_init")
            revert = slice(0,p) if mode == "support" else slice(p,None)
            model.q0.loc[revert].copy_(default_loc[revert])
            model.q0.raw_log_scale[revert].copy_(default_log_sd[revert])
            info = dict(initialization="MFVB " + mode + " block with the other block at standard RAT defaults",
                        transferred_block=mapping["initial_gate_mean"] if mode=="support" else mapping["initial_slab"],
                        initialization_file=mapping["initialization_file"], initialization_sha256=mapping["initialization_sha256"])
        return info

    DEST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as folder, patch.object(highdim, "initialize", initialize), \
         patch.object(highdim, "OUTPUT", Path(folder)):
        highdim.run(depth, mode)
        r = Path(folder)/f"k{depth}_{mode}"
        metadata = r/"fit.json"
        m = json.loads(metadata.read_text())
        m["variant"] = variant
        m["paired_mfvb_transfer_fit"] = f"data/ratflow/tuning_seed400/p_gt_n/k{depth}_mfvb_init/fit.json"
        metadata.write_text(json.dumps(m, indent=2, allow_nan=False), encoding="utf-8")
        r.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["full", "standard", "support", "slab"], nargs="?", default="full")
    parser.add_argument("--depth", type=int, choices=[64, 80], default=64)
    args = parser.parse_args()
    if args.mode == "full":
        if args.depth != 64:
            parser.error("The full archival comparison uses K=64.")
        full()
    else:
        short(args.depth, args.mode)
