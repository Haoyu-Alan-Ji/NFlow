"""Tune logistic RAT temperatures against the previous seed-400 validation controls."""
import argparse
import inspect
import json
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from binary_fit import ROOT, WITHDRAWN, fit_rat
from transfer_rat import archive_source, relative, sha256


OUT = ROOT / "data/ratflow/fine_tuning_seed400"
TEMPERATURES = {"logistic": {"anneal_T040": .4, "anneal_T120": 1.2},
                "gse32448": {"support_T025": .025, "support_T050": .05, "support_T005": .005,
                             "support_T0125": .0125, "support_T0175": .0175}}
TRANSITION_ARM_ORIGIN = "Added after observing the change from 0/30 to 30/30 selected controls between 0.01 and 0.025."


def synthetic(variant, start_temp):
    from Python import framework as fw

    control = ROOT / "data/ratflow/tuning_seed400/logistic/anneal_start"
    base = json.loads((control / "fit.json").read_text())
    dest = OUT / "logistic" / variant
    if dest.exists():
        saved = json.loads((dest / "fit.json").read_text())
        if (saved["tau_start"], saved["tau_end"], saved["draws"], saved["input_sha256"]) != (
                start_temp, .1, 5000, base["input_sha256"]) or not (dest / "posterior.npz").is_file():
            raise ValueError(f"Existing fit differs from this temperature comparison: {dest}")
        return
    original = json.loads((WITHDRAWN / "vi/logistic/rat.json").read_text())
    source = ROOT / base["data_file"]
    assert sha256(source) == base["input_sha256"]
    with np.load(source, allow_pickle=False) as data:
        arrays = dict(data)
    assert torch.get_num_threads() == base["threads"] == 2
    original["config"]["schedule_config"].update(tau_start=start_temp, tau_end=.1)
    original_trace = pd.read_csv(control / "trajectory.csv")
    stage_lengths = original_trace.groupby("stage").epoch_in_stage.max().tolist()
    assert sum(stage_lengths) == base["epochs"] == 700
    # Use the identical realized stage lengths that the .8 -> .1 control used.
    train_source = inspect.getsource(fw.train_flow_stagewise)
    marker = "if not is_warmup and stage_can_advance(stage_records, epoch_in_stage, cfg):"
    assert train_source.count(marker) == 1
    namespace = dict(vars(fw), stage_lengths=stage_lengths)
    exec(train_source.replace(marker, "if not is_warmup and epoch_in_stage == stage_lengths[stage_index]:"), namespace)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        folder = Path(staging)
        started = time.monotonic()
        with patch.object(fw, "train_flow_stagewise", namespace["train_flow_stagewise"]):
            # mid_start and anneal_start have identical zero means and SD .5;
            # mid_start accepts the temperature from the supplied schedule.
            b, a, pip, meta = fit_rat(arrays, "logistic", "mid_start", folder, original)
        elapsed = time.monotonic()-started
        trace = pd.read_csv(folder / "trajectory.csv")
        matched = ["epoch","stage","epoch_in_stage","lr"]
        pd.testing.assert_frame_equal(original_trace[matched],trace[matched])
        assert np.isclose(meta["init_log_sd"],base["init_log_sd"])
        assert meta["init_shared_threshold_mean"] == base["init_shared_threshold_mean"]
        assert meta["init_shared_threshold_sd"] == base["init_shared_threshold_sd"]
        assert meta["tau_start"] == start_temp and meta["tau_end"] == .1
        assert b.shape == a.shape == (5000, arrays["X"].shape[1]) and np.isfinite(b).all()
        assert (b[~a] == 0).all()
        np.testing.assert_array_equal(pip, a.mean(axis=0))
        np.savez_compressed(folder / "posterior.npz", B=b, A=a, pip=pip)
        meta.update(setting="logistic",variant=variant,family="logistic",device="cpu",threads=2,
                    seed=400, split_seed=12345, draws=len(b), draw_seed=130400,
                    source_revision=base["source_revision"],data_file=relative(source),input_sha256=sha256(source),
                    validation_control=relative(control/"fit.json"), initialization="Zero location, SD 0.5",
                    stage_lengths=stage_lengths, fit_seconds=elapsed, torch_version=str(torch.__version__),
                    prior=base["prior"], likelihood=base["likelihood"],rule_for_comparing_temperatures="lowest validation NLL, including control")
        (folder / "fit.json").write_text(json.dumps(meta,indent=2,allow_nan=False),encoding="utf-8")
        os.rename(staging,dest)


def score_arms(setting):
    from score_fit import evaluate
    with threadpool_limits(1):
        for variant in TEMPERATURES[setting]:
            folder = OUT / setting / variant
            stats = evaluate(setting,"rat",folder / "posterior.npz")
            meta_file = folder / "fit.json"
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            origin = {"support_T005": "Harder-side extension after seeing the first warmer training trajectory; "
                                      "declared before examining the new validation or test scores.",
                      "support_T0125": TRANSITION_ARM_ORIGIN, "support_T0175": TRANSITION_ARM_ORIGIN}
            meta["candidate_origin"] = origin.get(variant, "Specified before training the temperature series.")
            meta["rule_for_comparing_temperatures"] = "Lowest validation NLL, including the matched control."
            temporary = meta_file.with_suffix(".partial")
            temporary.write_text(json.dumps(meta,indent=2,allow_nan=False),encoding="utf-8")
            temporary.replace(meta_file)
            pd.DataFrame([dict(variant=variant, **stats)]).to_csv(folder / "score.csv", index=False, float_format="%.12g")
            print(variant, stats["val_nll"], stats["pairwise_SKL"], stats["selected_size"], flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting",choices=TEMPERATURES)
    parser.add_argument("--score",action="store_true")
    args=parser.parse_args()
    if args.score:
        score_arms(args.setting)
    else:
        with tempfile.TemporaryDirectory() as archive:
            archive_source(archive)
            from rebuttal27.runner import set_threads
            set_threads(2 if args.setting=="logistic" else 8)
            for variant, tau in TEMPERATURES[args.setting].items():
                if args.setting=="logistic":
                    synthetic(variant,tau)
                else:
                    from transfer_rat import run
                    run(args.setting, "support_only", temperature=tau, variant=variant)
