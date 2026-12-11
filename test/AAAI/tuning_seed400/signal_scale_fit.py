"""Fit the original fixed-temperature logistic RAT once on the unscaled seed-400 DGP."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd
import torch

from transfer_rat import BINARY, ROOT, archive_source, relative, sha256
from vi_fit import EXT_SEED, SEED, flow


BASE = ROOT / "data/ratflow/logistic_signal_scale_seed400"


def main():
    source = BASE / "raw_scale.npz"
    dest = BASE / "rat"
    if (dest / "fit.json").is_file():
        raise FileExistsError(dest)
    with np.load(source, allow_pickle=False) as new:
        data = dict(new)
    with np.load(BINARY / "config/data/logistic.npz", allow_pickle=False) as old_data:
        for key in ("X", "train", "val", "test", "placement", "family", "sigma2"):
            np.testing.assert_array_equal(data[key], old_data[key])
        np.testing.assert_array_equal(np.sign(data["beta_true"]), np.sign(old_data["beta_true"]))
    archive_meta = BINARY / "vi/logistic/rat.json"
    old = json.loads(archive_meta.read_text(encoding="utf-8"))
    controls = ["stage","epoch","epoch_in_stage","lr","tau"]
    original_history = pd.read_csv(archive_meta.with_suffix(".trajectory.csv"), usecols=controls)
    lengths = original_history.groupby("stage").epoch_in_stage.max().tolist()
    assert lengths == [100]*7 and old["threads"] == 8
    snapshot = ROOT / "data/ratflow/binomial_depth_seed400/withdrawn/preflight_tables_before_withdrawal.zip"
    with tempfile.TemporaryDirectory() as code, tempfile.TemporaryDirectory(dir=BASE) as work:
        archive_source(code)
        from Python import framework
        from rebuttal27.runner import set_threads
        set_threads(old["threads"])
        temp = Path(work)
        out = temp / "fit"
        out.mkdir()
        # The archived preflight manifest supplies the original logistic dataset label to flow().
        with zipfile.ZipFile(snapshot) as z:
            z.extract("config/datasets.csv", temp)
        # The original fit used the maximum 100 epochs in each stage. Use the same
        # stage boundaries at the new scale, retaining the historical checkpoint selector.
        with patch.object(framework, "stage_can_advance", return_value=False):
            (beta, active, pip), meta = flow(data, "logistic", "rat", out/"rat",
                                             SimpleNamespace(input_dir=temp/"config/data"))
        history = pd.read_csv(out/"rat.trajectory.csv", usecols=controls)
        pd.testing.assert_frame_equal(original_history, history)
        for key in ("model_config", "split_config"):
            assert old["config"][key] == meta["config"][key]
        schedule = dict(meta["config"]["schedule_config"], diag_R_final=old["config"]["schedule_config"]["diag_R_final"])
        assert schedule == old["config"]["schedule_config"]
        for key in ("optimizer","optimizer_betas","optimizer_eps","prior","checkpoint_rule","training_epochs"):
            assert meta[key] == old[key]
        assert beta.shape == active.shape == (5000,100) and np.isfinite(beta).all()
        assert not np.any(beta[~active])
        np.savez_compressed(out/"posterior.npz", B=beta, A=active, pip=pip)
        (out/"rat.trajectory.csv").rename(out/"trajectory.csv")
        (out/"rat.pt").rename(out/"weights.pt")
        meta.update(setting="logistic", family="logistic", method="rat", variant="raw_scale", K=8,
                    seed=SEED, split_seed=12345, posterior_seed=EXT_SEED, draws=len(beta),
                    threads=old["threads"], device="cpu", torch_version=str(torch.__version__),
                    input=relative(source), input_sha256=sha256(source), source_revision=old["source_revision"],
                    control_metadata=relative(archive_meta), initialization="original zero center, base log SD -2.5",
                    stage_lengths=lengths, stage_timing="original realized stage lengths, also the configured maxima")
        (out/"fit.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
        out.rename(dest)
    print(f"Selected epoch {meta['selected_epoch']}, support size {int((pip>.5).sum())}", flush=True)


if __name__ == "__main__":
    main()
