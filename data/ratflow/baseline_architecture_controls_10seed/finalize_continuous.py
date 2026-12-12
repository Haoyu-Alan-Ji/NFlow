"""Regenerate the continuous posterior from saved checkpoints, without fitting."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from fit_controls import DECODER, HERE, METHODS, ROOT, SCHEMA, continuous_draws, digest, read_json


def commit_draws(run):
    meta = run / "fit.continuous.tmp"
    pending = run / "posterior.continuous.npz"
    target = run / "posterior.npz"
    expected_hash = read_json(meta)["posterior_sha256"]
    if pending.is_file():
        assert digest(pending) == expected_hash
        pending.replace(target)
    assert digest(target) == expected_hash
    meta.replace(run / "fit.json")


def replay(method, seed):
    import numpy as np
    import psutil
    import torch
    from source_157c693.model import build_flow_vi

    run = HERE / method / f"seed_{seed}"
    if (run / "fit.continuous.tmp").is_file():
        return commit_draws(run)
    fit = read_json(run / "fit.json")
    if fit.get("posterior_schema") == SCHEMA:
        assert digest(run / "posterior.npz") == fit["posterior_sha256"]
        return
    assert method == fit["method"] and seed == fit["seed"]
    assert digest(run / "posterior.npz") == fit["posterior_sha256"]
    assert digest(run / "selected_state.pt") == fit["weights_sha256"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with np.load(ROOT / fit["data_path"], allow_pickle=False) as d:
        tr = d["train"]
        model = build_flow_vi(X=torch.from_numpy(d["X"][tr]), y=torch.from_numpy(d["y"][tr]),
                              sigma2=fit["sigma2"], family=fit["family"],
                              tau=fit["selected_temperature"], **fit["actual_model_constructor"])
    state = torch.load(run / "selected_state.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    del state
    arrays, duration = continuous_draws(model, seed)
    peak_generation = psutil.Process().memory_info().peak_wset / 1024**2
    with np.load(run / "posterior.npz", allow_pickle=False) as prev:
        for old, new in (("B_soft", "B"), ("A", "A"), ("PIP", "PIP")):
            np.testing.assert_array_equal(arrays[new], prev[old])
    margin = torch.from_numpy(arrays["u"]) - torch.from_numpy(arrays["t"])
    expected = torch.from_numpy(arrays["s"]) * torch.sigmoid(margin / fit["selected_temperature"])
    np.testing.assert_array_equal(expected.numpy(), arrays["B"])
    np.testing.assert_array_equal((margin > 0).numpy(), arrays["A"])
    pending = run / "posterior.continuous.npz"
    np.savez_compressed(pending, **arrays)
    fit.update(
        posterior_schema=SCHEMA, posterior_readout=DECODER, posterior_sha256=digest(pending),
        generation_seconds=duration, total_seconds=fit["fit_seconds"] + duration,
        generation_replay_peak_RSS_MiB=peak_generation,
        generation_source="Fresh single-thread CPU process; selected weights; verified exact match to same-fit retained continuous draws and inclusion indicators",
        runtime_scope="Wall clock for original fit (build, training, checkpoint selection and reload) plus separately timed 5000 continuous draws including empirical PIP. Excludes disk, scoring and replay verification.",
        rss_scope="Observed Windows peak working set of original full fit and 5000-draw process, including a coefficient-threshold diagnostic after sampling. Separate continuous-only replay peak recorded in generation_replay_peak_RSS_MiB. Score calculation excluded.",
    )
    (run / "fit.continuous.tmp").write_text(json.dumps(fit, indent=2) + "\n", encoding="utf-8")
    commit_draws(run)
    print(f"{method} {seed}: all 5000 continuous draws match, {duration:.3f} s generation", flush=True)


def watch():
    tasks = {(m, s) for m in METHODS for s in range(400, 410)}
    env = {**os.environ, **{key: "1" for key in
           ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    while tasks:
        ready = [t for t in sorted(tasks) if (HERE / t[0] / f"seed_{t[1]}/fit.json").is_file()]
        for m, s in ready:
            subprocess.run([sys.executable, "-u", __file__, m, str(s)], env=env, check=True)
            tasks.remove((m, s))
        if tasks:
            time.sleep(5)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        watch()
    else:
        method, seed = sys.argv[1], int(sys.argv[2])
        assert method in METHODS and 400 <= seed <= 409
        replay(method, seed)
