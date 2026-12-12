"""Fit the two Gaussian controls with their paper schedules on the saved local cases."""
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REV = "157c693cb11208367a935d845c94fadce2109835"
ARCHIVE = HERE / "source_157c693"
HISTORY = ROOT / "data/n160p100/n160p100_last_output"
LOCAL = ROOT / "data/ratflow/local_tuning_10seed/fixed/baseline"
METHODS = ("affine", "semantic_affine_control")
SCHEMA = "continuous_gate_v1"
DECODER = "B=s*sigmoid((u-t)/T); A=I(u>t) and PIP=mean(A) for selection only"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def continuous_draws(model, seed):
    import numpy as np
    import torch
    from source_157c693.metric import sample_posterior_latents

    start = time.perf_counter()
    torch.manual_seed(seed + 130000)
    samples = sample_posterior_latents(model, 5000)
    active = samples["active"].numpy().astype(bool)
    arrays = {k: samples[k].numpy() for k in ("s", "u", "t")}
    arrays.update(B=samples["beta"].numpy(), A=active, PIP=active.mean(axis=0))
    duration = time.perf_counter() - start
    assert arrays["B"].shape == active.shape == (5000, 100)
    assert np.isfinite(arrays["B"]).all()
    return arrays, duration


def archive_source():
    ARCHIVE.mkdir(exist_ok=True)
    for module in ("__init__", "model", "framework", "config", "checkpoint_rule",
                   "artifact", "metric", "simfun", "utils"):
        target = ARCHIVE / (module + ".py")
        raw = subprocess.check_output(["git", "show", f"{REV}:Python/{target.name}"], cwd=ROOT)
        if target.exists():
            if target.read_bytes() != raw:
                raise RuntimeError(f"Historical source differs: {target}")
        else:
            target.write_bytes(raw)


def run_fit(method, seed):
    import numpy as np
    import pandas as pd
    import psutil
    import torch
    from source_157c693 import framework as fw
    from source_157c693.model import build_flow_vi
    from source_157c693.config import StagewiseAnnealConfig

    # Reuse the memory-bounded checkpoint ranking and guarded instrumentation
    # from the camera-ready runner. All scientific functions come from REV.
    spec = importlib.util.spec_from_file_location(
        "camera_ready_vi", ROOT / "test/AAAI/camera_ready_hpc/vi.py")
    vi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vi)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = HERE / method / f"seed_{seed}"
    if (out / "fit.json").exists():
        raise FileExistsError(f"Completed fit at {out}")
    out.mkdir(exist_ok=True, parents=True)
    source = HISTORY / method / "simple" / f"seed_{seed}"
    arch = read_json(source / "model_config.json")
    schedule = read_json(source / "training_config.json")
    manifest = read_json(source / "run_manifest.json")
    assert manifest["seed"] == seed and manifest["family"] == "gaussian"
    assert arch == manifest["model_config"] and schedule == manifest["schedule_config"]
    assert arch["coupling_type"] == method and (arch["K_q"], arch["K_g"]) == (64, 4)
    case = read_json(LOCAL / f"seed_{seed}/case.json")
    data_path, reference_path = (Path(case[k]) for k in ("data", "reference"))
    data_hash, ref_hash = digest(data_path), digest(reference_path)
    with (ROOT / "results/ratflow/final_10seed/local/per_seed_scores.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["setting"] == "baseline" and int(r["seed"]) == seed]
    assert len(rows) == 2 and all(
        r["data_sha256"] == data_hash and r["reference_sha256"] == ref_hash for r in rows)
    assert data_hash == case["data_sha256"] and ref_hash == case["reference_sha256"]
    with np.load(data_path, allow_pickle=False) as z:
        assert z["X"].shape == (160, 100) and z["family"].item() == "gaussian"
        assert (len(z["train"]), len(z["val"]), len(z["test"])) == (96, 32, 32)
        assert len(np.flatnonzero(z["beta_true"])) == 10
        split_hashes = {}
        for key in ("X", "y", "beta_true", "train", "val", "test"):
            split_hashes[key] = hashlib.sha256(np.ascontiguousarray(z[key]).tobytes()).hexdigest()
            assert all(r[key + "_sha256"] == split_hashes[key] for r in rows)
        Xtrain, ytrain, Xval, yval = (
            torch.from_numpy(np.ascontiguousarray(z[var][z[part]], dtype=np.float32))
            for part, var in (("train", "X"), ("train", "y"), ("val", "X"), ("val", "y")))
        sigma2 = z["sigma2"].item()
    constructor = {k: arch[k] for k in ("K_q", "K_g", "coupling_type", "conditioner_type",
                   "hidden_units", "num_hidden_layers", "affine_layers_per_step",
                   "scale_clip", "beta_mode", "group_ids", "group_sizes")}
    cfg = StagewiseAnnealConfig(**schedule)
    trace = []
    train = vi.guarded_function(fw.train_flow_stagewise, [
        ("    checkpoints = {}", "    checkpoints = SelectedState(cfg)"),
        ("            needs_eval =", "            trace.append((global_epoch, stage_index, tau_now, stage_lr, loss_val, grad_norm))\n            needs_eval ="),
    ], {"SelectedState": vi.SelectedState, "trace": trace})
    fit_start = time.perf_counter()
    fw.set_all_seeds(seed)
    model = build_flow_vi(X=Xtrain, y=ytrain, sigma2=sigma2, tau=cfg.tau_start,
                          family="gaussian", **constructor).cpu()
    assert model.generative_model.g_theta.__class__.__name__ == "Identity"
    assert len(model.posterior_flow.layers) == 68 * (3 if method == "affine" else 5)
    result = train(model=model, X_val=Xval, y_val=yval, sigma2=sigma2, family="gaussian",
                   cfg=cfg, device=torch.device("cpu"))
    chosen = result["selected_ckpt_id"]
    winner = result["checkpoints"][chosen]
    selected = winner["meta"]
    fw.load_model_state(model, winner["state"], device=torch.device("cpu"))
    model.generative_model.set_tau(selected["tau"])
    fit_seconds = time.perf_counter() - fit_start
    arrays, generation_seconds = continuous_draws(model, seed)
    peak_rss = psutil.Process().memory_info().peak_wset / (1024**2)
    np.savez_compressed(out / "posterior.npz", **arrays)
    torch.save(winner["state"], out / "selected_state.pt")
    result["history_df"].to_csv(out / "checkpoints.csv", index=False)
    pd.DataFrame(result["stage_summaries"]).to_csv(out / "stages.csv", index=False)
    pd.DataFrame(trace, columns=["epoch", "stage", "temperature", "learning_rate",
                                "negative_ELBO", "gradient_norm"]).to_csv(out / "training.csv", index=False)
    metadata = dict(
        setting="baseline", method=method, seed=seed, source_revision=REV,
        historical_config_source=source.relative_to(ROOT).as_posix(),
        historical_config_sha256={f: digest(source / f) for f in
                                  ("model_config.json", "training_config.json", "run_manifest.json")},
        historical_model_config=arch, actual_model_constructor=constructor,
        model_structure="68 posterior cycles; identity generative map",
        coupling_transforms=len(model.posterior_flow.layers), effective_schedule=asdict(cfg),
        checkpoint_rule="Minimum learned LASSO recovery score from epoch 25; tie-break by loss then epoch, rounded to 8 digits",
        initialization="Native trainable NBase(0, log_scale=-2.5), original layer initialization",
        training_readout="s*sigmoid((u-t)/T)", validation_readout="s*sigmoid((u-t)/T)*I(u>t)",
        posterior_readout=DECODER, posterior_schema=SCHEMA,
        draws=5000, sample_seed=seed + 130000, training_seed=seed, family="gaussian",
        n=160, p=100, sigma2=sigma2,
        data_path=data_path.relative_to(ROOT).as_posix(), data_sha256=data_hash,
        data_array_sha256=split_hashes, reference_path=reference_path.relative_to(ROOT).as_posix(),
        reference_sha256=ref_hash, reference_used_in_training=False,
        training_epochs=len(trace), selected_checkpoint=int(chosen), selected_epoch=int(selected["epoch"]),
        selected_stage=int(selected["stage"]), selected_temperature=float(selected["tau"]),
        selected_score=float(selected["checkpoint_score"]), selected_loss=float(selected["loss"]),
        fit_seconds=fit_seconds, generation_seconds=generation_seconds,
        total_seconds=fit_seconds + generation_seconds, peak_RSS_MiB=peak_rss,
        runtime_scope="Wall clock; fit includes build, training, checkpoint selection and reload. Generation is 5000 continuous draws and inclusion probabilities; excludes disk writes and scoring.",
        rss_scope="Fresh Windows process lifetime peak working set through fit and generation; before scoring/serialization",
        torch_version=torch.__version__, python_version=platform.python_version(),
        platform=platform.platform(), processor=platform.processor(), host=platform.node(), device="cpu",
        torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        posterior_sha256=digest(out / "posterior.npz"), weights_sha256=digest(out / "selected_state.pt"),
    )
    done = out / "fit.tmp"
    done.write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    done.replace(out / "fit.json")


def launch(task):
    method, seed = task
    out = HERE / method / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    threads = {k: "1" for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                  "NUMEXPR_NUM_THREADS")}
    if (out / "fit.json").is_file():
        info = read_json(out / "fit.json")
        if info.get("posterior_schema") != SCHEMA:
            subprocess.run([sys.executable, str(HERE / "finalize_continuous.py"), method, str(seed)],
                           env={**os.environ, **threads}, check=True)
            info = read_json(out / "fit.json")
        if digest(out / "posterior.npz") != info["posterior_sha256"]:
            raise ValueError(f"Completed posterior hash mismatch at {out}")
        return
    with (out / "training.log").open("w", encoding="utf-8") as log:
        p = subprocess.run([sys.executable, "-u", __file__, "fit", method, str(seed)],
                           env={**os.environ, **threads}, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f"{method} seed {seed}: inspect {out / 'training.log'}")
    print(f"Finished {method} seed {seed}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "batch":
        archive_source()
        tasks = [(method, seed) for seed in range(400, 410) for method in METHODS]
        with ThreadPoolExecutor(max_workers=int(sys.argv[2])) as pool:
            list(pool.map(launch, tasks))
    elif sys.argv[1] == "fit":
        method, seed = sys.argv[2], int(sys.argv[3])
        assert method in METHODS and 400 <= seed <= 409
        run_fit(method, seed)
