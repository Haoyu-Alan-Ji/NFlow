"""Replay the pinned legacy runner in isolation, then check local endpoint archives."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/bnn/gate_reproduction/replay"
OUT = ROOT / "results/bnn/gate_reproduction"
ENTRY = ROOT / "test/bnn/replay.py"


def pinned_worker(source, device):
    """Only the subprocess imports the old Python package. The old training loop is intact."""
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook
    sys.path.insert(0, str(source))
    from Python.bnn import dss_runner as old

    for module in (old, old.md, old.cfg, old.bm):
        assert Path(module.__file__).resolve().is_relative_to(source)
    cfg = old.cfg
    assert (cfg.GATE_TYPE, cfg.GATE_SCALE) == ("normalized_requ", 1.)
    assert (cfg.EPOCHS, cfg.WARMUP_EPOCHS, cfg.R_TRAIN, cfg.R_FINAL) == (2000, 300, 32, 500)
    assert (cfg.GRAD_CLIP, cfg.LR) == (5., .0003)

    def digest(tensors):
        # Match experiments.bnn.fit.fingerprint without importing the modern package here.
        h = hashlib.sha256()
        for tensor in tensors:
            h.update(np.ascontiguousarray(tensor.detach().cpu().numpy()).tobytes())
        return h.hexdigest()

    def rng():
        state = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
        return digest([state])

    records = {}
    build = old._build_model
    train = old._fit_vi

    def observe_build(*args, **kwargs):
        model = build(*args, **kwargs)
        assert (model.decoder.gate_type, model.decoder.gate_scale) == ("normalized_requ", 1.)
        assert (model.flow.ordering_scheme, model.flow.shuffle_within_role) == ("cyclic3", True)
        records.update(init_hash=digest(model.parameters()), order_hash=digest([model.flow.orderings]),
                       rng_hash=rng(), updates=0)
        return model

    def observe_adam(optimizer, args, kwargs):
        records["updates"] += 1
        step = records["updates"]
        if step not in (300, 2000):
            return
        group, = optimizer.param_groups
        assert group["lr"] == .0003 and group["betas"] == (.9, .999)
        assert group["eps"] == 1e-8 and group["weight_decay"] == 0.
        params = group["params"]
        assert all(optimizer.state[p]["step"].item() == step for p in params)
        name = "warm" if step == 300 else "final"
        records[name+"_param_hash"] = digest(params)
        records[name+"_rng_hash"] = rng()
        records[name+"_adam_hash"] = digest(optimizer.state[p][k] for p in params
                                             for k in ("step", "exp_avg", "exp_avg_sq"))

    def observe_train(d, *args, **kwargs):
        records.clear()
        result = train(d, *args, **kwargs)
        assert records["updates"] == 2000 and result[1].shape == (500, 4703)
        name = f"{d['condition']}_{d['data_seed']}"
        np.savez(source/f"audit_{name}.npz", **records, end_rng_hash=rng(), xi=result[1].cpu().numpy())
        return result

    old._build_model = observe_build
    old._fit_vi = observe_train
    with register_optimizer_step_post_hook(observe_adam):
        runpy.run_path(str(ENTRY))["main"](source, device)


def name(seed, t):
    return ("sine" if t == "sine" else "product") + "_" + str(seed)


def check_data(generated, saved):
    for k in ("X", "signal", "y", "train_idx", "test_idx", "feature_true"):
        np.testing.assert_array_equal(generated[k], saved[k], err_msg=k)
    # The old simulator saves y rather than a separate noise field.
    observed_noise = saved["y"].astype(np.float64)-saved["signal"]
    np.testing.assert_array_equal(generated["y"].astype(np.float64)-generated["signal"], observed_noise)


def fresh(run, env):
    from test.bnn.reference import REVISION, fixed_source
    from experiments.bnn import design, fit
    from Python.bnn.train import initialize
    import torch
    with fixed_source() as old:
        src = old.parent
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(src),
                        "--device", env["device"]], check=True, cwd=src)
        for k, old_name in run.REFERENCES.items():
            generated = design.generate(*k)
            original = run.read(src/f"{old_name}.npz")
            check_data(generated, original)
            old_result = run.read(src/f"old_{old_name}.npz")
            audit = run.read(src/f"audit_{old_name}.npz")
            idx = generated["train_idx"]
            x, y = (torch.as_tensor(generated[key][idx], device=env["device"]) for key in ("X", "y"))
            config = fit.config(*k, env, False)
            net = initialize(x, y, fit.LAYOUT, config["fit_seed"], **config["model"])
            assert net.decoder.gate_type == "normalized_requ" and net.decoder.gate_scale == 1.
            assert fit.fingerprint(*(p.detach().cpu().numpy() for p in net.parameters())) == audit["init_hash"]
            assert fit.fingerprint(net.flow.orderings.cpu().numpy()) == audit["order_hash"]
            random_state = torch.cuda.get_rng_state() if x.is_cuda else torch.get_rng_state()
            assert fit.fingerprint(random_state.numpy()) == audit["rng_hash"]
            archive = DATA/(name(*k)+".npz")
            if archive.exists():
                np.testing.assert_array_equal(run.read(archive)["xi"], audit["xi"])
            else:
                run.save(archive, **old_result, **audit, revision=REVISION,
                         config=json.dumps(config, sort_keys=True))
            print(archive, "old/new data, initialization, order and RNG match", flush=True)


# The archived generic model predates the optional Smooth Step branch.
ARCHIVE_REV = "3047201d53413fcd52c74a652a79e19296b420ec"


def table(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare_archives(run, env):
    """Use the original cache metadata, never start an old job or modify the old cache."""
    from experiments.bnn import fit, design
    from test.bnn.reference import REVISION

    model_file = "Python/bnn/model.py"
    model_bytes = subprocess.check_output(["git", "show", ARCHIVE_REV+":"+model_file], cwd=ROOT)
    previous = dict(env, head=REVISION, source_sha256=env["source_sha256"].copy())
    previous["source_sha256"][model_file] = hashlib.sha256(model_bytes).hexdigest()
    archive_rows, replay_rows = [], []
    configs = {k: fit.config(*k, previous, True) for k in [(561, "sine")]+[(i, 1.) for i in range(561, 581)]}
    for k, cfg in configs.items():
        p = run.destination(cfg)
        if not (p/"data.npz").exists() or not (p/"fit.npz").exists():
            # Old local cache files are optional on a fresh clone.
            continue
        rec = run.one(cfg, load_only=True)
        assert rec["status"] == "ok" and not rec["nonfinite"]
        generated = design.generate(*k)
        saved = run.read(p/"data.npz")
        cov_diff = 0.
        for field in generated:
            # BLAS reduction order may change only the secondary variance summaries.
            if field in {"component_var_g", "component_var", "cov_term_g", "cov_term"}:
                np.testing.assert_allclose(generated[field], saved[field], rtol=0, atol=1e-14)
                cov_diff = max(cov_diff, float(np.max(np.abs(generated[field]-saved[field]))))
            else:
                np.testing.assert_array_equal(generated[field], saved[field], err_msg=field)
        assert rec["design_hash"] == fit.fingerprint(*(generated[field] for field in
                                                       ("X", "noise", "train_idx", "test_idx")))
        with np.load(p/"fit.npz") as z:
            assert z["trace"].shape == (2000,) and z["path_draws"].shape == (500,)
            assert np.isfinite(z["trace"]).all()
            np.testing.assert_allclose(z["path_draws"].mean(), rec["path_density"], atol=1e-7)
            np.testing.assert_array_equal(np.flatnonzero(rec["pip"] > .5)+1, rec["selected"])
            score = fit.recovery(generated["signal"][generated["test_idx"]], rec["pred_full"])
            np.testing.assert_allclose(score["r2"], rec["full_r2"], atol=1e-12)
            fields = set(z.files)
        seed, t = k
        row = dict(dgp="sine" if t == "sine" else "product", seed=seed,
                   archive=str(p.relative_to(ROOT).as_posix()), steps=2000, draws=500,
                   xi_stored=int("xi" in fields), max_abs_cov_summary_diff=cov_diff,
                   r2=rec["full_r2"], tpr=rec["tpr"],
                   fpr=rec["fpr"], path_density=rec["path_density"])
        archive_rows.append(row)
        if k in run.REFERENCES:
            old = run.read(DATA/(name(*k)+".npz"))
            assert old["revision"] == REVISION
            run.compare(name(*k), old, rec)
            for field in ("init_hash", "order_hash", "rng_hash", "end_rng_hash"):
                assert rec[field] == old[field], field
            if (p/"reference.npz").exists():
                reference = run.read(p/"reference.npz")
                assert reference["revision"] == REVISION
                run.compare(name(*k)+" stored", reference, rec)
            replay_rows.append(dict(dgp=row["dgp"], seed=seed, reference=REVISION, device=env["device"],
                                    torch=env["torch"], dtype=env["dtype"], threads=env["threads"],
                                    updates=old["updates"], warmup=300, draws=len(old["xi"]),
                                    old_r2=old["r2"], archive_r2=row["r2"], old_mse=old["mse"],
                                    archive_mse=rec["full_mse"], tpr=row["tpr"], fpr=row["fpr"],
                                    selected=" ".join(map(str, rec["selected"])),
                                    path_density=row["path_density"],
                                    max_abs_pred_diff=np.max(np.abs(old["prediction"]-rec["pred_full"])),
                                    max_abs_pip_diff=np.max(np.abs(old["pip"]-rec["pip"])),
                                    abs_path_diff=abs(old["path_density"]-row["path_density"]),
                                    same_data=1, same_init=1, same_order=1, same_rng_start=1,
                                    same_rng_end=1, same_selection=1))
    if archive_rows:
        table(DATA/"archives.csv", archive_rows)
    if replay_rows:
        table(OUT/"replay.csv", replay_rows)
    print("Archived endpoint fits checked", len(archive_rows), "including pinned comparisons", len(replay_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.worker:
        pinned_worker(args.worker, args.device)
        return

    import torch
    from experiments.bnn import run, fit
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    env = fit.software(args.device)
    print(env["torch"], env["hardware"], env["threads"], env["tf32"], flush=True)
    if not all((DATA/(name(*k)+".npz")).exists() for k in run.REFERENCES):
        fresh(run, env)
    for k in run.REFERENCES:
        with np.load(DATA/(name(*k)+".npz"), allow_pickle=False) as saved:
            config = json.loads(str(saved["config"]))
            current = fit.config(*k, dict(env, head=config["runtime"]["head"]), False)
            if fit.key(current) != fit.key(config):
                raise RuntimeError("Legacy replay has a different runtime or protocol")
    compare_archives(run, env)


if __name__ == "__main__":
    main()
