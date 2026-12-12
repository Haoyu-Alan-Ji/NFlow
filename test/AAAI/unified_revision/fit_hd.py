"""Train one p>n candidate for 800 epochs and retain the common recovery grid."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "test/AAAI/unified_camera_ready"))
import fit as core
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

EPOCHS = tuple(range(100, 801, 100))
WORK = ROOT / "data/ratflow/unified_revision/p_gt_n"
OLD = ROOT / "data/ratflow/unified_camera_ready/p_gt_n_search"


def save(path, obj):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    temp.replace(path)


def check_source():
    hashes = core.read(core.FINAL / "source_hashes.json")
    for module in ("model","framework","config","utils","metric","checkpoint_rule"):
        key = f"AAAI27_rebuttal_verified/Python/{module}.py"
        if core.digest(core.SNAP/key) != hashes[key]:
            raise ValueError(f"Archive changed: {key}")


def previous_fit(cfg):
    if cfg["seed"] != 400:
        return None
    for path in sorted(OLD.glob("*/rat/fit.json")):
        info = core.read(path)
        if all(info["config"].get(k) == cfg.get(k) for k in ("seed","setting","K","temperature",
               "learning_rate","stage_lengths","elbo_samples","checkpoint_statistic",
               "lr_stage_decay","lr_floor_fraction",*core.TRANSFORM)):
            return path.parent
    return None


def finalize(run, case_path):
    if (run/"fit.json").is_file():
        return
    case, out = core.read(case_path), core.read(run/"training_complete.json")
    for key in ("data_sha256","donor_parameters_sha256","seed","setting"):
        if case[key] != out[key]:
            raise ValueError(f"Final case differs from fitted input: {key}")
    ref = ROOT / case["reference"]
    if core.digest(ref) != case["reference_sha256"]:
        raise ValueError(f"R reference hash differs for {case_path}")
    out.update(reference_path=ref.relative_to(ROOT).as_posix(), reference_sha256=case["reference_sha256"],
               case_path=case_path.relative_to(ROOT).as_posix(), case_sha256=core.digest(case_path))
    save(run/"fit.json", out)


def fit(config_path, inputs_path, out):
    cfg, case = core.read(config_path), core.read(inputs_path)
    seed, candidate = cfg["seed"], out.parent.name
    if (case["setting"],case["seed"],cfg["setting"],cfg["method"]) != ("p_gt_n",seed,"p_gt_n","rat"):
        raise ValueError("Unexpected high-dimensional candidate inputs")
    if not (400<=seed<=409 and sum(cfg["stage_lengths"])==800 and cfg["elbo_samples"]==64):
        raise ValueError("Unexpected tuning design")
    if (out/"training_complete.json").is_file() or (out/"fit.json").is_file():
        raise FileExistsError(out)
    check_source()
    dpath, donor_path, donor_meta = (ROOT / case[k] for k in ("data","donor_parameters","donor_fit"))
    if core.digest(dpath)!=case["data_sha256"] or core.digest(donor_path)!=case["donor_parameters_sha256"]:
        raise ValueError("Input checksum mismatch")
    fitinfo = core.read(donor_meta)
    assert (fitinfo["setting"],fitinfo["seed"],fitinfo["method"]) == ("p_gt_n",seed,"mfvb")
    donor = dict(setting="p_gt_n",seed=seed,method="mfvb",parameter_path=str(donor_path),
                 parameter_sha256=case["donor_parameters_sha256"],fit_path=str(donor_meta),
                 fit_sha256=core.digest(donor_meta),data_sha256=case["data_sha256"])
    with np.load(dpath, allow_pickle=False) as z:
        data = dict(z)
    assert data["X"].shape == (100,500) and data["family"].item()=="gaussian"
    out.mkdir(parents=True,exist_ok=True)
    epoch_info = {}
    io_seconds = 0.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    class RetainedGrid(core.vi.SelectedState):
        def __setitem__(self, index, value):
            nonlocal io_seconds
            super().__setitem__(index, value)
            epoch = int(value["meta"]["epoch"])
            if epoch in EPOCHS:
                if epoch in epoch_info:
                    raise ValueError(f"Duplicate diagnostic at epoch {epoch}")
                start = time.perf_counter()
                path = out/f"epoch_{epoch:04d}"
                path.mkdir(exist_ok=True)
                torch.save(value["state"], path/"weights.pt")
                epoch_info[epoch] = int(index)
                io_seconds += time.perf_counter() - start

    # Add only bounded checkpoint storage. No extra evaluation, RNG draw or
    # floating-point operation is inserted into the optimizer.
    core.vi.SelectedState = RetainedGrid
    with threadpool_limits(1):
        start = time.perf_counter()
        draw_native, meta, trace, hist, native_state = core.stagewise(cfg,data,donor,out)
        wall = time.perf_counter()-start
        fit_peak = core.peak_mib()
        assert set(epoch_info)==set(EPOCHS) and trace.epoch.tolist()==list(range(1,801))
        # Recover the same native model and empirical hard-draw function created
        # by the unified runner, including its RNG seed and decoder.
        import inspect
        model = inspect.getclosurevars(draw_native).nonlocals["model"]
        old = previous_fit(cfg)
        if old is not None:
            original = core.read(old/"fit.json")
            assert original["data_sha256"]==case["data_sha256"] and original["donor_parameters_sha256"]==case["donor_parameters_sha256"]
            a = pd.read_csv(old/"trajectory.csv")
            np.testing.assert_allclose(a.negative_elbo,trace.negative_elbo,atol=1e-9,rtol=0)
            np.testing.assert_allclose(a.gradient_norm,trace.gradient_norm,atol=1e-9,rtol=0)
            assert original["selected_epoch"]==meta["selected_epoch"]
        trace.to_csv(out/"trajectory.csv",index=False)
        hist.to_csv(out/"checkpoints.csv",index=False)
        del native_state
        times = []
        for epoch in EPOCHS:
            loc = out/f"epoch_{epoch:04d}"
            state = torch.load(loc/"weights.pt",weights_only=True,map_location="cpu")
            model.load_state_dict(state)
            del state
            model.generative_model.set_tau(cfg["temperature"])
            before = time.perf_counter()
            beta, active, pip = draw_native()
            elapsed = time.perf_counter()-before
            times.append(elapsed)
            rss = core.peak_mib()
            assert beta.shape==active.shape==(5000,500) and np.isfinite(beta).all() and not beta[~active].any()
            np.testing.assert_array_equal(pip,active.mean(0))
            reused = None
            if old is not None and epoch==meta["selected_epoch"]:
                with np.load(old/"posterior.npz",allow_pickle=False) as prev:
                    for key, arr in (("B",beta),("A",active),("pip",pip)):
                        np.testing.assert_array_equal(prev[key],arr)
                shutil.copyfile(old/"posterior.npz",loc/"posterior.npz")
                reused = old.relative_to(ROOT).as_posix()
            else:
                np.savez_compressed(loc/"posterior.npz",B=beta,A=active,pip=pip)
            save(loc/"draw.json",dict(epoch=epoch, selected_checkpoint=epoch_info[epoch],
                 generation_seconds=elapsed, peak_RSS_MiB=rss, draws=5000, draw_seed=seed+130000,
                 posterior_sha256=core.digest(loc/"posterior.npz"), weights_sha256=core.digest(loc/"weights.pt"),
                 reused_identical_posterior_from=reused))
            del beta,active,pip
    meta.update(config=cfg, setting="p_gt_n",method="rat",seed=seed,candidate=candidate,
                K=cfg["K"],temperature=cfg["temperature"],learning_rate=cfg["learning_rate"],
                native_selected_epoch=meta.pop("selected_epoch"), native_selected_checkpoint=meta.pop("selected_checkpoint"),
                source_revision=core.vi.ARCHIVE_SHA, source_code_sha256={
                "revision_fit":core.digest(Path(__file__)), "unified_fit":core.digest(Path(core.__file__)),
                "framework":core.digest(Path(core.fw.__file__)), "model":core.digest(core.ARCHIVE/"Python/model.py")},
                training_epochs=800, checkpoint_grid=list(EPOCHS), selection_cutoff=.5,
                draws=5000, posterior_seed=seed+130000,decoder="hard s*I(u>t)",
                data_path=dpath.relative_to(ROOT).as_posix(), data_sha256=case["data_sha256"],
                donor_parameters_sha256=case["donor_parameters_sha256"], native_donor=donor,
                config_sha256=core.digest(config_path), fit_seconds=wall-io_seconds,
                fit_wall_seconds_including_tuning_checkpoint_io=wall,
                tuning_checkpoint_write_seconds=io_seconds, all_checkpoint_generation_seconds=sum(times),
                fit_peak_RSS_MiB=fit_peak,peak_RSS_MiB=core.peak_mib(),threads=1,device="cpu",
                torch_version=str(torch.__version__), old_pilot_reproduced=old.relative_to(ROOT).as_posix() if old else None)
    save(out/"training_complete.json",meta)
    if "reference_sha256" in case:
        finalize(out,inputs_path)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config",type=Path,required=True)
    cli.add_argument("--inputs",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    fit(args.config.resolve(),args.inputs.resolve(),args.out.resolve())
