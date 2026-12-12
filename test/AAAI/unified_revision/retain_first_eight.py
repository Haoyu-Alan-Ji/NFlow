"""Capture eligible seed-400 checkpoint weights on an explicitly requested exact replay."""
import argparse
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "test/AAAI/unified_camera_ready"))
import fit as core
import numpy as np
import pandas as pd
from Python import model as model_module
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook


def capture(setting):
    pilot = ROOT / "data/ratflow/unified_camera_ready"
    original = pilot / "runs" / setting / "seed_400" / "rat"
    if setting == "p_gt_n":
        raise ValueError("Use the dedicated high-dimensional study")
    fit = core.read(original / "fit.json")
    c = fit["config"]
    folder = ROOT / "data/ratflow/unified_revision/first_eight" / setting
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"capture.csv").exists():
        return
    hist_original = pd.read_csv(original/"checkpoints.csv")
    eligible = hist_original[hist_original.epoch >= c["checkpoint_min_epoch"]]
    epochs = set(eligible.epoch)
    if 800 not in epochs:
        raise ValueError("Terminal epoch absent from checkpoint schedule")
    case = core.read(pilot / "inputs" / setting / "case.json")
    donor = fit["native_donor"]
    for name in ("data","donor_parameters","reference"):
        assert core.digest(ROOT/case[name]) == fit[name+"_sha256"]
    with np.load(ROOT/case["data"], allow_pickle=False) as z:
        data = dict(z)
    # A post-update hook snapshots the same parameter tensors that the evaluator
    # subsequently sees. No extra random draws enter the optimization.
    original_build = model_module.build_flow_vi
    built = []
    def build(*args, **kwargs):
        m = original_build(*args, **kwargs)
        built.append(m)
        return m
    epoch = 0
    def save_epoch(optimizer, args, kwargs):
        nonlocal epoch
        epoch += 1
        if epoch in epochs:
            path = folder / f"epoch_{epoch:04}"
            path.mkdir(exist_ok=True)
            torch.save(built[0].state_dict(),path/"weights.pt")
    runner = core.binary if setting=="logistic_raw_scale" else core.stagewise
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.perf_counter()
    with patch.object(core, "build_flow_vi",build), patch.object(model_module,"build_flow_vi",build):
        hook=register_optimizer_step_post_hook(save_epoch)
        try:
            draw, replay, trace, hist, _ = runner(c, data, donor, folder)
        finally:
            hook.remove()
    wall=time.perf_counter()-start
    assert epoch==800 and len(built)==1 and replay["selected_epoch"]==fit["selected_epoch"]
    old_trace=pd.read_csv(original/"trajectory.csv")
    np.testing.assert_allclose(trace[old_trace.columns],old_trace,rtol=1e-12,atol=1e-10)
    np.testing.assert_allclose(hist.selection_value,hist_original.selection_value,rtol=1e-12,atol=1e-10)
    archived=pd.read_csv(folder.parent/"archived_checkpoints.csv")
    archived=archived[archived.setting.eq(setting)].set_index("epoch")
    records=[]
    for r in eligible.itertuples():
        path=folder/f"epoch_{r.epoch:04}"
        weight=path/"weights.pt"
        m=built[0]
        m.load_state_dict(torch.load(weight,weights_only=True,map_location="cpu"))
        m.generative_model.set_tau(c["temperature"])
        before=time.perf_counter()
        b,a,pip=draw()
        seconds=time.perf_counter()-before
        posterior=path/"posterior.npz"
        if r.epoch in archived.index:
            posterior=ROOT/archived.loc[r.epoch,"posterior"]
            with np.load(posterior,allow_pickle=False) as ref:
                for arr,key in [(b,"B"),(a,"A"),(pip,"pip" if "pip" in ref else "PIP")]:
                    np.testing.assert_array_equal(arr,ref[key])
        else:
            np.savez_compressed(posterior,B=b,A=a,pip=pip)
        records.append(dict(setting=setting,seed=400,epoch=r.epoch,
                   checkpoint_id=r.epoch//c["checkpoint_spacing"] if setting=="logistic_raw_scale" else r.ckpt_id,
                   weights=weight.relative_to(ROOT).as_posix(),posterior=posterior.relative_to(ROOT).as_posix(),
                   posterior_sha256=core.digest(posterior),full_fit_seconds=fit["fit_seconds"],
                   generation_seconds=seconds,capture_replay_wall_seconds=wall,data_sha256=fit["data_sha256"],
                   reference_sha256=fit["reference_sha256"]))
    temp=folder/"capture.tmp"
    pd.DataFrame(records).to_csv(temp,index=False)
    temp.replace(folder/"capture.csv")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("setting")
    capture(cli.parse_args().setting)
