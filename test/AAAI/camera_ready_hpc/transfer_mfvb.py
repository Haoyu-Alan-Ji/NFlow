"""Initialize the archived traditional MFVB optimizer from a standard RAT fit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch

from seed400_paths import PREFLIGHT, ROOT, WITHDRAWN_PREFLIGHT

WITHDRAWN = WITHDRAWN_PREFLIGHT
OUT = ROOT / "data/ratflow/initialization_transfer_seed400"
SETTINGS = ("baseline", "rho025", "rho050", "rho075", "weak_signal", "low_snr",
            "p_gt_n", "poisson", "boston", "gse32448", "logistic")
sys.path.insert(0, str(PREFLIGHT / "config"))
from vi_fit import archive_source


def relative(path):
    return path.relative_to(ROOT).as_posix()


def rat_moments(path):
    with np.load(path, allow_pickle=False) as draw:
        b = draw["B"].astype(float)
        a = b != 0
        np.testing.assert_array_equal(a, draw["A"])
        np.testing.assert_allclose(a.mean(axis=0), draw["pip"], rtol=0, atol=1e-8)
    if len(b) != 5000 or not np.isfinite(b).all():
        raise ValueError("Expected 5,000 finite standard RAT draws")
    n = a.sum(axis=0)
    mean = np.zeros(b.shape[1])
    sd = np.zeros_like(mean)
    for j in np.flatnonzero(n):
        values = b[a[:,j],j]
        mean[j] = values.mean()
        sd[j] = values.std(ddof=0)
    return dict(active_count=n, raw_phi=n/len(b), raw_mu=mean, raw_sd=sd)


def initialize_optimizer(params, moments):
    logits, mean, logsd = params
    n = moments["active_count"]
    phi = moments["raw_phi"]
    native_phi = torch.sigmoid(logits.detach()).numpy().copy()
    if logits.numel() != len(phi) or torch.any(mean.detach() != 0):
        raise ValueError("Unexpected archived optimizer parameters")
    positive = n > 0
    estimable_sd = (n > 1) & (moments["raw_sd"] > 0)
    # Keep the native optimizer values whenever a conditional moment is undefined.
    # The empirical PIP of an all-active coordinate needs a finite logit.
    interior = np.minimum(phi[positive], 1.0 - 1e-12)
    with torch.no_grad():
        logits[positive] = torch.from_numpy(np.log(interior) - np.log1p(-interior))
        mean[positive] = torch.from_numpy(moments["raw_mu"][positive])
        logsd[estimable_sd] = torch.from_numpy(np.log(moments["raw_sd"][estimable_sd]))
    new_phi = torch.sigmoid(logits.detach()).numpy().copy()
    np.testing.assert_allclose(new_phi[positive], phi[positive], atol=1.1e-12, rtol=0)
    np.testing.assert_array_equal(new_phi[~positive], native_phi[~positive])
    moments.update(initial_phi=new_phi, initial_mu=mean.detach().numpy().copy(),
                   initial_sd=torch.exp(logsd.detach()).numpy().copy())
    return dict(no_active_indices=np.flatnonzero(~positive).tolist(),
                sd_default_indices=np.flatnonzero(~estimable_sd).tolist(),
                unit_pip_indices=np.flatnonzero(phi==1).tolist(),
                index_base=0, conditional_sd_ddof=0, unit_pip_finite_value=1-1e-12,
                missing_moments="Zero active: retain all three native MFVB defaults. "
                                "Positive count with zero or undefined spread: retain only the native SD.")


def posterior(fit, n, seed):
    rng = np.random.default_rng(seed)
    phi = fit["pip"]
    active = rng.random((n, len(phi))) < phi
    b = (active * rng.normal(fit["mean_active"], fit["sd_active"], size=active.shape)).astype(np.float32)
    return dict(B=b, A=active, pip=phi)


def fit_one(setting):
    from rebuttal27.mfvb import fit_mfvb

    archive = WITHDRAWN if setting == "logistic" else PREFLIGHT
    source = archive / "vi" / setting
    rat_file = source / "rat_5000.npz"
    mfvb_file = source / "mfvb_5000.npz"
    data_file = archive / "config/data" / f"{setting}.npz"
    old = json.loads((source/"mfvb.json").read_text(encoding="utf-8-sig"))
    assert old["threads"] == torch.get_num_threads() == 8
    n = old.get("draws_extended",old["draws"])
    seed = old.get("extended_seed",old.get("posterior_seed"))
    assert (old["seed"],old["split_seed"],n,seed)==(400,12345,5000,130400)
    with np.load(data_file, allow_pickle=False) as data:
        tr = data["train"]
        X, y = data["X"][tr], data["y"][tr]
        family, sigma2 = str(data["family"]), float(data["sigma2"])
    options = dict(family=family, sigma2=sigma2, seed=old["seed"], epochs=old["epochs_requested"],
                   lr=old["learning_rate"], draws=0, slab_var=old["slab_prior_initial_var"],
                   slab_mode=old["slab_mode"], restarts=old["restarts"])
    assert options["restarts"]==1
    base_meta = dict(setting=setting, method="mfvb", family=family, seed=options["seed"],
                     split_seed=old["split_seed"], draws=n, draw_seed=seed, threads=8, device="cpu",
                     epochs=options["epochs"], learning_rate=options["lr"], restarts=options["restarts"],
                     optimizer=old["optimizer"], initial_slab_variance=options["slab_var"],
                     slab_mode=options["slab_mode"], input_file=relative(data_file),
                     input_sha256=hashlib.sha256(data_file.read_bytes()).hexdigest(),
                     source_revision=old["source_revision"], source_metadata=relative(source/"mfvb.json"),
                     final_E_steps=10 if family=="gaussian" else 0,
                     checkpoint_rule=("Final ELBO after terminal E step" if family=="gaussian"
                                      else "Best training negative variational bound"))
    for arm in ("standard_mfvb","rat_to_mfvb"):
        dest = OUT/setting/arm
        if (dest/"fit.json").is_file():
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
            stage = Path(staging)
            started = time.perf_counter()
            info = dict(base_meta, arm=arm)
            if arm=="standard_mfvb":
                fit = fit_mfvb(X, y, **options)
                draw = posterior(fit, n, seed)
                with np.load(mfvb_file,allow_pickle=False) as expected:
                    for key, arr in draw.items():
                        np.testing.assert_array_equal(arr, expected[key])
                info.update(initialization="Native MFVB initialization", posterior_file=relative(mfvb_file),
                            exact_replay=True, fit_parameters=relative(source/"mfvb.parameters.npz"))
            else:
                moments = rat_moments(rat_file)
                original_adam = torch.optim.Adam
                calls = []

                def adam_from_rat(params, *args, **kwargs):
                    # Both archived branches construct Adam once, after creating their
                    # own logits, means and log SDs. The remainder of the solver is untouched.
                    params = list(params)
                    calls.append(initialize_optimizer(params, moments))
                    return original_adam(params, *args, **kwargs)

                with patch.object(torch.optim, "Adam", adam_from_rat):
                    fit = fit_mfvb(X, y, **options)
                if len(calls)!=1:
                    raise RuntimeError("Expected exactly one MFVB initialization")
                draw = posterior(fit, n, seed)
                if not np.isfinite(draw["B"]).all():
                    raise FloatingPointError("Nonfinite MFVB posterior")
                np.savez_compressed(stage/"initial_parameters.npz", **moments)
                np.savez_compressed(stage/"parameters.npz", **{k:fit[k] for k in ("pip","mean_active","sd_active")})
                np.savez_compressed(stage/"posterior.npz", **draw)
                info.update(calls[0], initialization="Standard RAT hard-draw active conditional moments",
                            rat_source=relative(rat_file), rat_sha256=hashlib.sha256(rat_file.read_bytes()).hexdigest(),
                            posterior_file=relative(dest/"posterior.npz"), fit_parameters=relative(dest/"parameters.npz"))
            info.update(em_iterations=int(fit["em_iterations"]), fitted_slab_variance=float(fit["slab_prior_var"]),
                        neg_elbo_bound=float(fit["neg_elbo_bound"]), elapsed_seconds=time.perf_counter()-started)
            (stage/"fit.json").write_text(json.dumps(info, indent=2, allow_nan=False),encoding="utf-8")
            os.rename(stage,dest)
        print(setting,arm,"completed",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", nargs="+", choices=SETTINGS)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        archive_source(directory)
        from rebuttal27.runner import set_threads
        set_threads(8)
        for setting in args.settings:
            fit_one(setting)
