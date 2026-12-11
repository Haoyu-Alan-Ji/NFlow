"""Hard posterior readouts at fixed epochs from three moderately sparse K=8 starts."""
import argparse
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.special import ndtri
import torch

from highdim import ROOT, archive_source, digest, readout
from logistic_native_fit import SOURCE, DRAWS, POSTERIOR_SEED, temperature, save_draws


OUTPUT = ROOT / "data/ratflow/logistic_skl_seed400"
PILOT = ROOT / "data/ratflow/logistic_selection_seed400/_pilots/stability_l1.npz"
PILOT_META = PILOT.parent.parent / "stability_l1_start/fit.json"
ARMS = ("sym_anneal", "pilot_anneal", "pilot_soft")
EPOCHS = (200, 500, 800)


@torch.no_grad()
def initialize(model, p, pilot):
    prob = np.full(p, .3)
    meta = {"initial_pip": "constant .3"}
    if pilot:
        record = json.loads(PILOT_META.read_text(encoding="utf-8-sig"))
        assert record["data_sha256"] == digest(SOURCE) and record["pilot_sha256"] == digest(PILOT)
        with np.load(PILOT, allow_pickle=False) as fitted:
            prob = .5 * prob + .5 * fitted["prob"]
        meta = dict(initial_pip=".5 * .3 + .5 * training subsample L1 inclusion frequency",
                    pilot_manifest=PILOT_META.relative_to(ROOT).as_posix(), pilot_sha256=digest(PILOT))
    sd = math.hypot(1., .5)
    t = -sd * ndtri(.3)
    base = model.q0
    base.loc.zero_()
    base.loc[p:2*p].copy_(torch.as_tensor(t + sd*ndtri(prob)))
    base.loc[-1] = t
    base.raw_log_scale.zero_()
    base.raw_log_scale[-1] = math.log(.5)
    return dict(**meta, initial_slab_mean=0., initial_slab_sd=1., initial_gate_sd=1.,
                initial_threshold_mean=t, initial_threshold_sd=.5)


def run(arm, build):
    with np.load(SOURCE, allow_pickle=False) as file:
        train = file["train"]
        x = torch.from_numpy(file["X"][train]).float()
        y = torch.from_numpy(file["y"][train]).float()
    torch.manual_seed(400)
    model = build(X=x, y=y, sigma2=1., tau=.7, family="logistic", beta_mode="sigmoid",
                  K_q=4, K_g=4, coupling_type="semantic", conditioner_type="mlp",
                  hidden_units=64, num_hidden_layers=2, scale_clip=2.)
    initializer = initialize(model, x.shape[1], arm != "sym_anneal")
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    torch.manual_seed(240400)
    meta = dict(method="rat", family="logistic", source_revision="31fb5f3", data_seed=400,
                label_seed=1391, split_seed=12345, training_rows=len(x), fit_intercept=False,
                dataset=SOURCE.relative_to(ROOT).as_posix(), data_sha256=digest(SOURCE),
                runner_sha256=digest(Path(__file__)), dgp="unscaled original Bernoulli logistic",
                prior="archived z ~ N(0,I) before the trainable generative flow",
                K=8, K_q=4, K_g=4, coupling="semantic", conditioner="mlp 2x64", scale_clip=2.,
                beta_mode="sigmoid", epochs=800, checkpoint_epochs=list(EPOCHS),
                checkpoint_rule="save three predetermined epochs", initialization_seed=400,
                training_seed=240400, optimizer="Adam", learning_rate=.0003, gradient_clip=3.,
                optimizer_betas=[.9,.999], lr_schedule="constant", elbo_samples=64,
                temperature_schedule="fixed .7" if arm=="pilot_soft" else
                    ".7 through epoch 100, geometric to .1 at epoch 500, then fixed .1",
                inference="hard", draws=DRAWS, posterior_seed=POSTERIOR_SEED,
                device="cpu", threads=torch.get_num_threads(), torch_version=str(torch.__version__),
                **initializer)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for epoch in range(1, EPOCHS[-1]+1):
        tau = .7 if arm == "pilot_soft" else temperature(epoch, True)
        model.generative_model.set_tau(tau)
        optimizer.zero_grad(set_to_none=True)
        loss = model.neg_elbo(64)
        if not torch.isfinite(loss):
            raise FloatingPointError((arm, epoch, loss.item()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
        optimizer.step()
        if epoch not in EPOCHS:
            continue
        name = f"bridge_{arm}_e{epoch}"
        dest = OUTPUT / name
        if dest.exists():
            raise FileExistsError(dest)
        with tempfile.TemporaryDirectory(dir=OUTPUT) as temporary:
            folder = Path(temporary)
            with torch.no_grad():
                b, a = readout(model, DRAWS, POSTERIOR_SEED)
                save_draws(folder / "posterior.npz", b, a)
            torch.save(model.state_dict(), folder / "selected.pt")
            record = dict(**meta, variant=name, selected_epoch=epoch, selected_tau=tau,
                          cumulative_seconds=time.perf_counter()-start, negative_elbo=loss.item())
            (folder / "fit.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")
            folder.rename(dest)
        print(f"{name}  draws={len(a)}  elapsed={record['cumulative_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", nargs="+", choices=ARMS)
    args = cli.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as src:
        archive_source(src)
        from Python.model import build_flow_vi
        for arm in args.arm:
            run(arm, build_flow_vi)
