"""Train the archived binary MFVB and initialize RAT on the raw-scale seed-400 data."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from highdim import readout
from transfer_mfvb import posterior
from transfer_rat import ROOT, archive_source, relative, transfer


DATA = ROOT / "data/ratflow/logistic_signal_scale_seed400/raw_scale.npz"
OUT = ROOT / "data/ratflow/logistic_selection_seed400"
DONOR = OUT / "mfvb_raw_standard"
ARMS = {
    "rat_mfvb_full_k8": ("mfvb_to_rat", 8, .1),
    "rat_mfvb_gate_k8": ("support_only", 8, .1),
    "rat_mfvb_full_k16": ("mfvb_to_rat", 16, .1),
    "rat_mfvb_full_k8_tau003": ("mfvb_to_rat", 8, .03),
}


def dump(path, material):
    path.write_text(json.dumps(material, indent=2, allow_nan=False), encoding="utf-8")


def predict_nll(x, y, b):
    signed = (2 * y.double() - 1)[:, None] * (x.double() @ b.double().T)
    with torch.no_grad():
        logp = torch.nn.functional.logsigmoid(signed)
        return float(-(logp.logsumexp(1) - np.log(b.shape[0])).mean())


def fit_donor(train, valid, common):
    from rebuttal27.mfvb import fit_mfvb

    if (DONOR / "fit.json").is_file():
        return
    x, y = train
    started = time.perf_counter()
    fit = fit_mfvb(x.numpy(), y.numpy(), family="logistic", epochs=700, lr=.035,
                   sigma2=1., seed=400, draws=0, slab_var=1., slab_mode="fixed", restarts=1)
    params = {k: fit[k] for k in ("pip", "mean_active", "sd_active")}
    draw = posterior(params, 5000, 130400)
    validation = predict_nll(*valid, torch.from_numpy(posterior(params, 1024, 150400)["B"]))
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp) / DONOR.name
        dest.mkdir()
        np.savez_compressed(dest / "parameters.npz", **params)
        # All candidate posterior files store empirical PIPs from 5,000 draws.
        draw["pip"] = draw["A"].mean(0)
        np.savez_compressed(dest / "posterior.npz", **draw)
        meta = dict(common, method="mfvb", variant=DONOR.name, role="donor",
                    epochs=700, learning_rate=.035, optimizer="Adam", slab_variance=1.,
                    prior="Beta(1,1) inclusion probability and unit normal slab",
                    logistic_bound="Jaakkola-Jordan", checkpoint_rule="minimum training negative bound",
                    validation_nll=validation, validation_seed=150400, validation_draws=1024,
                    neg_elbo_bound=float(fit["neg_elbo_bound"]), fit_seconds=time.perf_counter()-started)
        dump(dest / "fit.json", meta)
        dest.rename(DONOR)
    print(DONOR.name, "validation", validation, "selected", int((params["pip"] > .5).sum()), flush=True)


def save_readout(path, model):
    b, a = readout(model, 5000, 130400)
    B, A = b.numpy(), a.numpy()
    if B.shape != (5000, 100) or not np.isfinite(B).all() or not np.array_equal(B != 0, A):
        raise ValueError("Invalid hard posterior")
    np.savez_compressed(path, B=B, A=A, pip=A.mean(0))


def fit_rat(name, train, valid, common):
    from Python import framework as fw

    if (OUT / name / "fit.json").is_file():
        return
    component, depth, tau = ARMS[name]
    fw.set_all_seeds(400)
    x, y = train
    model = fw.build_flow_vi(X=x, y=y, sigma2=1., tau=tau, family="logistic",
                             beta_mode="sigmoid", K_q=depth//2, K_g=depth//2,
                             coupling_type="semantic", conditioner_type="mlp",
                             hidden_units=64, num_hidden_layers=2)
    initialization = transfer(model, DONOR / "parameters.npz", component)
    torch.manual_seed(240400)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0002)
    best = None
    history = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp) / name
        dest.mkdir()
        for epoch in range(301):
            if epoch:
                optimizer.zero_grad(set_to_none=True)
                loss = model.neg_elbo(64)
                if not torch.isfinite(loss):
                    raise ValueError(f"{name}: nonfinite loss at {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
                optimizer.step()
            if epoch % 25:
                continue
            b, a = readout(model, 1024, 150400)
            nll = predict_nll(*valid, b)
            history.append(dict(epoch=epoch, validation_nll=nll,
                                selected_size=int((a.double().mean(0)>.5).sum()),
                                train_negative_elbo=float(loss.detach()) if epoch else None))
            if epoch == 0:
                save_readout(dest / "initial_posterior.npz", model)
            elif best is None or nll < best[0]:
                best = (nll, epoch, copy.deepcopy(model.state_dict()))
        model.load_state_dict(best[2])
        save_readout(dest / "posterior.npz", model)
        torch.save(best[2], dest / "selected.pt")
        with (dest / "trajectory.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        meta = dict(common, **initialization, method="rat", role="trained", variant=name,
                    K=depth, K_q=depth//2, K_g=depth//2, beta_mode="sigmoid",
                    coupling_type="semantic", conditioner_type="mlp", hidden_units=64,
                    num_hidden_layers=2, prior="independent standard normal s,u,t",
                    temperature=tau, tau_start=tau, tau_end=tau, annealing=False,
                    optimizer="Adam", learning_rate=.0002, warmup=0, elbo_samples=64,
                    grad_clip=3., training_seed=240400, optimizer_betas=[.9,.999],
                    epochs=300, checkpoint_interval=25, validation_seed=150400,
                    validation_draws=1024, validation_nll=best[0], selected_epoch=best[1],
                    epoch_zero_validation_nll=history[0]["validation_nll"],
                    epoch_zero_preferred=history[0]["validation_nll"]<=best[0],
                    checkpoint_rule="Minimum hard Bernoulli validation NLL among positive epochs; epoch 0 separately saved.",
                    fit_seconds=time.perf_counter()-started)
        dump(dest / "fit.json", meta)
        dest.rename(OUT / name)
    print(name, "epoch0", history[0]["validation_nll"], "trained", best[:2], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="*", metavar="ARM",
                        help="One or more of " + ", ".join(["donor", *ARMS]) + "; default is all.")
    opts = parser.parse_args()
    if set(opts.arms).difference(["donor", *ARMS]):
        parser.error("Unknown arm: " + ", ".join(sorted(set(opts.arms).difference(["donor", *ARMS]))))
    torch.set_num_threads(2)
    with np.load(DATA, allow_pickle=False) as z:
        def split(indices):
            return tuple(torch.as_tensor(z[key][indices], dtype=torch.float32) for key in ("X", "y"))
        train, valid = split(z["train"]), split(z["val"])
    common = dict(input_file=relative(DATA), input_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                  source_revision="31fb5f3", runner=relative(Path(__file__).resolve()),
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  setting="logistic", family="logistic", dgp="original raw coefficient scale",
                  seed=400, split_seed=12345, train=96, validation=32, test=32, n=160, p=100,
                  standardization="as frozen in input", intercept=False, draws=5000, posterior_seed=130400,
                  inference="hard", device="cpu", threads=2, torch_version=str(torch.__version__))
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive_source(tmp)
        fit_donor(train, valid, common)
        for name in opts.arms or ARMS:
            if name != "donor":
                fit_rat(name, train, valid, common)


if __name__ == "__main__":
    main()
