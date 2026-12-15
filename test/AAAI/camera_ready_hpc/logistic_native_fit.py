"""Train donor-free RAT candidates on the fixed strong-signal logistic sample."""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.special import ndtri
import torch

from highdim import ROOT, archive_source, digest, readout


SOURCE = ROOT / 'data/ratflow/logistic_signal_scale_seed400/raw_scale.npz'
OUTPUT = ROOT / 'data/ratflow/logistic_selection_seed400'
CANDIDATES = {
    'rat_native_mid_k8': ('mid', 8, False, 800),
    'rat_native_sparse_k8': ('sparse', 8, False, 800),
    'rat_native_anneal_k8': ('sparse', 8, True, 800),
    'rat_native_anneal_k16': ('sparse', 16, True, 800),
    'rat_native_anneal_k32': ('sparse', 32, True, 800),
    'rat_native_laplace_k8': ('laplace', 8, False, 800),
    'rat_native_anneal_k8_long': ('sparse', 8, True, 2400),
}
POSTERIOR_SEED = 130400
DRAWS = 5000


@torch.no_grad()
def initialize(model, mode, x, y):
    base = model.q0
    p = x.shape[1]
    base.loc.zero_()
    if mode == 'mid':
        base.raw_log_scale.fill_(math.log(.5))
        return dict(initial_slab_sd=.5, initial_gate_sd=.5, initial_threshold_sd=.5,
                    initial_threshold_mean=0., initial_slab_and_gate_means=0.)
    # Shared threshold location corresponds to the dimension-dependent rate
    # under independent standard-normal gate latents and threshold SD .5.
    rate = 1 / math.sqrt(p)
    margin_sd = math.hypot(1., .5)
    t_mean = -margin_sd * ndtri(rate)
    base.raw_log_scale.zero_()
    base.raw_log_scale[-1] = math.log(.5)
    base.loc[-1] = t_mean
    meta = dict(initial_inclusion_rate=rate, initial_gate_sd=1., initial_threshold_sd=.5,
                initial_threshold_mean=t_mean, initial_slab_sd=1., initial_slab_and_gate_means=0.)
    if mode == 'laplace':
        # Coordinatewise null logistic expansion using only the training observations.
        xc = x - x.mean(0)
        event_rate = y.mean()
        info = event_rate * (1 - event_rate) * xc.square().sum(0)
        grad = xc.T @ (y - event_rate)
        log_bf = .5 * (grad.square() / (1 + info) - torch.log1p(info))
        prob = torch.sigmoid(log_bf + math.log(rate / (1-rate))).clamp(.01, .99)
        base.loc[:p] = grad / (1 + info)
        base.raw_log_scale[:p] = .5 * torch.log(1 - prob + prob / (1 + info))
        base.loc[p:2*p] = t_mean + margin_sd * torch.special.ndtri(prob)
        meta.update(initial_slab_sd='sqrt(1-prob+prob/(1+info))',
                    initial_slab_and_gate_means='training-only univariate null logistic Laplace scores',
                    initial_probability_bounds=[.01, .99])
    return meta


def save_draws(path, b, a):
    B, A = b.numpy(), a.numpy()
    assert B.shape == A.shape and len(B) == DRAWS and np.isfinite(B).all() and not np.any(B[~A])
    np.savez_compressed(path, B=B, A=A, pip=A.mean(axis=0))


def temperature(epoch, anneal):
    if not anneal or epoch >= 500:
        return .1
    progress = max(0., (epoch - 100) / 400.)
    return .7 * (.1 / .7) ** progress


def run(name, build):
    mode, depth, anneal, epochs = CANDIDATES[name]
    dest = OUTPUT / name
    if (dest / 'fit.json').exists():
        raise FileExistsError(dest)
    with np.load(SOURCE, allow_pickle=False) as d:
        i, j = d['train'], d['val']
        x = torch.as_tensor(d['X'][i], dtype=torch.float32)
        y = torch.as_tensor(d['y'][i], dtype=torch.float32)
        xv = torch.as_tensor(d['X'][j], dtype=torch.float64)
        yv = torch.as_tensor(d['y'][j], dtype=torch.float64)
    torch.manual_seed(400)
    model = build(X=x, y=y, sigma2=1., tau=temperature(0, anneal), family='logistic',
                  beta_mode='sigmoid', K_q=depth//2, K_g=depth//2, hidden_units=64,
                  num_hidden_layers=2, coupling_type='semantic', conditioner_type='mlp', scale_clip=2.)
    init = initialize(model, mode, x, y)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    torch.manual_seed(240400)
    start = time.perf_counter()
    history, best = [], None
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        out = Path(tmp)
        for epoch in range(epochs + 1):
            tau = temperature(epoch, anneal)
            model.generative_model.set_tau(tau)
            if epoch:
                optimizer.zero_grad(set_to_none=True)
                loss = model.neg_elbo(64)
                if not torch.isfinite(loss):
                    raise FloatingPointError((name, epoch, loss))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
                optimizer.step()
            if epoch % 50:
                continue
            b, a = readout(model, DRAWS, POSTERIOR_SEED)
            # The probability of the observed class, averaged over hard posterior draws.
            signed_logits = (2*yv[:, None]-1) * (xv @ b.double().T)
            val_nll = -torch.sigmoid(signed_logits).mean(1).log().mean().item()
            if not math.isfinite(val_nll):
                raise FloatingPointError((name, epoch, val_nll))
            pip = a.float().mean(0)
            history.append(dict(epoch=epoch, tau=tau, negative_elbo=loss.item() if epoch else None,
                                validation_nll=val_nll, expected_size=pip.sum().item(),
                                count_above_half=int((pip>.5).sum())))
            if not epoch:
                save_draws(out / 'initial_posterior.npz', b, a)
            elif best is None or val_nll < best[0]:
                best = (val_nll, epoch, copy.deepcopy(model.state_dict()))
        elapsed = time.perf_counter() - start
        model.load_state_dict(best[2])
        model.generative_model.set_tau(temperature(best[1], anneal))
        b, a = readout(model, DRAWS, POSTERIOR_SEED)
        save_draws(out / 'posterior.npz', b, a)
        torch.save(best[2], out / 'selected.pt')
        with (out/'trajectory.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        meta = dict(variant=name, method='rat', family='logistic', setting='raw_scale',
                    initialization=mode, source_revision='31fb5f3056c439b3b3e1e2246636fb0bb4fa69d0',
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    dataset=str(SOURCE.relative_to(ROOT)), data_sha256=digest(SOURCE), data_seed=400,
                    label_seed=1391, split_seed=12345, n=160, p=x.shape[1], train=len(x), validation=len(xv),
                    dgp='unscaled original coefficients; Bernoulli(expit(X beta)); intercept=0',
                    fit_intercept=False, prior='z ~ N(0,I) before the trained generative flow g_theta(z) = (s,u,t)',
                    K=depth, K_q=depth//2, K_g=depth//2, coupling='semantic', conditioner='mlp', width=64,
                    hidden_layers=2, scale_clip=2., beta_mode='sigmoid', epochs=epochs, elbo_samples=64,
                    initialization_seed=400, training_seed=240400, optimizer='Adam', learning_rate=.0003,
                    lr_schedule='constant', optimizer_betas=[.9,.999], gradient_clip=3.,
                    temperature_schedule=('tau=.7 through epoch 100, geometric to .1 at epoch 500, then fixed'
                                          if anneal else 'fixed .1'), selected_tau=temperature(best[1],anneal),
                    checkpoint_rule=f'minimum Bernoulli validation posterior-predictive NLL at epochs 50..{epochs}, every 50; earliest tie',
                    selected_epoch=best[1], validation_nll=best[0], initial_validation_nll=history[0]['validation_nll'],
                    initial_better=history[0]['validation_nll'] < best[0], posterior_seed=POSTERIOR_SEED,
                    validation_draws=DRAWS, validation_seed=POSTERIOR_SEED, draws=DRAWS, inference='hard',
                    device='cpu', torch_version=str(torch.__version__), threads=torch.get_num_threads(),
                    fit_seconds=elapsed, **init)
        (out/'fit.json').write_text(json.dumps(meta, indent=2, allow_nan=False), encoding='utf-8')
        out.rename(dest)
    print(f'{name} epoch={best[1]} validation={best[0]:.6f} initial={history[0]["validation_nll"]:.6f} elapsed={elapsed:.1f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', choices=list(CANDIDATES), nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as archive:
        archive_source(archive)
        from Python.model import build_flow_vi
        for candidate in args.candidate:
            run(candidate, build_flow_vi)
