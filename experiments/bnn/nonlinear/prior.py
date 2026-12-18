"""Prior-only diagnostics for the node thresholds. No responses or fitting."""
import argparse
import csv
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

import torch
import numpy as np

from Python.bnn.model import Decoder
from Python.bnn.train import initialize
from Python.bnn.thresholds import (BLOCK_SEED, LAYOUTS, closed_probability,
                                   configure, layout_for, no_path_probability,
                                   shapes, threshold)
from ..fit import ROOT, config, fingerprint, key, software
from ..run import DATA, read, save


LEVELS = (.5, 1., 3., 9., 19.)
SEED = 971583
SAMPLE = DATA / "nonlinear" / "prior"


def plan():
    # Reuse the uniform R=2 arm. The final three physical-coordinate arms
    # hold the input mean closure probability fixed at 0.75.
    for a in LEVELS:
        yield "base", BLOCK_SEED, a, 1., 1., "z"
        if a != 1:
            yield "base", BLOCK_SEED, a, a, 1., "z"
    for name in LAYOUTS[1:]:
        yield name, BLOCK_SEED, 1., 1., 1., "z"
    yield "blocks", BLOCK_SEED+1, 1., 1., 1., "z"
    for k in (2, 4, 12):
        yield "base", BLOCK_SEED, .75*k, 1., .25*k, "tau"


def avg(row, name, values):
    """One observation per joint draw. Shared nodes never inflate sample size."""
    v = values.double()
    row[name] = v.mean().item()
    row[name+"_se"] = v.std().item()/math.sqrt(len(v))


def first_column_joint(xi, layout, first_active, independent_tau):
    # V2 is independent of V1 and tau1. Reuse V2 to isolate the difference
    # between a shared threshold and an independent copy with the same law.
    v2 = xi[:, layout.J+1]
    tau1 = xi[:, layout.J+layout.G+layout.r[0]-1]
    return dict(open=first_active, shared=first_active & (v2 > tau1),
                independent=first_active & (v2 > independent_tau),
                both_closed=~first_active & (v2 <= tau1))


def beta_thresholds(z, a, b, general):
    if not general:
        return threshold(z, a)
    # In physical coordinates simulate Beta(a,b) by independent gammas.
    # Form the smaller probability directly, even when p rounds to one.
    x = torch.distributions.Gamma(a, 1.).sample((len(z),))
    y = torch.distributions.Gamma(b, 1.).sample((len(z),))
    t = torch.special.ndtri(torch.minimum(x, y)/(x+y))
    return torch.where(x <= y, t, -t).to(z.dtype)


def structural(dec, laws, draws, chunk=2048):
    """Integrate out U exactly. Its value does not enter any gate event."""
    lay = dec.layout
    a, b = torch.tensor([*laws, laws[lay.r[0]-1]], dtype=torch.float64).unbind(1)
    general = bool((b != 1).any())
    scratch = torch.zeros(chunk, lay.dim)
    pieces = []
    for i in range(0, draws, chunk):
        xi = scratch[:min(chunk, draws-i)]
        xi[:, lay.J:lay.J+lay.G].normal_()
        tau = beta_thresholds(torch.randn(len(xi), lay.R+1), a, b, general)
        xi[:, -lay.R:] = tau[:, :-1]
        ev = dec.events(xi)
        row = first_column_joint(xi, lay, ev["active"][:, 0], tau[:, -1])
        counts = []
        for j, gates in enumerate(dec.by_layer(ev["gate"])):
            count = (gates > 0).sum(1)
            counts.append(count)
            row[f"count{j}"] = count
            row[f"closed{j}"] = count == 0
            row[f"gate{j}"] = gates.mean(1)
            row[f"gate2_{j}"] = gates.square().mean(1)
        row["no_path"] = torch.stack(counts, 1).eq(0).any(1)
        row["density"] = math.prod(counts)/math.prod(lay.widths[:-1])
        pieces.append(row)
    return {k: torch.cat([p[k] for p in pieces]) for k in pieces[0]}


def paired_forward(dec, x, xi):
    """Evaluate paired X_i, xi_i only. Also count routes with positive ReLUs."""
    gates = dec.by_layer(dec.events(xi)["gate"])
    slab = dec._slabs(xi)
    h = x
    alive = (gates[0] > 0).any(1)
    for l, (_, bias) in enumerate(dec.layout.blocks):
        h = torch.bmm(dec._weights(slab, l), (h*gates[l]).unsqueeze(2)).squeeze(2)
        h = h + slab[:, bias]
        if l+1 < len(gates):
            h = torch.relu(h)
            alive &= ((h > 0) & (gates[l+1] > 0)).any(1)
    return h[:, 0], alive


def predictive(model, prior_decoder, laws, draws, chunk=512):
    """Prior and untrained q, conditional on a single fixed CPU initialization."""
    lay = model.layout
    a, b = torch.tensor(laws, dtype=torch.float64).unbind(1)
    general = bool((b != 1).any())
    probe = model.q0.sample(8)
    torch.testing.assert_close(model.flow(probe), probe, atol=0, rtol=0)
    rows = []
    for i in range(0, draws, chunk):
        n = min(chunk, draws-i)
        x = torch.rand(n, lay.widths[0])*5-2.5
        xi = torch.randn(n, lay.dim)
        xi[:, -lay.R:] = beta_thresholds(xi[:, -lay.R:], a, b, general)
        row = {}
        for label, dec, sample in (("prior", prior_decoder, xi),
                                   ("init", model.decoder, model.q0.sample(n))):
            y, alive = paired_forward(dec, x, sample)
            if i == 0:
                ref = dec(x[:8], sample[:8]).diagonal()
                torch.testing.assert_close(y[:8], ref, atol=1e-4, rtol=1e-4)
            row[label+"_signal"] = y
            row[label+"_relu_path"] = alive
        rows.append(row)
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def summarize(cfg, gates, pred):
    a, b = cfg["a_in"], cfg["b_in"]
    beta = dict(a_in=a, b_in=b, a_hid=cfg["a_hid"])
    layout = layout_for(cfg["layout"], seed=cfg["shuffle"])
    laws = shapes(layout, **beta)
    row = {k: cfg[k] for k in ("layout", "shuffle", "a_in", "a_hid", "b_in", "coordinate",
                               "draws", "predictive_draws")}
    row.update(R=layout.R, dim=layout.dim)
    truth = dict(open=b/(a+b), shared=b*(b+1)/((a+b)*(a+b+1)),
                 independent=(b/(a+b))**2, both_closed=a*(a+1)/((a+b)*(a+b+1)),
                 no_path=no_path_probability(layout, **beta))
    for l in range(3):
        truth[f"closed{l}"] = closed_probability(layout, laws, [l])
    for k, v in gates.items():
        avg(row, k, v)
        if k in truth:
            p = row[k+"_analytic"] = truth[k]
            # Use the analytic Bernoulli SE for this check, not an estimated
            # zero SE for an unobserved rare event.
            se = math.sqrt(p*(1-p)/len(v))
            if abs(row[k]-p) > 6*se + 1/len(v):
                raise ValueError(f"{k} misses its prior law: {row[k]} vs {p}")
    row["count0_sd"] = gates["count0"].double().std().item()
    for k, v in pred.items():
        avg(row, k, v)
        if k.endswith("signal"):
            # Delta-method SE of the predictive standard deviation.
            x = v.double()
            sd = row[k+"_sd"] = x.std().item()
            row[k+"_sd_se"] = (x-x.mean()).square().std().item()/(2*sd*math.sqrt(len(x)))
    return row


@torch.no_grad()
def sample(cfg, path):
    tic = time.perf_counter()
    layout = layout_for(cfg["layout"], seed=cfg["shuffle"])
    beta = {k: cfg[k] for k in ("a_in", "a_hid", "b_in")}
    laws = shapes(layout, **beta)
    model = initialize(torch.zeros(1, layout.widths[0]), torch.zeros(1), layout,
                       cfg["init_seed"], **cfg["model"])
    configure(model, **beta, coordinate=cfg["coordinate"])
    dec = Decoder(layout)
    torch.manual_seed(cfg["gate_seed"])
    gates = structural(dec, laws, cfg["draws"])
    torch.manual_seed(cfg["pred_seed"])
    pred = predictive(model, dec, laws, cfg["predictive_draws"])
    row = summarize(cfg, gates, pred)
    row["parameters"] = sum(p.numel() for p in model.parameters())
    row["seconds"] = time.perf_counter()-tic
    save(path, config=json.dumps(cfg, sort_keys=True), summary=json.dumps(row),
         r=np.asarray(layout.r), order_hash=fingerprint(model.flow.orderings.numpy()),
         initial_loc=model.q0.loc.detach().numpy(), **{k: v.numpy() for k, v in pred.items()})
    return row


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = [r for r in rows if r["layout"]=="base" and r["a_hid"]==1 and r["coordinate"]=="z"]
    all_layers = [r for r in rows if r["layout"]=="base" and r["a_hid"]==r["a_in"]
                  and r["coordinate"]=="z"]
    layouts = [r for r in rows if r["a_in"]==r["a_hid"]==r["b_in"]==1 and r["shuffle"]==BLOCK_SEED]
    n, m = rows[0]["draws"], rows[0]["predictive_draws"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), constrained_layout=True)
    colors = ("#18598c", "#b24738", "#158073")

    def series(ax, data, k, label, color):
        x = range(len(data))
        ax.errorbar(x, [r[k] for r in data], yerr=[1.96*r[k+"_se"] for r in data],
                    color=color, marker="o", markersize=4, label=label, capsize=3)

    for ax, title in zip(axes.flat, ("A    Prior opening probability", "B    Prior disconnection",
                                    "C    Prior input gate amplitude", "D    Prior path availability")):
        ax.set_title(title, loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_xticks(range(len(LEVELS)), [f"{v:g}" for v in LEVELS])
        ax.set_xlabel("Input closure shape a")
    a, b, c, d = axes.flat
    for k, label, color in zip(("open", "shared", "independent"),
                               ("One input", "Both, shared", "Both, independent"), colors):
        series(a, main, k, label, color)
    series(b, main, "no_path", "Hidden a = 1", colors[0])
    series(b, all_layers, "no_path", "Hidden a = input a", colors[1])
    series(c, main, "gate0", "Mean", colors[0])
    series(c, main, "gate2_0", "Second moment", colors[1])
    for ax in (a, b, c):
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False)
    d.set_xticks(range(len(layouts)), [r["layout"]+"\n"+str(r["R"]) for r in layouts])
    d.set_xlabel("Threshold sharing and R, all closure shapes = 1")
    d.set_ylim(.75, 1.01)
    d.errorbar(range(len(layouts)), [1-r["no_path"] for r in layouts],
               yerr=[1.96*r["no_path_se"] for r in layouts], capsize=3, fmt="o",
               color=colors[0], label="Structural")
    d.errorbar(range(len(layouts)), [r["prior_relu_path"] for r in layouts],
               yerr=[1.96*r["prior_relu_path_se"] for r in layouts], capsize=3, fmt="s",
               color=colors[1], label="Also positive ReLUs")
    d.legend(frameon=False, loc="lower right")
    fig.suptitle(f"Independent prior draws    |    {n:,} gate vectors, {m:,} networks with random X"
                 "    |    ±1.96 MCSE", fontsize=13)
    target = ROOT / "figures/bnn/nonlinear/prior.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", default=100_000, type=int)
    parser.add_argument("--predictive", default=8192, type=int)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    env = software("cpu")
    for path in (Path(__file__), ROOT/"Python/bnn/thresholds.py"):
        env["source_sha256"][path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    # A plot or table edit need not change the Monte Carlo samples.
    source = "".join(inspect.getsource(f) for f in (first_column_joint, beta_thresholds,
                     structural, paired_forward, predictive, avg, summarize, sample))
    hashes = dict(env["source_sha256"], sampling=hashlib.sha256(source.encode()).hexdigest())
    del hashes[Path(__file__).relative_to(ROOT).as_posix()]
    base = config(561, 1., env, False)
    jobs = []
    for name, shuffle, a, h, b, coord in plan():
        cfg = dict(layout=name, shuffle=shuffle, a_in=a, a_hid=h, b_in=b, coordinate=coord,
                   widths=[200, 20, 20, 1], model=base["model"], init_seed=base["fit_seed"],
                   gate_seed=SEED, pred_seed=SEED+1, draws=args.draws,
                   predictive_draws=args.predictive, runtime=env,
                   X="one independent U(-2.5,2.5)^200 row per network, no observation noise",
                   init="CPU jitter conditional on one initialization, identity IAF")
        sample_cfg = dict(cfg, runtime=dict(env, source_sha256=hashes))
        jobs.append((cfg, SAMPLE/(key(sample_cfg)[:20]+".npz")))
    pending = sum(not path.exists() for _, path in jobs)
    print(f"Prior samples: planned {len(jobs)}, cached {len(jobs)-pending}, pending {pending}", flush=True)
    if args.check:
        return
    rows = []
    for cfg, path in jobs:
        if path.exists() or args.summary:
            row = json.loads(read(path)["summary"])
        else:
            row = sample(cfg, path)
            print(f"{row['layout']} a=({row['a_in']},{row['a_hid']}) b={row['b_in']} "
                  f"no path {row['no_path']:.5f} ({row['no_path_analytic']:.5f}), "
                  f"{row['seconds']:.2f}s", flush=True)
        rows.append(row)
    target = ROOT / "results/bnn/nonlinear/prior.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)


if __name__ == "__main__":
    main()
