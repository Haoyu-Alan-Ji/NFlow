"""CPU prior and initial-q sensitivity to hidden activation and width, without fitting."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from Python.bnn.model import Decoder
from Python.bnn.thresholds import layout_for, no_path_probability
from Python.bnn.train import initialize
from ..fit import ROOT, config, software
from ..run import DATA, read, save
from .activation import use_tanh
from .prior import SEED, avg


TARGET = DATA / "nonlinear" / "capacity.npz"
BASELINE = ROOT / "results/bnn/nonlinear/prior.csv"
ARMS = (("relu", 20), ("tanh", 20), ("relu", 40))
N = 8192


def settings():
    with BASELINE.open(encoding="utf-8") as f:
        base, = [r for r in csv.DictReader(f) if r["layout"] == "base" and
                 r["coordinate"] == "z" and float(r["a_in"]) == float(r["a_hid"]) == 1]
    if int(base["predictive_draws"]) != N:
        raise ValueError("The original prior check must use 8192 predictive draws")
    env = software("cpu")
    for path in (Path(__file__), Path(__file__).with_name("activation.py"),
                 Path(__file__).with_name("prior.py"), ROOT/"Python/bnn/thresholds.py"):
        env["source_sha256"][path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    cfg = config(561, 1., env, False)
    return dict(runtime=env, arms=ARMS, model=cfg["model"], init_seed=cfg["fit_seed"],
                draw_seed=SEED+1, wide_seed=SEED+2, draws=N, chunk=512,
                X="one shared independent Uniform(-2.5,2.5)^200 row per draw, no noise",
                layout="base R=2, standard normal U,V,tau, normalized-ReQU scale 1",
                effective="gate > 0 and ReLU > 0 or abs(tanh) <= .99 on both hidden layers",
                init="One fixed CPU jitter per width. init_full is all-on warmup, init uses gates.",
                reference={k: float(base[k]) for k in ("prior_signal_sd", "init_signal_sd",
                                                       "prior_relu_path", "init_relu_path")})


def diagnostics(dec, x, xi, all_on):
    # Read each output with the actual decoder. Its input matrix is shared
    # across draws, so take the diagonal of small batches for matched X_i.
    pred = torch.cat([dec(xx, zz, force_all_on=all_on).diagonal()
                      for xx, zz in zip(x.split(32), xi.split(32))])
    gates = dec.events(xi)["gate"]
    layers = dec.by_layer(torch.ones_like(gates) if all_on else gates)
    counts = [(g > 0).sum(1) for g in layers]
    paths = math.prod(counts)
    out = dict(signal=pred, path=paths>0, paths=paths,
               density=paths/math.prod(dec.layout.widths[:-1]),
               **{f"active{i}": n for i, n in enumerate(counts)})
    h = x
    usable = counts[0]
    slab = dec._slabs(xi)
    for i, (_, bias) in enumerate(dec.layout.blocks):
        pre = torch.bmm(dec._weights(slab, i), (h*layers[i]).unsqueeze(2)).squeeze(2)
        pre = pre + slab[:, bias]
        if i == len(layers)-1:
            torch.testing.assert_close(pre[:, 0], pred, rtol=2e-4, atol=5e-4)
            break
        if getattr(dec, "activation", "relu") == "tanh":
            h = torch.tanh(pre)
            off = h.abs() > .99
        else:
            h = torch.relu(pre)
            off = h == 0
        responsive = (~off & (layers[i+1] > 0)).sum(1)
        usable = usable * responsive
        out[f"off{i+1}"] = off.float().mean(1)
        out[f"responsive{i+1}"] = responsive
        for role, value in (("pre", pre), ("post", h)):
            out[f"{role}{i+1}"] = value.mean(1)
            out[f"{role}{i+1}_second"] = value.square().mean(1)
    out.update(usable=usable>0, usable_paths=usable)
    return out


def summarize(arm, phase, model, samples):
    activation, width = arm
    layout = model.layout
    row = dict(activation=activation, width=width, phase=phase, J=layout.J, dim=layout.dim,
               parameters=sum(p.numel() for p in model.parameters()))
    if phase == "prior":
        # Input threshold independent of the common threshold of both hidden
        # layers. Each particular route is open with probability (1/2)(1/3).
        row.update(expected_paths=200*width**2/6, expected_open_hidden=width/2,
                   expected_nonempty=1-no_path_probability(layout))
    for k in samples:
        avg(row, k, samples[k])
    for i in (1, 2):
        for prefix in ("pre", "post"):
            k = f"{prefix}{i}"
            row[k+"_var"] = row[k+"_second"] - row[k]**2
    y = samples["signal"].double()
    sd = row["signal_sd"] = y.std().item()
    row["signal_sd_se"] = (y-y.mean()).square().std().item()/(2*sd*math.sqrt(len(y)))
    return row


@torch.no_grad()
def run(cfg):
    # Replay the original 20-unit draws once to recover previously unrecorded
    # layer moments and pair ReLU and tanh exactly. The wider model reuses X
    # and has its own draw stream because U and V change dimension.
    models = {}
    decoders = {}
    for arm in ARMS:
        act, w = arm
        layout = layout_for("base", (200, w, w, 1))
        model = initialize(torch.zeros(1, 200), torch.zeros(1), layout,
                           cfg["init_seed"], **cfg["model"])
        decoders[arm] = Decoder(layout)
        if act == "tanh":
            use_tanh(decoders[arm])
        models[arm] = model
    narrow, wide = models[ARMS[0]], models[ARMS[2]]
    wide_rng = torch.Generator().manual_seed(cfg["wide_seed"])
    torch.manual_seed(cfg["draw_seed"])
    probe = narrow.q0.sample(8)
    torch.testing.assert_close(narrow.flow(probe), probe, atol=0, rtol=0)
    probe40 = torch.randn(8, wide.layout.dim, generator=wide_rng)
    torch.testing.assert_close(wide.flow(probe40), probe40, atol=0, rtol=0)
    rows = {}
    for start in range(0, cfg["draws"], cfg["chunk"]):
        n = min(cfg["chunk"], cfg["draws"]-start)
        x = torch.rand(n, 200)*5-2.5
        prior = {20: torch.randn(n, narrow.layout.dim),
                 40: torch.randn(n, wide.layout.dim, generator=wide_rng)}
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(wide_rng.get_state())
            q_wide = wide.q0.sample(n)
            wide_rng.set_state(torch.get_rng_state())
        q = {20: narrow.q0.sample(n), 40: q_wide}
        for arm, dec in decoders.items():
            w = arm[1]
            for phase, sample in (("prior", prior[w]), ("init", q[w]), ("init_full", q[w])):
                rows.setdefault((arm, phase), []).append(diagnostics(dec, x, sample, phase=="init_full"))
    summary, arrays = [], {}
    for (arm, phase), batches in rows.items():
        samples = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
        row = summarize(arm, phase, models[arm], samples)
        if arm == ARMS[0] and phase != "init_full":
            ref = cfg["reference"]
            np.testing.assert_allclose(row["signal_sd"], ref[phase+"_signal_sd"], rtol=1e-5)
            np.testing.assert_allclose(row["usable"], ref[phase+"_relu_path"], atol=1e-12)
        summary.append(row)
        arrays[f"{arm[0]}{arm[1]}_{phase}"] = samples["signal"].numpy()
    save(TARGET, config=json.dumps(cfg, sort_keys=True), summary=json.dumps(summary), **arrays)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    if TARGET.exists() or args.summary:
        archive = read(TARGET)
        if not args.summary and archive["config"] != json.dumps(settings(), sort_keys=True):
            raise ValueError("Different saved CPU settings. Use --summary to display the archive.")
        rows = json.loads(archive["summary"])
    else:
        rows = run(settings())
    print("8192 CPU draws. off=zero ReLU or |tanh|>.99. usable requires an open, responsive route.")
    for r in rows:
        print(f"{r['activation']}{r['width']} {r['phase']:9s} "
              f"SD {r['signal_sd']:.6g} (SE {r['signal_sd_se']:.3g}) "
              f"off {r['off1']:.4f}/{r['off2']:.4f} "
              f"pre-var {r['pre1_var']:.5g}/{r['pre2_var']:.5g} "
              f"P(path) {r['path']:.4f} P(usable) {r['usable']:.4f} "
              f"usable paths {r['usable_paths']:.1f}")
        if r["phase"] == "prior":
            print(f"  analytic P(path) {r['expected_nonempty']:.6f}, "
                  f"E[paths] {r['expected_paths']:.1f}, E[open per hidden layer] {r['expected_open_hidden']:.1f}, "
                  f"slabs {r['J']}, q parameters {r['parameters']}")


if __name__ == "__main__":
    main()
