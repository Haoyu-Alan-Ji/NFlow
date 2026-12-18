"""Average fitted functions over a common independent background. CPU only."""
import argparse
import csv
import json
from itertools import product
import time

import torch
import numpy as np

from Python.bnn.model import Decoder, Layout
from ..fit import fingerprint
from ..run import read, save
from . import shapes as s, study


ORDER, N_BG, N_DRAWS, SEED = 16, 64, 64, 813459
REGIONS = ("overall", "center", "middle", "tail")
OPTIONS = dict(order_per_half=ORDER, backgrounds=N_BG, background_seed=SEED,
               draws=N_DRAWS, center_max=s.TANH_TURN, tail_min=np.pi,
               region_rule="GL probability cells split at exact product boundaries")


def grid(order=ORDER):
    """Tensor GL weights, partitioned by population mass within each cell.

    The nodes represent cells of width 2A times their quadrature weight.
    Integrate the indicator of |xy| <= t exactly inside each cell. Use the
    error at the cell node as the quadrature approximation within the cell.
    """
    x, w = s.nodes(order)
    overall = np.outer(w, w)
    edges = 2*s.A*np.r_[0., np.cumsum(w[order:])]
    area = np.outer(edges, edges)

    def within(t):
        capped = np.where(area <= t, area, t*(1+np.log(np.maximum(area/t, 1.))))
        mass = np.diff(np.diff(capped, axis=0), axis=1)/(4*s.B)
        mass = np.vstack((mass[::-1], mass))
        return np.hstack((mass[:, ::-1], mass))

    center, below_tail = within(s.TANH_TURN), within(np.pi)
    regions = np.stack([overall, center, below_tail-center, overall-below_tail])
    if regions.min() < -1e-14:
        raise ValueError("Negative probability")
    return x, w, np.maximum(regions, 0.)


def background():
    return np.random.default_rng(SEED).uniform(-s.A, s.A, size=(N_BG, 200))


def decompose(raw, w):
    """Trailing axes index x and y. Integrate both under the same quadrature."""
    mean = (w @ raw @ w)[..., None, None]
    full = raw - mean
    main_x = (full @ w)[..., :, None]
    main_y = (w @ full)[..., None, :]
    return full, full-main_x-main_y


def target(name, x):
    return s.old.SCALE*np.stack([s.evaluate(name, x[:, None], x),
                                 s.interaction(name, np.outer(x, x))])


def verify_truth(names):
    """Feed the full five-pair truth through the same averaging and centering."""
    x, w, regions = grid()
    central, tail = s.abs_cdf(s.TANH_TURN), 1-s.abs_cdf(np.pi)
    np.testing.assert_allclose(regions.sum((1, 2)), [1., central, 1-central-tail, tail], atol=1e-13, rtol=0)
    bg = background()[:, :10]
    errors = []
    for name in names:
        # The other four pairs do not depend on the fixed coordinates.
        parts = s.evaluate(name, bg[:, ::2], bg[:, 1::2])
        rest = parts.sum(1, keepdims=True)-parts
        z = s.evaluate(name, x[:, None], x)
        raw = s.old.SCALE*(z+rest[..., None, None]).mean(axis=0)
        observed = np.stack(decompose(raw, w), axis=1)
        errors.append(np.max(abs(observed-target(name, x))))
    if max(errors) > 1e-11:
        raise AssertionError(f"Slice validation failed: {errors}")
    return max(errors)


@torch.no_grad()
def surface(decoder, xi, mode, bg, x, pair, chunk=4):
    """Reuse the affine first layer on the 198 background coordinates."""
    if mode not in ("normal", "all_on", "true_only"):
        raise ValueError(mode)
    active = mode == "normal"
    mask = torch.arange(200) < 10 if mode == "true_only" else None
    j = 2*pair
    slab = decoder.effective(xi) if active else decoder._slabs(xi)
    background_x = torch.as_tensor(bg, dtype=xi.dtype).clone()
    if mask is not None:
        background_x[:, ~mask] = 0
    background_x[:, j:j+2] = 0
    nodes = torch.as_tensor(x, dtype=xi.dtype)
    points = torch.cartesian_prod(nodes, nodes)
    (_, b1), (_, b2), (_, b3) = decoder.layout.blocks
    if decoder.layout.widths[0] != 200 or decoder.layout.widths[-1] != 1:
        raise ValueError("Only the paired scalar-output design is supported")
    answer = []
    for i, values in enumerate(slab.split(chunk)):
        w1, w2, w3 = (decoder._weights(values, k).transpose(1, 2) for k in range(3))
        base = background_x @ w1 + values[:, None, b1]
        offset = points @ w1[:, j:j+2]
        h = torch.relu_((base[:, :, None]+offset[:, None]).flatten(1, 2))
        h = torch.relu_(torch.bmm(h, w2).add_(values[:, None, b2]))
        out = torch.bmm(h, w3).add_(values[:, None, b3]).view(len(values), len(bg), -1)
        if i == 0:
            # Verify the factored forward pass against the model at actual draws.
            probes = torch.linspace(0, len(points)-1, 7).long()
            X = background_x[:3, None].expand(-1, len(probes), -1).clone()
            X[:, :, j:j+2] = points[probes]
            ref = decoder(X.flatten(0, 1), xi[:len(values)], force_all_on=not active, input_mask=mask)
            torch.testing.assert_close(out[:, :3, probes].flatten(1), ref, atol=1e-4, rtol=2e-5)
        answer.append(out.mean(1).view(len(values), len(nodes), len(nodes)))
    return torch.cat(answer).double().numpy()


def estimate(job):
    name, seed, method = job
    fit = study.load(name, seed, method, skip=())
    cfg = json.loads(fit["config"])
    arm = cfg["arm"]
    if (arm.get("a", 1.) != 1. or arm.get("b", 1.) != 1. or arm.get("activation", "relu") != "relu"
            or cfg["slab"] != "identity"):
        raise ValueError("These slices use standard thresholds, identity slab and ReLU")
    if len(fit["draws"]) < N_DRAWS:
        raise ValueError("Missing posterior draws")
    x, w, regions = grid()
    bg = background()
    draws = fit["draws"][:N_DRAWS]
    mode = arm.get("mode", "normal")
    spec = json.dumps(dict(**OPTIONS, mode=mode, source=fingerprint(draws),
                           fit_config=cfg, name=name, seed=seed, method=method), sort_keys=True)
    file = study.BASE/"slices"/name/str(seed)/(method+".npz")
    if file.exists():
        stored = read(file)
        if stored["config"] == spec:
            return stored
        raise ValueError(f"Mismatched slice cache {file}")
    start = time.perf_counter()
    dec = Decoder(Layout(**cfg["layout"]), gate_scale=cfg["model"]["gate_scale"])
    raw = np.stack([surface(dec, torch.as_tensor(draws), mode, bg, x, k) for k in range(5)])
    full, pure = decompose(raw.mean(axis=1), w)
    truth, pure_truth = target(name, x)
    # Store separate draws after background averaging for MC variability checks.
    record = dict(config=spec, name=name, seed=seed, method=method, mode=mode, x=x, w=w,
                  background=bg, draw_index=np.arange(N_DRAWS), draw_surfaces=raw,
                  full=full, pure=pure, truth=truth, pure_truth=pure_truth,
                  regions=np.array(REGIONS), mass=regions, rng_hash=fit["end_rng_hash"],
                  seconds=time.perf_counter()-start)
    save(file, **record)
    return record


def metrics(row):
    mass = row["mass"]
    total = mass.sum((1, 2))
    stats = {k:row[k] for k in ("name", "method", "seed", "mode")}
    stats.update({region+"_mass":v for region, v in zip(REGIONS, total)})
    e = row["full"]-row["truth"]
    ep = row["pure"]-row["pure_truth"]
    for label, delta in (("full", e), ("pure", ep), ("main", e-ep)):
        # Average errors across the five pairs, never treat these as independent datasets.
        mse = np.einsum("pij,rij->pr", delta**2, mass)/total
        stats.update({label+"_"+key+"_mse":v for key, v in zip(REGIONS, mse.mean(0))})
        if label == "pure":
            stats.update({f"pair{i+1}_mse":v for i, v in enumerate(mse[:, 0])})
    split = row["draw_surfaces"].reshape(5, 2, N_DRAWS//2, *e.shape[1:]).mean(axis=2)
    # RMSE of a posterior mean due to posterior subsampling, holding the background fixed.
    diff = decompose((split[:, 1]-split[:, 0])/2, row["w"])[1]
    stats["pure_mc_rmse"] = np.sqrt((row["w"] @ diff**2 @ row["w"]).mean())
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", default=list(s.ADDED))
    parser.add_argument("--methods", nargs="+", default=["base"])
    parser.add_argument("--tag", default="A")
    parser.add_argument("--check", action="store_true", help="Only run the truth verification")
    parser.add_argument("--available", action="store_true", help="Cache available fits, defer incomplete summaries")
    args = parser.parse_args()
    torch.set_num_threads(2)
    error = verify_truth(args.names)
    print(f"True surface max absolute error {error:.2g}", flush=True)
    if args.check:
        return
    jobs = list(product(args.names, study.FIVE, args.methods))
    ready = [job for job in jobs if study.cached(*job).exists()]
    print(f"Available {len(ready)} of {len(jobs)}", flush=True)
    if len(ready) != len(jobs) and not args.available:
        raise FileNotFoundError(next(study.cached(*j) for j in jobs if j not in ready))
    rows = []
    hashes = {}
    for job in ready:
        row = estimate(job)
        if hashes.setdefault(row["seed"], row["rng_hash"]) != row["rng_hash"]:
            raise ValueError(f"Final draw streams were not paired at {job}")
        print(*job, f'{row["seconds"]:.2f}s', flush=True)
        rows.append(row)
    if len(ready) < len(jobs):
        return
    stats = [metrics(r) for r in rows]
    file = "slices_"+args.tag
    study.RESULT.mkdir(parents=True, exist_ok=True)
    with (study.RESULT/(file+".csv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    plot(file, rows, stats)


def plot(file, rows, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    study.FIG.mkdir(parents=True, exist_ok=True)
    groups = list(dict.fromkeys((r["name"], r["method"]) for r in rows))
    def same(r, group):
        return (r["name"], r["method"]) == group

    # Average over five pairs within a seed. Bin the interaction surface for
    # display only. Its error is always evaluated in two dimensions first.
    x, w, regions = grid()
    t = np.outer(x, x)
    bins = np.linspace(-s.B, s.B, 37)
    mass = np.stack([(t >= a) & (t < b) for a, b in zip(bins, bins[1:])])*regions[0]
    mass = mass[mass.sum((1, 2)) > 0]
    mass /= mass.sum((1, 2))[:, None, None]
    mid = np.einsum("bij,ij->b", mass, t)
    blue, red, light = "#13668A", "#BD3541", "#77AEBA"
    nrows = (len(groups)+1)//2
    fig = plt.figure(figsize=(14.3, nrows*2.63+1.8))
    gs = fig.add_gridspec(nrows, 4, width_ratios=[1.5, 1, 1.5, 1], left=.06, right=.985,
                         top=1-1.15/fig.get_figheight(), bottom=.8/fig.get_figheight(),
                         hspace=.53, wspace=.35)
    for i, group in enumerate(groups):
        name, method = group
        data = [r for r in rows if same(r, group)]
        scores = [r for r in stats if same(r, group)]
        j, col = i//2, (i % 2)*2
        a = fig.add_subplot(gs[j, col])
        b = fig.add_subplot(gs[j, col+1])
        surfaces = np.stack([r["pure"].mean(0) for r in data])
        recovered = np.einsum("sij,bij->sb", surfaces, mass)
        if name.startswith("half_"):
            for start, stop in ((-s.B, -np.pi), (np.pi, s.B)):
                a.axvspan(start, stop, color="#FCE8D8")
        elif name.startswith("tanh_") or name in ("steep", "sign"):
            a.axvspan(-s.TANH_TURN, s.TANH_TURN, color="#FCE8D8")
        a.plot(mid, recovered.T, color=light, lw=.95, alpha=.75)
        a.plot(mid, recovered.mean(0), color=blue, lw=2.)
        fine = np.linspace(-s.B, s.B, 1201)
        true = s.old.SCALE*s.interaction(name, fine)
        if name == "sign":
            true[fine == 0] = np.nan
        a.plot(fine, true, color=red, ls="--", lw=1.7)
        a.set_xlim(-s.B, s.B)
        a.set_xticks([-s.B, -3, 0, 3, s.B])
        label = name.replace("_", " ") if method == "base" else f"{name} / {method.replace('_', ' ')}"
        a.set_title(label, fontsize=11, loc="left", weight="bold")
        e = np.sqrt([[r[f"pure_{k}_mse"] for k in REGIONS] for r in scores])
        pos = np.arange(len(REGIONS))
        b.plot(pos, e.T, color=light, lw=.9, alpha=.7, marker="o", ms=3)
        b.plot(pos, e.mean(0), color=blue, lw=2., marker="o", ms=4)
        b.set_ylim(bottom=0)
        b.set_xticks(pos, ["All", "Center", "Mid", "Tail"])
        b.set_title("Surface RMSE", fontsize=10, loc="left")
        for ax in (a, b):
            ax.grid(axis="y", color="#E3EBEE", lw=.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=2, labelsize=9)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#ABBDC3")
    fig.text(.04, 1-.29/fig.get_figheight(), "Pure interaction recovery", fontsize=16, weight="bold")
    fig.legend(handles=[Line2D([], [], color=red, ls="--", label="Target"),
                        Line2D([], [], color=light, label="One data seed"),
                        Line2D([], [], color=blue, label="Five-seed mean")],
               loc="upper right", bbox_to_anchor=(.985, 1-.03/fig.get_figheight()),
               frameon=False, ncol=3, fontsize=10)
    context = "All inputs eligible." if all(r["mode"] == "normal" for r in rows) else (
        "Fixed arms use the true ten inputs. Other arms keep 200 inputs eligible.")
    fig.text(.04, 1-.57/fig.get_figheight(),
             f"Population grid after training. {context} Each curve averages five pairs with both main effects removed.",
             fontsize=10, color="#324B5D")
    fig.text(.04, .34/fig.get_figheight(),
             "Horizontal axis T = xy. Curves use weighted bins. Errors use the full (x, y) grid. "
             f"Center |T| ≤ {s.TANH_TURN:.3f} (28.6%), mid up to π (56.2%), tail above π (15.2%).",
             fontsize=9, color="#324B5D")
    fig.text(.04, .12/fig.get_figheight(),
             f"{N_BG} common background rows × {N_DRAWS} posterior draws. "
             "Each regional RMSE uses the conditional input distribution and all five pairs."
             + (" Shading marks the matched comparison region." if any(k[0] in s.MATCHED for k in groups) else ""),
             fontsize=9, color="#324B5D")
    fig.savefig(study.FIG/(file+".png"), dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
