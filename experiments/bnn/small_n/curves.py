"""A1 function plots from the final draws. Grid values never enter test scores."""
import argparse
import json
import time

import torch
import numpy as np
from scipy.stats import qmc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Python.bnn.model import Decoder, Layout
from ..fit import fingerprint
from ..run import ROOT, read, save
from .design import HALF_WIDTH, PAIRED, SHAPES, truth
from .engine import SEEDS_A, clock


BASE = ROOT / "data/bnn/small_n/A1"
FIGURES = ROOT / "figures/bnn/small_n"
SOBOL_SEED = 739001
LABEL = dict(linear="$x$", square="$x^2$", cubic="$x^3$", poly="$x^3-3x$",
             relu=r"$\max(x,0)$", sine=r"$\sin x$", cosine=r"$\cos x$",
             product="$xz$", sin_product=r"$\sin(xz)$", cos_product=r"$\cos(xz)$")


def background():
    u = qmc.Sobol(d=6, scramble=True, seed=SOBOL_SEED).random_base2(7)
    return ((2*u - 1)*HALF_WIDTH).astype(np.float32)


def points(shape):
    if shape in PAIRED:
        grid = np.linspace(-HALF_WIDTH, HALF_WIDTH, 51)
        x, z = np.meshgrid(grid, grid)
        return grid, np.column_stack((x.ravel(), z.ravel())), truth(shape, x, z)
    grid = np.sort(np.r_[np.linspace(-HALF_WIDTH, HALF_WIDTH, 201), -np.pi/2, np.pi/2])
    return grid, grid[:, None], truth(shape, grid)


@torch.no_grad()
def marginal(decoder, xi, active, coords, bg, chunk=32):
    """Average within each draw before forming the pointwise intervals."""
    cols = list(map(int, active))
    base = torch.as_tensor(bg, dtype=xi.dtype, device=xi.device)
    values = torch.as_tensor(coords, dtype=xi.dtype, device=xi.device)
    estimates = []
    for part in values.split(chunk):
        x = base.expand(len(part), -1, -1).clone()
        for j, col in enumerate(cols):
            x[:, :, col].copy_(part[:, j, None])
        out = decoder(x.flatten(0, 1), xi)
        estimates.append(out.view(len(xi), len(part), len(bg)).mean(-1))
    return torch.cat(estimates, dim=1).cpu().numpy()


def estimate(shape, seed, device, bg):
    folder = BASE / shape / str(seed)
    data = read(folder / "data.npz")
    fit = read(folder / "Default/fit.npz")
    cfg = json.loads(fit["config"])
    model, active = cfg["model"], data["active"]
    grid, coords, target = points(shape)
    if ((cfg["stage"], cfg["shape"], cfg["seed"]) != ("A1", shape, seed)
            or (model["gate_type"], model["gate_scale"]) != ("smooth_step", 1.)
            or cfg["slab"] != "identity" or fit["steps"][-1] != 1000
            or len(fit["xi"]) != 500 or len(active) != coords.shape[1]):
        raise ValueError(f"Unexpected A1 fit at {folder}")
    signature = fingerprint(fit["xi"], active, grid, target, bg)
    dest = folder / "Default/marginal.npz"
    if dest.exists():
        row = read(dest)
        if row["signature"] != signature or row["config"] != fit["config"]:
            raise ValueError(f"Incompatible cached plot data at {dest}")
        return row
    start = clock(device)
    decoder = Decoder(Layout(**cfg["layout"]), gate_type=model["gate_type"],
                      gate_scale=model["gate_scale"]).to(device)
    xi = torch.as_tensor(fit["xi"], device=device)
    draws = marginal(decoder, xi, active, coords, bg).reshape(len(xi), *target.shape)
    if not np.isfinite(draws).all():
        raise FloatingPointError(dest)
    lower, upper = np.quantile(draws, [.025, .975], axis=0)
    row = dict(shape=shape, seed=seed, grid=grid, truth=target, active=active,
               mean=draws.mean(axis=0, dtype=float), lower=lower, upper=upper, draws=draws,
               background=bg, sobol_seed=SOBOL_SEED, config=fit["config"],
               signature=signature, device=device, seconds=clock(device)-start)
    save(dest, **row)
    return row


def curves(rows):
    shapes = [s for s in SHAPES["A1"] if s not in PAIRED]
    fig, axes = plt.subplots(len(shapes), len(SEEDS_A), figsize=(11, 14),
                            sharex=True, sharey="row")
    fig.subplots_adjust(top=.917, bottom=.067, left=.103, right=.98, hspace=.19, wspace=.11)
    fig.suptitle("A1    Single-input functions", fontsize=16, weight="bold", y=.988)
    for i, shape in enumerate(shapes):
        for j, seed in enumerate(SEEDS_A):
            ax, row = axes[i, j], rows[shape, seed]
            x = row["grid"]
            band = ax.fill_between(x, row["lower"], row["upper"], color="#C7E4F1")
            mean, = ax.plot(x, row["mean"], color="#076891", lw=2.1)
            exact, = ax.plot(x, row["truth"], color="#AE431B", lw=1.7, ls="--")
            ax.set_xlim(-HALF_WIDTH, HALF_WIDTH)
            ax.set_xticks([-2.5, -1.25, 0, 1.25, 2.5], ["−2.5", "−1.25", "0", "1.25", "2.5"])
            ax.grid(color="#DFE6EB", linewidth=.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#B3C2CB")
            ax.tick_params(length=2, labelsize=9)
            if i == 0:
                ax.set_title(f"Seed {seed}", weight="bold", fontsize=12)
            if j == 0:
                ax.set_ylabel(LABEL[shape], fontsize=12)
            if i == len(shapes)-1:
                ax.set_xlabel("$x$")
    fig.legend([exact, mean, band], ["Truth", "Posterior mean", "Pointwise 95% function interval"],
               loc="upper center", bbox_to_anchor=(.5, .966), frameon=False, ncol=3)
    fig.text(.5, .012, "Each posterior function is averaged over the same 128 background inputs. "
             "Intervals use 500 draws without observation noise.", ha="center", fontsize=9)
    return fig


def surfaces(rows):
    fig = plt.figure(figsize=(10.3, 26.6))
    layout = fig.add_gridspec(11, 4, width_ratios=[1, 1, 1, .055],
                              height_ratios=[1, 1, 1, .11, 1, 1, 1, .11, 1, 1, 1],
                              top=.958, bottom=.032, left=.112, right=.93, hspace=.19, wspace=.22)
    fig.suptitle("A1    Two-input interactions", fontsize=17, weight="bold", y=.992)
    fig.text(.5, .973, "Within each interaction the same scale applies to all seeds, "
             "surfaces and signed errors.", ha="center", fontsize=10)
    titles = ("Truth", "Posterior mean", "Mean − truth")
    for block, shape in enumerate(PAIRED):
        start = 4*block
        values = []
        for seed in SEEDS_A:
            row = rows[shape, seed]
            values.append((row["truth"], row["mean"], row["mean"]-row["truth"]))
        limit = np.ceil(2*np.max(np.abs(values)))/2
        for i, seed in enumerate(SEEDS_A):
            grid = rows[shape, seed]["grid"]
            for j, field in enumerate(values[i]):
                ax = fig.add_subplot(layout[start+i, j])
                image = ax.pcolormesh(grid, grid, field, shading="gouraud",
                                      cmap="RdBu_r", vmin=-limit, vmax=limit)
                ax.set_aspect("equal")
                ax.set_xticks([-2.5, 0, 2.5])
                ax.set_yticks([-2.5, 0, 2.5])
                ax.tick_params(length=2, labelsize=9, labelleft=not j, labelbottom=i == 2)
                if i == 0:
                    ax.set_title(f"{titles[j]}   {LABEL[shape]}" if not j else titles[j],
                                 fontsize=12, weight="bold", pad=9)
                if j == 0:
                    ax.set_ylabel(f"Seed {seed}      $z$", fontsize=11, weight="bold")
                if i == 2:
                    ax.set_xlabel("$x$")
        bar = fig.colorbar(image, cax=fig.add_subplot(layout[start:start+3, 3]),
                           ticks=np.linspace(-limit, limit, 9))
        bar.ax.tick_params(length=2, labelsize=9)
    fig.text(.5, .008, "Each mean uses 500 functions integrated over 128 common background inputs.",
             ha="center", fontsize=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    device = parser.parse_args().device
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    bg = background()
    rows = {(s, seed): estimate(s, seed, device, bg) for s in SHAPES["A1"] for seed in SEEDS_A}
    FIGURES.mkdir(parents=True, exist_ok=True)
    timings = dict(sobol_seed=SOBOL_SEED, backgrounds=len(bg), fits=len(rows),
                   integration_s=sum(r["seconds"] for r in rows.values()),
                   devices=sorted({r["device"] for r in rows.values()}))
    for plot in (curves, surfaces):
        path = FIGURES / f"A1_{plot.__name__}.png"
        if not path.exists():
            start = time.perf_counter()
            fig = plot(rows)
            tmp = path.with_suffix(".tmp")
            fig.savefig(tmp, format="png", dpi=170)
            plt.close(fig)
            tmp.replace(path)
            timings[plot.__name__+"_render_s"] = time.perf_counter()-start
    log = BASE / "figures.json"
    if not log.exists():
        log.write_text(json.dumps(timings, indent=2)+"\n", encoding="utf-8")
    print(log.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
