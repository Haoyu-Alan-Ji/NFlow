"""Draw the core threshold comparisons directly from the saved C.csv."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from Python.bnn.thresholds import layout_for, no_path_probability
from .plans import arms
from .study import FIG, RESULT


LAYOUT_NAMES = {"base": "Input / hidden", "global": "Global", "layer": "By layer",
                "blocks": "2–2–3 blocks A", "permuted": "2–2–3 blocks B",
                "input": "Per input", "group": "Per node"}
PRIOR_NAMES = ("z0.5", "z3", "z9", "z19", "k2", "tau3", "k12")
OUTCOMES = (("test_r2", "Test signal R²"), ("no_path", "No path"),
            ("tpr", "Recall"), ("fdp", "FDP"))
TASKS = (("sine", "Sine"), ("product_sine", "Product + sine"))
POINTS = ("#075a8f", "#c34069", "#1c877b", "#7653ab", "#8f6525")
INK = "#172d40"
PRIOR_COLOR = "#ec8a19"


def annotate(method):
    arm = {} if method == "base" else arms()[method]
    layout = layout_for(arm.get("layout", "base"), seed=arm.get("shuffle", 49731))
    a, b = arm.get("a", 1.), arm.get("b", 1.)
    if method in LAYOUT_NAMES:
        label = f"{LAYOUT_NAMES[method]}    R={layout.R}"
    else:
        coord = "τ" if arm.get("coord") == "tau" else "Z"
        label = f"{coord}    Beta({a:g}, {b:g})"
    return label, no_path_probability(layout, a_in=a, b_in=b)


def plot(frame, path=None):
    """Dots are full fits, arranged by data seed within each method row."""
    methods = [m for m in (*LAYOUT_NAMES, *PRIOR_NAMES) if m in set(frame.method)]
    if not methods:
        raise ValueError("No C comparison found")
    table = frame[frame.method.isin(methods)]
    if table.duplicated(["method", "name", "seed"]).any():
        raise ValueError("Duplicate fit in C table")
    seeds = sorted(table.seed.unique())
    offsets = np.linspace(-.24, .24, len(seeds)) if len(seeds)>1 else [0.]
    colors = {s: POINTS[j % len(POINTS)] for j, s in enumerate(seeds)}
    labels, prior = zip(*(annotate(m) for m in methods))
    n_layouts = sum(m in LAYOUT_NAMES for m in methods)
    divider = n_layouts < len(methods)
    y = np.arange(len(methods), dtype=float)
    y[n_layouts:] += .83
    height = 2.45 + .5*(len(y)+divider)
    fig = Figure(figsize=(16, height), facecolor="white")
    bottom, top = 1.18/height, 1-1.31/height
    left, inner, split = .169, .010, .034
    group = (1-left-.016-split)/2
    widths = np.array([1.29, 1., 1., 1.])
    widths *= (group - 3*inner)/widths.sum()
    for j, (name, title) in enumerate(TASKS):
        sub = table[table.name == name]
        start = left + j*(group+split)
        fig.text(start+group/2, 1-.73/height, title, ha="center", fontsize=13,
                 fontweight="bold", color=INK)
        for k, (metric, text) in enumerate(OUTCOMES):
            x = start + sum(widths[:k]) + inner*k
            ax = fig.add_axes([x, bottom, widths[k], top-bottom])
            ax.set_title(text, fontsize=10.5, color=INK, pad=8)
            ax.set_ylim(y[-1]+.49, -.49)
            for i, pos in enumerate(y):
                if i%2 == 0:
                    ax.axhspan(pos-.49, pos+.49, color="#f1f5f8", zorder=0)
            if divider:
                ax.axhline(n_layouts-.085, color="#b5c5d2", lw=.9)
            if metric == "no_path":
                ax.vlines(prior, y-.35, y+.35, color=PRIOR_COLOR, lw=2.3, zorder=2)
            vals = sub.pivot(index="method", columns="seed", values=metric).reindex(
                index=methods, columns=seeds).astype(float)
            for seed, shift in zip(seeds, offsets):
                ax.scatter(vals[seed], y+shift, color=colors[seed], s=19,
                           linewidths=.45, edgecolors="white", zorder=3)
            ax.scatter(vals.mean(axis=1), y, s=48, marker="D", facecolors="none",
                       linewidths=1.45, edgecolors=INK, zorder=4)
            if metric == "test_r2":
                ax.margins(x=.13)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
                lo, hi = ax.get_xlim()
                if hi-lo < .08:
                    ax.set_xlim((lo+hi)/2-.04, (lo+hi)/2+.04)
                if lo < 0 < hi:
                    ax.axvline(0, lw=1, color="#8196a8", zorder=1)
            else:
                ax.set_xlim(-.07, 1.07)
                ax.set_xticks([0, .5, 1], ["0", ".5", "1"])
            ax.set_yticks(y, labels if j == k == 0 else [])
            ax.tick_params(axis="both", length=0, pad=6, labelsize=9, colors=INK)
            ax.grid(axis="x", color="#d5dfe7", lw=.7, zorder=1)
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#b5c5d2")
            if j == k == 0:
                ax.text(-.075, 1.025, "Sharing   ·   uniform closure", fontsize=9.5,
                        fontweight="bold", ha="right", color=INK, transform=ax.transAxes)
                if divider:
                    ax.text(-.075, n_layouts-.085, "Input prior   ·   R=2", fontsize=9.5,
                            fontweight="bold", ha="right", va="center", color=INK,
                            transform=ax.get_yaxis_transform())
    fig.text(.018, 1-.31/height, "Threshold sharing and input closure priors",
             fontsize=16, weight="bold", color=INK)
    fig.text(.984, 1-.30/height, "Unknown support    /    200 inputs    /    epoch 2,000",
             fontsize=10.5, color=INK, ha="right")
    handles = [Line2D([], [], linestyle="none", marker="o", color=colors[s],
                      markersize=5, label=f"Seed {s}") for s in seeds]
    handles += [Line2D([], [], ls="none", marker="D", color=INK, fillstyle="none",
                       markersize=6, label="Mean of displayed seeds"),
                Line2D([], [], ls="none", marker="|", color=PRIOR_COLOR, markersize=12,
                       markeredgewidth=2.3, label="Analytic prior disconnection")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .62/height),
               ncol=len(handles), frameon=False, fontsize=9.5, handletextpad=.4)
    fig.text(.5, .18/height,
             "No path = disconnected draws / 500.   Recall = selected true inputs / 10.   "
             "FDP = false selections / selected inputs (0 if empty).   "
             "Z and τ denote the flow coordinates.   Hidden closure stays uniform.",
             fontsize=9, color=INK, ha="center")
    target = FIG/"C.png" if path is None else path
    target.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(target, dpi=170)


if __name__ == "__main__":
    plot(pd.read_csv(RESULT/"C.csv"))
