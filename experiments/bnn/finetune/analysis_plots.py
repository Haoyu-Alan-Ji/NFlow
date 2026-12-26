"""Small noninteractive figures using bundled Latin fonts on MSI."""
import os
from tempfile import NamedTemporaryFile

import numpy as np

from .selection import GRID, finite

INK, DIM = "#183246", "#496376"
COLORS = ("#196F83", "#B45525", "#6D4495", "#2E8858")


def widths(r):
    return "x".join(map(str, r["mlp"]))


def architecture(r):
    return f"MLP {widths(r)}   /   MADE {r['made']}x{r['made']}"


def _empty(ax):
    ax.set_axis_off()
    ax.text(.5, .5, "No evaluable results", ha="center", va="center", transform=ax.transAxes, color=DIM)


def _head(fig, title, caption):
    fig.text(.045, .955, title, fontsize=17, fontweight="bold", va="top")
    fig.text(.045, .89, caption, fontsize=10, color=DIM, va="top")


def _heat(ax, cells, x, y, title, xlabel, ylabel):
    if not cells:
        _empty(ax)
        return
    array = np.full((len(y), len(x)), np.nan)
    for (j, i), row in cells.items():
        if finite(row["best_r2"]):
            array[i, j] = row["best_r2"]
    image = ax.imshow(array, vmin=0, vmax=.8, cmap="YlGnBu", aspect="auto")
    ax.set_facecolor("#E8EDF1")
    for (j, i), row in cells.items():
        score = array[i,j]
        style = "white" if np.isfinite(score) and image.norm(score) > .60 else INK
        label = f"{score:.3f}" if np.isfinite(score) else "n/a"
        ax.text(j, i, f"{label}\n{row['n']}/20  |  {row['coverage']}/5",
                ha="center", va="center", fontsize=9.0, color=style, linespacing=1.45)
    ax.set_xticks(range(len(x)), x)
    ax.set_yticks(range(len(y)), y)
    ax.tick_params(length=0, pad=7)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, loc="left", pad=9, fontsize=11, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)


def _capacity(plt, rows):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.9))
    fig.subplots_adjust(left=.135, right=.975, bottom=.14, top=.76, wspace=.4)
    _head(fig, "Model capacity at two gradient limits",
          "Best-of-4 signal R²   /   successful runs and covered datasets.  Warm-up 200, learning rate 0.0003.")
    for ax, g in zip(axes, GRID["G1"]):
        cells = {(GRID["made"].index(r["made"]), GRID["mlp"].index(r["mlp"])):r
                 for r in rows if r["G"] == g}
        _heat(ax, cells, GRID["made"], ["x".join(map(str, h)) for h in GRID["mlp"]],
              f"G = {g:,}", "Width per MADE layer", "MLP")
    return fig


def _line_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#BDC8D1")
    ax.grid(axis="y", color="#E4EBF0")
    ax.set_axisbelow(True)


def _clipping(plt, rows):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10.3, 7.2))
    fig.subplots_adjust(left=.105, right=.965, bottom=.12, top=.72, hspace=.20)
    _head(fig, "Global gradient clipping at fixed log-scale bound c = 3",
          "Best-of-4 means use one A-selected repeat per covered dataset. Dashed lines show coverage / 5.")
    x = range(len(GRID["G2"]))
    for ax in axes:
        _line_axes(ax)
    for depth, color in zip((2, 3), COLORS):
        sub = sorted([r for r in rows if r["depth"] == depth], key=lambda r:r["G"])
        if not sub:
            continue
        axes[0].plot(x, [r["best_r2"] for r in sub], "o-", color=color, label=architecture(sub[0]))
        axes[1].plot(x, [r["n"]/20 for r in sub], "o-", color=color)
        axes[1].plot(x, [r["coverage"]/5 for r in sub], "s--", ms=4, color=color)
    if rows:
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.025), frameon=False, ncol=2)
        axes[0].set_ylabel("Test signal R²")
        axes[1].set(xlabel="Gradient limit G (ordered settings)", ylabel="Success / 20 and coverage / 5",
                    ylim=(-.045, 1.05))
        axes[1].set_xticks(x, [f"{g:,}" for g in GRID["G2"]])
    else:
        for ax in axes:
            _empty(ax)
    return fig


def _rates(plt, rows):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.3))
    fig.subplots_adjust(left=.075, bottom=.10, right=.975, top=.80, wspace=.19, hspace=.54)
    _head(fig, "Learning rates and warm-up across retained architectures",
          "Best-of-4 signal R²   /   successful runs and covered datasets. Gray cells have no usable score.")
    for index, depth in enumerate((2, 3)):
        groups = [r for r in rows if r["depth"] == depth]
        for alt in (0,1):
            sub = [r for r in groups if (r["G"]!=5)==alt]
            cells = {(GRID["lr"].index(r["lr"]), GRID["warmup"].index(r["warmup"])):r
                     for r in sub}
            title = architecture(sub[0])+f"   /   G = {sub[0]['G']:,}" if sub else ""
            _heat(axes[index, alt], cells, [f"{v:g}" for v in GRID["lr"]], GRID["warmup"],
                  title, "Learning rate", "Warm-up")
    return fig


def _sparsity(plt, rows):
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 5.6), sharey=True)
    fig.subplots_adjust(left=.075, bottom=.16, right=.975, top=.69, wspace=.12)
    _head(fig, "Recovery and sparsity across distinct configurations",
          "Each point averages A-selected repeats. Hollow points cover fewer than 3 of 5 datasets.")
    for ax, field, label in zip(axes, ("best_fn", "best_fp", "best_hidden_open"),
                                ("False negatives", "False positives", "Active hidden nodes")):
        _line_axes(ax)
        ax.set_xlabel(label)
        for depth, color, marker in zip((2, 3), COLORS, ("o", "^")):
            sub = [r for r in rows if r["depth"]==depth
                   and finite(r["best_r2"]) and finite(r[field])]
            ax.scatter([r[field] for r in sub], [r["best_r2"] for r in sub], marker=marker, s=36,
                       facecolors=[color if r["coverage"]>=3 else "none" for r in sub] or color,
                       edgecolors=color, alpha=.70, label=f"{depth} hidden layers")
    axes[0].set_ylabel("Best-of-4 signal R²")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0,1.02), frameon=False, ncol=2)
    if not any(finite(r["best_r2"]) for r in rows):
        for ax in axes:
            _empty(ax)
    return fig


def _trajectories(plt, examples):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10.8, 7.6))
    fig.subplots_adjust(left=.1, right=.96, bottom=.1, top=.74, hspace=.2)
    _head(fig, "Validation and disconnection along representative trajectories",
          "Examples use validation A and natural-gate draws only. Missing patterns are omitted.")
    for ax in axes:
        _line_axes(ax)
    for color, (label, row) in zip(COLORS, examples.items()):
        trace = row["trajectory"]
        for ax, k in zip(axes, ("q_a", "no_path")):
            ax.plot([p["step"] for p in trace], [p.get(k) for p in trace],
                    "o-", ms=4, color=color, label=label)
    if examples:
        axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0,1.02), ncol=4, fontsize=9)
        axes[0].set_ylabel("Validation Q on A")
        axes[1].set_ylabel("No-path probability")
        axes[1].set(xlabel="Adam step", ylim=(-.05,1.05))
        axes[1].set_xticks([200,500,1000,1500,1750,2000])
    else:
        for ax in axes:
            _empty(ax)
    return fig


def make(tables, examples, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stages = {s:[r for r in tables["ranking"] if r["stage"]==s] for s in ("s1", "s2", "s3")}
    with plt.rc_context({"font.family":"DejaVu Sans", "font.size":10,
                         "text.color":INK, "axes.labelcolor":INK, "xtick.color":DIM, "ytick.color":DIM}):
        for name, fn, rows in (("capacity",_capacity,stages["s1"]),
                               ("clipping",_clipping,stages["s2"]),
                               ("rates",_rates,stages["s3"]),
                               ("sparsity",_sparsity,tables["summary"]),
                               ("trajectories",_trajectories,examples)):
            fig = fn(plt, rows)
            with NamedTemporaryFile(suffix=".png", dir=out, delete=False) as tmp:
                fig.savefig(tmp, format="png", dpi=145, facecolor="white")
            plt.close(fig)
            os.replace(tmp.name, out/(name+".png"))
