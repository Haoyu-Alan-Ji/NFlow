"""Paired displays. Every point represents one data seed, never a posterior draw."""
import argparse

import torch
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .study import RESULTS, FIGURES, choices
from .engine import METHODS, SEEDS_A, SEEDS_B
from .curves import LABEL
from .design import SHAPES

TEAL, BLUE, ORANGE = "#00786e", "#37549c", "#c75a1b"
INK = "#172e46"


def style(ax, n, reference=None):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(-.52, n-.48)
    ax.set_xticks(range(n))
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9, colors=INK)
    ax.grid(axis="y", color="#e1e7ec", linewidth=.75)
    if reference is not None:
        ax.axhline(reference, color="#8596a3", lw=.9, ls="--", zorder=0)


def finish(fig, name):
    FIGURES.mkdir(exist_ok=True, parents=True)
    out = FIGURES/(name+".png")
    if not out.exists():
        fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


def paired_a():
    x = pd.read_csv(RESULTS/"A_paired.csv")
    shapes = SHAPES["A3"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4))
    fig.subplots_adjust(left=.073, right=.975, top=.83, bottom=.125, hspace=.42, wspace=.17)
    fig.text(.074, .944, "A2 to A3    Adding 30 noise inputs", size=16, color=INK, weight="bold")
    fig.text(.074, .897, "Each line joins the same 100 training rows and 25 test rows. Within each group, seeds run from 811 to 813.",
             size=10, color=INK)
    measures = [("r2", "Test signal $R^2$"), ("auprc", "Input average precision"),
                ("true_selected", "True inputs selected  /  10"), ("false_selected", "False inputs selected")]
    for ax, (key, label) in zip(axes.flat, measures):
        style(ax, len(shapes), 0 if key == "r2" else None)
        ax.set_title(label, loc="left", size=12, color=INK, weight="bold", pad=10)
        for j, shape in enumerate(shapes):
            for i, seed in enumerate(SEEDS_A):
                row = x.loc[(x["shape"] == shape) & (x.seed == seed)].iloc[0]
                center = j + (i-1)*.257
                xx = [center-.077, center+.077]
                yy = [row["base_"+key], row[key]]
                ax.plot(xx, yy, lw=1.4, color="#8c9eac")
                ax.scatter(xx, yy, s=30, c=[TEAL, ORANGE], zorder=3, edgecolor="white", lw=.45)
        ax.set_xticklabels([LABEL[s] for s in shapes], fontsize=11)
        if key in ("auprc", "true_selected"):
            ax.set_ylim((-.04, 1.04) if key == "auprc" else (-.4, 10.4))
        else:
            ax.margins(y=.10)
    fig.legend([Line2D([], [], ls="", marker="o", color=c) for c in (TEAL, ORANGE)],
               ["10 active among 20", "10 active among 50"], loc="lower center", ncol=2, frameon=False)
    finish(fig, "A_paired")


def b_results():
    x = pd.read_csv(RESULTS/"B_fits.csv")
    m = pd.read_csv(RESULTS/"B_changes.csv")
    shapes = choices()
    fig, axes = plt.subplots(3, 4, figsize=(13.6, 8.8), sharey="col")
    fig.subplots_adjust(left=.093, right=.982, bottom=.108, top=.84, wspace=.18, hspace=.39)
    fig.text(.07, .944, "B    What survives input initialization?", weight="bold", size=17, color=INK)
    fig.text(.07, .901, "Left to right within each panel: seeds 821–825. Thin lines connect results on the same data. Each method gets 1,000 updates.",
             size=10, color=INK)
    for i, shape in enumerate(shapes):
        for j, (key, title) in enumerate([("score_ap", "Donor AP"), ("auprc0", "Initial input AP"),
                                         ("auprc", "Final input AP"), ("r2", "Test signal $R^2$")]):
            ax = axes[i, j]
            style(ax, len(SEEDS_B), .5 if j < 3 else 0)
            if i == 0:
                ax.set_title(title, size=12, weight="bold", color=INK, pad=11)
            if j == 0:
                ax.set_ylabel(LABEL[shape], weight="bold", fontsize=14, labelpad=12, color=INK)
            ax.set_xticklabels(SEEDS_B)
            if j < 3:
                ax.set_ylim(-.02, 1.04)
            d = m if j < 2 else x
            for h, seed in enumerate(SEEDS_B):
                row = d[(d["shape"] == shape) & (d.seed == seed)].set_index("method")
                offsets = h+np.arange(-1, 2)*.205
                ys = row.loc[list(METHODS), key]
                ax.plot(offsets, ys, color="#a4b3bd", lw=1.15)
                for pos, v, c, marker in zip(offsets, ys, (BLUE, TEAL, ORANGE), ("o", "^", "s")):
                    ax.scatter(pos, v, color=c, s=29, marker=marker, zorder=3)
    fig.legend([Line2D([], [], ls="", marker=s, color=c)
                for c, s in zip((BLUE, TEAL, ORANGE), ("o", "^", "s"))],
               ["Default", "Nonparametric", "Traditional MFVB-DSS"], loc="lower center",
               ncol=3, frameon=False, bbox_to_anchor=(.5, .012))
    finish(fig, "B_inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("A", "B"))
    paired_a() if parser.parse_args().stage == "A" else b_results()
