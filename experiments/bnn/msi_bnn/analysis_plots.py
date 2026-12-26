"""Two standalone figures. Text uses Matplotlib's packaged DejaVu Sans on compute nodes."""
from pathlib import Path
import os
from tempfile import TemporaryDirectory

from .selection import EVALUATION, unit

GROUPS = ("old_requ", "old_smooth", "new_requ", "new_smooth")
LABELS = ("Original / ReQU", "Original / Smooth", "Locked / ReQU", "Locked / Smooth")
COLORS = ("#365681", "#138381", "#9b6713", "#ae421d")
MARKERS = ("s", "o", "^", "D")
PANELS = ("Sine confirmation", "Product transfer")
INK = "#192e42"
MUTED = "#52687b"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color("#b6c5d4")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#edf1f5", lw=.8)
    ax.tick_params(colors=MUTED, length=0, pad=6)
    ax.locator_params(axis="y", nbins=5)


def _paired(plt, rows, summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.1))
    fig.subplots_adjust(left=.079, bottom=.20, top=.72, right=.96, wspace=.27)
    fig.text(.036, .916, "Test signal R² on jointly successful runs", weight="bold", fontsize=18)
    fig.text(.036, .855, "Each dot pairs the same dataset and training repeat. Success was assessed on noisy validation set A.",
             fontsize=11, color=MUTED)
    for ax, stage, title in zip(axes, EVALUATION, PANELS):
        m = summary[stage]
        base, final = m["old_requ"], m["new_smooth"]
        def scores(arm):
            return {unit(r): r for r in rows if r["stage"] == stage and r["method"] == arm and r["success"]}
        a, b = scores("old_requ"), scores("new_smooth")
        keys = sorted(a.keys() & b.keys())
        valid = [k for k in keys if not a[k].get("b_error") and not b[k].get("b_error")]
        x, y = [a[k]["r2"] for k in valid], [b[k]["r2"] for k in valid]
        _style(ax)
        ax.set_title(title, loc="left", fontsize=13, pad=12, weight="bold")
        ax.set_title(f"Joint {len(keys)}/{base['planned']}", loc="right", pad=12, color=MUTED, fontsize=11)
        ax.set_xlabel(f"Original / ReQU   {base['n']}/{base['planned']}", labelpad=9)
        ax.set_ylabel(f"Locked / Smooth   {final['n']}/{final['planned']}", labelpad=7)
        if valid:
            lo, hi = min(x+y), max(x+y)
            margin = max(.015, (hi-lo)*.10)
            bounds = (lo-margin, hi+margin)
            ax.set(xlim=bounds, ylim=bounds)
            ax.plot(bounds, bounds, color="#8da0ae", lw=1.3, ls="--")
            ax.scatter(x, y, s=53, c=[COLORS[1] if j > i else COLORS[3] for i, j in zip(x, y)],
                       alpha=.79, edgecolor="white", lw=.6)
            if len(valid) != len(keys):
                ax.text(.03, .94, f"{len(keys)-len(valid)} missing B score(s)", transform=ax.transAxes)
        else:
            ax.text(.5, .5, "No evaluable pair", transform=ax.transAxes, ha="center", color=MUTED)
    fig.text(.036, .045, "Dashed line: equal test R². Counts use planned fits as denominator. Overlapping points are possible.",
             fontsize=10, color=MUTED)
    fig.savefig(out/"paired.png", dpi=190, facecolor="white")
    plt.close(fig)


def _sparsity(plt, summary, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    fig.subplots_adjust(left=.085, bottom=.125, top=.75, right=.965, wspace=.2, hspace=.75)
    fig.text(.032, .937, "Recovery and structural sparsity after successful training", fontsize=18, weight="bold")
    fig.text(.032, .884, "Dots show means among successful runs. Vertical bars show 95% dataset-bootstrap intervals for R².",
             fontsize=11, color=MUTED)
    for j, (stage, title) in enumerate(zip(EVALUATION, PANELS)):
        arms = summary[stage]
        for i, (key, label) in enumerate([("fp", "Mean false positives"), ("path_density", "Mean active paths (%)")]):
            ax = axes[i, j]
            _style(ax)
            ax.set_xlabel(label, labelpad=7)
            ax.set_ylabel("Signal R²", labelpad=8)
            if i == 0:
                ax.set_title(title, loc="left", fontsize=13, pad=42, weight="bold")
            for n, arm in enumerate(GROUPS):
                row = arms[arm]
                x, y = row[key], row["r2"]
                color = COLORS[n]
                if i == 0:
                    ax.text(n/4, 1.075, f"{'O' if n<2 else 'L'}/{'R' if n%2==0 else 'S'}  {row['n']}/{row['planned']}",
                            color=color, transform=ax.transAxes, fontsize=10, weight="bold")
                if x is None or y is None:
                    continue
                x *= 100 if key == "path_density" else 1
                if row["r2_lo"] is not None:
                    ax.plot([x, x], [row["r2_lo"], row["r2_hi"]], color=color, lw=1.7)
                ax.scatter(x, y, marker=MARKERS[n], facecolor=color, edgecolor="white", lw=.9, s=92,
                           alpha=.92, zorder=4)
            if not any(arms[m]["r2"] is not None for m in GROUPS):
                ax.text(.5, .5, "No evaluable success", transform=ax.transAxes, ha="center", color=MUTED)
    for n, label in enumerate(LABELS):
        fig.text(.034+n*.242, .031, label, color=COLORS[n], fontsize=11, weight="bold")
    fig.savefig(out/"sparsity.png", dpi=190, facecolor="white")
    plt.close(fig)


def make(rows, summary, out):
    data = {stage: {r["method"]: r for r in summary if r["stage"] == stage} for stage in EVALUATION}
    # Some HPC installations do not allow creation of a cache in the home directory.
    with TemporaryDirectory() as tmp:
        old = os.environ.setdefault("MPLCONFIGDIR", tmp)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            with plt.rc_context({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                                 "axes.titlecolor": INK, "axes.unicode_minus": False}):
                _paired(plt, rows, data, Path(out))
                _sparsity(plt, data, Path(out))
        finally:
            if old == tmp:
                os.environ.pop("MPLCONFIGDIR", None)
