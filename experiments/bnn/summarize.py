"""Seed-paired inference for the five variance shares and the separate swap."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from .design import LEVELS

SEEDS = range(561, 581)
CONTROLS = range(561, 566)
BOOTSTRAPS = 10_000
BOOT_SEED = 20261217


def _metrics(record):
    """Compute nonlinear summaries within each fit before averaging over seeds."""
    pip = np.asarray(record["pip"], dtype=float).reshape(200)
    selected = pip > 0.5
    both = selected[:10].reshape(5, 2).all(axis=1)
    out = {k: float(record[k]) for k in (
        "full_r2", "selected_r2", "first4_r2", "oracle_r2",
        "full_mse", "selected_mse", "first4_mse", "oracle_mse",
        "pred_msd_selected", "pred_msd_first4",
        "tpr", "fpr", "fdp", "n_selected", "auprc",
    )}
    for other in ("selected", "first4", "oracle"):
        for metric in ("r2", "mse"):
            out[f"full_minus_{other}_{metric}"] = out[f"full_{metric}"] - out[f"{other}_{metric}"]
    out["exact_x1_4"] = float(selected[:4].all() and not selected[4:].any())
    for name, group in (("x1_4", slice(4)), ("x5_10", slice(4, 10)), ("x5_8", slice(4, 8))):
        out[f"pip_{name}"] = pip[group].mean()
        out[f"recall_{name}"] = selected[group].mean()
    out["pairs_1_2_recovered"] = both[:2].mean()
    out["pairs_3_5_recovered"] = both[2:].mean()
    for name, values in (("pip_x", pip[:10]), ("joint_pair", record["joint"]),
                         ("both_selected_pair", both), ("pop_share", record["shares"]),
                         ("component_var", record["component_var"])):
        out.update({f"{name}{i}": float(v) for i, v in enumerate(values, 1)})
    for k in ("cov_term", "path_density", "empty_fraction", "pred_sd", "near_constant"):
        out[k] = float(record[k])
    out["all_paths_empty"] = float(record["empty_fraction"] == 1)
    return out


def _paired(rows, cohort, levels):
    """Resample whole seed rows. The last column is a within-seed contrast."""
    seeds = [s for s in cohort if all((s, t) in rows for t in levels)]
    if not seeds:
        return seeds, {}
    names = list(rows[seeds[0], levels[0]])
    x = np.array([[list(rows[s, t].values()) for t in levels] for s in seeds])
    x = np.concatenate([x, x[:, -1:] - x[:, :1]], axis=1)
    n = len(seeds)
    mean = x.mean(axis=0)
    if n > 1:
        rng = np.random.default_rng(BOOT_SEED)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
        means = np.einsum("bs,stm->btm", counts, x) / n
        low, high = np.quantile(means, [0.025, 0.975], axis=0)
    else:
        low = high = np.full_like(mean, np.nan)
    return seeds, dict(zip(names, np.stack([mean, low, high], axis=-1).transpose(1, 0, 2)))


def _table(path, records, rows, main, control):
    columns = {}
    for (seeds, stats), cohort, levels, labels in (
        (main, SEEDS, LEVELS, [*(f"t={t:g}" for t in LEVELS), "paired 1 - 0"]),
        (control, CONTROLS, (1, "swap"), ["matched t=1", "swap", "paired swap - 1"]),
    ):
        for i, label in enumerate(labels):
            col = columns[label] = {}
            if i < len(levels):
                t = levels[i]
                status = [records.get((s, t), {}).get("status", "missing") for s in cohort]
                col["planned"] = len(cohort)
                for state in ("missing", "generated", "running", "failed"):
                    col[state] = status.count(state)
                col["finite_fits"] = sum((s, t) in rows for s in cohort)
                col["excluded_nonfinite"] = status.count("ok") - col["finite_fits"] + sum(
                    bool(records.get((s, t), {}).get("nonfinite", False)) for s in cohort)
            col["n_paired"] = len(seeds)
            col["paired_seeds"] = (f"{seeds[0]}–{seeds[-1]}"
                                   if len(seeds) > 1 and len(seeds) == seeds[-1] - seeds[0] + 1
                                   else " ".join(map(str, seeds)))
            for key, estimates in stats.items():
                m, lo, hi = estimates[i]
                col[key] = f"{m:.5g}"
                if len(seeds) > 1 and not key.startswith("pop_share"):
                    col[key] += f" [{lo:.5g}, {hi:.5g}]"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(["Mean [paired 95% bootstrap CI]", *columns])
        for key in dict.fromkeys(k for col in columns.values() for k in col):
            writer.writerow([key, *(col.get(key, "") for col in columns.values())])


INK, BLUE, GREEN, ORANGE = "#233344", "#2465A6", "#008677", "#C45122"


def _recovery(path, main):
    seeds, stats = main
    fig = Figure(figsize=(11, 7.4), facecolor="white")
    fig.subplots_adjust(left=.08, right=.98, top=.785, bottom=.145, hspace=.59, wspace=.2)
    fig.text(.08, .94, "Signal recovery and input selection", weight="bold", size=18, color=INK)
    note = (f"{len(seeds)} matched datasets   /   Means with 95% seed bootstrap intervals"
            if len(seeds) > 1 else "One matched dataset, no intervals")
    fig.text(.08, .89, note + "   /   Shared draws across masks   /   Points offset for clarity", size=10, color=INK)
    ticks = np.arange(5)
    shares = stats["pop_share1"][:5, 0] + stats["pop_share2"][:5, 0]
    labels = [f"{share:.2%}\nt = {t:g}" for share, t in zip(shares, LEVELS)]
    panels = (
        ("A    Test signal R²", [("full_r2", "Full", BLUE), ("selected_r2", "PIP > 0.5", ORANGE),
                                 ("first4_r2", "X1–4", GREEN), ("oracle_r2", "Oracle, pairs 1–2", INK)]),
        ("B    Selection at PIP > 0.5", [("tpr", "True positive rate", BLUE), ("fdp", "False discovery proportion", ORANGE)]),
        ("C    Full R² minus masked R²", [("full_minus_selected_r2", "PIP > 0.5", ORANGE),
                                         ("full_minus_first4_r2", "X1–4", GREEN)]),
        ("D    Recall by input set", [("recall_x1_4", "X1–4", BLUE), ("recall_x5_10", "X5–10", GREEN)]),
    )
    for i, (ax, (title, series)) in enumerate(zip(fig.subplots(2, 2).flat, panels)):
        ax.set_title(title, loc="left", pad=33, fontsize=12, color=INK, weight="bold")
        for j, (key, label, color) in enumerate(series):
            mean, low, high = stats[key][:5].T
            x = ticks + (j - (len(series) - 1) / 2) * .072
            if len(seeds) > 1:
                ax.vlines(x, low, high, color=color, lw=1.35)
                ax.plot(np.tile(x, 2), np.r_[low, high], "_", color=color, ms=5)
            ax.plot(x, mean, marker="os^D"[j], color=color, ms=5, lw=1.7,
                    ls="--" if key == "oracle_r2" else "-", label=label)
        if i in (1, 3):
            ax.set(ylim=(-.05, 1.05), yticks=np.linspace(0, 1, 6))
        if i == 2:
            ax.axhline(0, color=INK, lw=.7, zorder=0)
            lo, hi = ax.get_ylim()
            ax.set_ylim(min(lo, -.002), max(hi, .002))
        ax.set_xlim(-.35, 4.35)
        ax.set_xticks(ticks, labels if i >= 2 else [])
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=len(series), frameon=False,
                  fontsize=9, borderaxespad=0, handlelength=1.5, handletextpad=.5, columnspacing=1.3)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#DFE6EC", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, labelsize=9, colors=INK)
    fig.text(.53, .035, "Population signal variance share of pairs 1 and 2", ha="center", color=INK, size=11)
    fig.savefig(path, dpi=200)


def _inclusion(path, main, control):
    def probability(p):
        if p == 0 or p == 1:
            return str(int(p))
        return f"{p:.4f}".lstrip("0").rstrip("0")

    seeds, stats = main
    matched, swap = control
    lines = [(i, f"t = {t:g}", len(seeds), stats, i) for i, t in enumerate(LEVELS)]
    if matched:
        lines.extend([(5.7, "Matched t = 1", len(matched), swap, 0),
                      (6.7, "Swapped", len(matched), swap, 1)])
    fig = Figure(figsize=(15.5, 6.4 if matched else 4.9), facecolor="white")
    ax = fig.add_axes([.012, .04, .975, .94])
    ax.set_xlim(-2.85, 14.85)
    ax.set_ylim(lines[-1][0] + .55, -2.95)
    ax.axis("off")
    ax.text(-2.7, -2.44, "Input and pair inclusion", fontsize=18, weight="bold", color=INK)
    ax.text(-2.7, -1.97, "Seed means with 95% bootstrap intervals. A single number denotes no variation across seeds. "
            "Joint probabilities count both inputs open in the same draw.", color=INK, fontsize=11)
    palette = LinearSegmentedColormap.from_list("inclusion", ["#EEF4F6", "#8ECFCB", "#367EA8", "#14395D"])
    for start, ncols, prefix, title in (
        (0, 10, "pip_x", "Marginal PIP"),
        (10.35, 5, "joint_pair", "Joint opening probability"),
    ):
        ax.text(start - .48, -1.36, title, color=INK, weight="bold", fontsize=12)
        for j in range(1, ncols + 1):
            label = f"X{j}" if ncols == 10 else f"X{2*j-1} + X{2*j}"
            ax.text(start + j - 1, -.76, label, ha="center", color=INK, size=10)
        for y, _, n, block, i in lines:
            for j in range(1, ncols + 1):
                x = start + j - 1
                m, lo, hi = block[f"{prefix}{j}"][i]
                fg = "white" if m > .63 else "#102538"
                ax.fill_between([x - .49, x + .49], y - .48, y + .48, color=palette(m), lw=0)
                show_interval = n > 1 and hi > lo
                ax.text(x, y - (.13 if show_interval else 0), probability(m), color=fg, fontsize=11,
                        ha="center", va="center", weight="bold")
                if show_interval:
                    ax.text(x, y + .2, f"{probability(lo)}–{probability(hi)}",
                            color=fg, fontsize=8, ha="center", va="center")
    for y, label, n, _, _ in lines:
        ax.text(-2.7, y, label, color=INK, va="center", size=10, weight="bold")
        ax.text(-.68, y, f"n = {n}", color=INK, ha="right", va="center", size=9)
    if matched:
        ax.text(-2.7, 4.98, "Reverse control     /     Pairs 1 ↔ 3 and 2 ↔ 4 exchange variance shares",
                fontsize=10, color=INK, weight="bold")
    fig.savefig(path, dpi=200)


def summarize(records, root=Path(".")):
    """Include finite collapses. Incomplete quintets never enter the trend."""
    rows = {}
    for (seed, t), record in records.items():
        if (t in LEVELS or t == "swap") and record["status"] == "ok":
            values = _metrics(record)
            if np.isfinite(list(values.values())).all() and np.isfinite(record["pip"]).all():
                rows[seed, t] = values
    main = _paired(rows, SEEDS, LEVELS)
    control = _paired(rows, CONTROLS, (1, "swap"))
    _table(root / "results/bnn/summary.csv", records, rows, main, control)
    if main[0]:
        figures = root / "figures/bnn"
        figures.mkdir(parents=True, exist_ok=True)
        _recovery(figures / "recovery.png", main)
        _inclusion(figures / "inclusion.png", main, control)
        for key in ("recall_x5_10", "full_r2"):
            m, lo, hi = main[1][key][-1]
            interval = f" [95% CI {lo:.5g}, {hi:.5g}]" if len(main[0]) > 1 else ""
            print(f"{key} (1 - 0), n={len(main[0])}: {m:.5g}{interval}")
