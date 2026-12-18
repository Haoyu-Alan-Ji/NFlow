"""Descriptive, paired summaries of a small set of experiments. No model fitting."""
import csv

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


SEEDS = (561, 562, 563, 564, 565)
EPOCHS = (300, 300, 301, 350, 500, 1000, 2000)
LABELS = {"product": "Product", "product_sine": "Product + sine", "sine": "Sine",
          "normal": "Learned gates", "all_on": "All inputs", "true_only": "True inputs only"}
INK, RED = "#1C3048", "#AF3D18"
SEED_COLORS = ("#4285B6", "#0A9A84", "#9A61AD", "#C18B1F", "#CD5D81")


def _metrics(r, fixed):
    fields = ["train_r2", "test_r2", "ols_r2", "train_mse", "test_mse",
              "pred_sd", "signal_var", "near_constant"]
    if not fixed:
        fields += ["tpr", "fdp", "n_selected", "auprc", "n_pairs", "exact",
                   "empty_fraction", "path_density"]
    out = {k: float(r[k]) for k in fields}
    out["test_minus_ols_r2"] = out["test_r2"] - out["ols_r2"]
    out["train_minus_test_r2"] = out["train_r2"] - out["test_r2"]
    for key in ("r2", "var"):
        trace = np.asarray(r[f"diag_{key}"])
        out[f"switch_delta_{key}"] = trace[1] - trace[0]
        out[f"final_minus_open_{key}"] = trace[-1] - trace[0]
    if not fixed:
        all_pip = np.asarray(r["pip"])
        pip = all_pip[:10]
        both = (pip > .5).reshape(5, 2).all(axis=1)
        out["pip_noise_mean"] = all_pip[10:].mean()
        for prefix, values in [("pip_x", pip), ("selected_x", pip > .5),
                               ("both_selected_pair", both), ("joint_pair", r["joint"])]:
            out.update({f"{prefix}{j}": float(v) for j, v in enumerate(values, 1)})
    for i, basis in enumerate(("L", "D")):
        pred = np.asarray(r["pred_coef"])[:, i]
        target = np.asarray(r["target_coef"])[:, i]
        err = pred - target
        out[f"{basis}_target"] = target[0]
        out[f"{basis}_pred"] = pred.mean()
        out[f"{basis}_mae"] = np.abs(err).mean()
        for j in range(5):
            out[f"{basis}{j+1}_pred"] = pred[j]
            out[f"{basis}{j+1}_error_abs_if_zero_target"] = abs(err[j]) if target[j] == 0 else err[j]
    return out


def _mean(a):
    # Failed fits have no score. Constant predictions and negative R² are retained.
    n = np.isfinite(a).sum(axis=0)
    return np.divide(np.nansum(a, axis=0), n, where=n > 0, out=np.full(np.shape(n), np.nan))


def _csv(path, rows):
    def cell(v, compact):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return ""
            if compact:
                return f"{v:.6g}"
        return v

    by_seed = path.stem.endswith("_by_seed")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        for row in rows:
            # Retain the exact design coordinate and unrounded per-seed data.
            writer.writerow([cell(v, not by_seed and row[0] != "alpha") for v in row])


def _tables(stage, root, names, alphas, records, values, fixed):
    results = root / "results/bnn/homogeneous"
    data = root / "data/bnn/homogeneous"
    for path in (results, data):
        path.mkdir(parents=True, exist_ok=True)
    contrasts = ("train_r2", "test_r2", "pred_sd", "L_pred", "D_pred", "tpr", "fdp",
                 "n_pairs", "empty_fraction")
    paired = {k: v - v[:, :1] for k, v in values.items() if k in contrasts}
    by_seed = [["seed", "condition", "alpha", "status",
                *(f"{k}_minus_{names[0]}" for k in paired), *values]]
    summary = [["metric", *names, *(f"{x} minus {names[0]}" for x in names[1:])],
               ["alpha", *alphas], ["valid_n"], ["failed_seeds"], ["missing_seeds"]]
    good = np.zeros((len(SEEDS), len(names)), bool)
    for j, name in enumerate(names):
        status = []
        for i, seed in enumerate(SEEDS):
            state = records.get((seed, name), {}).get("status", "missing")
            status.append(state)
            good[i, j] = state == "ok"
            by_seed.append([seed, name, alphas[j], state, *(a[i, j] for a in paired.values()),
                            *(a[i, j] for a in values.values())])
        summary[2].append(good[:, j].sum())
        for row, state in zip(summary[3:5], ("failed", "missing")):
            row.append(" ".join(str(s) for s, v in zip(SEEDS, status) if v == state))
    summary[2].extend((good[:, 1:] & good[:, :1]).sum(axis=0))
    for key, a in values.items():
        delta = a[:, 1:] - a[:, :1]
        summary.append([key, *_mean(a), *_mean(delta)])
        if key in ("exact", "near_constant"):
            summary.append([key + "_count", *np.nansum(a, axis=0).astype(int)])
    _csv(data / f"{stage}_by_seed.csv", by_seed)
    _csv(results / f"{stage}.csv", [row + [""] * (2*len(names) - len(row)) for row in summary])
    if not values:
        return {}
    diag = {}
    for key in ("diag_train_r2", "diag_r2", "diag_var", "diag_ll", "diag_kl",
                *(() if fixed else ("diag_empty", "diag_active", "diag_closed"))):
        shape = (7, 3) if key in ("diag_active", "diag_closed") else (7,)
        x = np.full((len(SEEDS), len(names), *shape), np.nan)
        for i, seed in enumerate(SEEDS):
            for j, name in enumerate(names):
                if good[i, j]:
                    x[i, j] = records[seed, name][key]
        if x.ndim == 3:
            diag[key] = x
        else:
            for k, layer in enumerate(("input", "hidden1", "hidden2")):
                diag[f"{key}_{layer}"] = x[:, :, :, k]
    gates = [["condition", "epoch", "readout", "valid_n", *diag]]
    for j, name in enumerate(names):
        for k, epoch in enumerate(EPOCHS):
            readout = "all_on" if k == 0 else (name if fixed else "normal")
            gates.append([name, epoch, readout, good[:, j].sum(), *(_mean(x[:, j])[k] for x in diag.values())])
    _csv(results / f"{stage}_gates.csv", gates)
    return diag


def _figure(title, caption, nrows, ncols, legend=(), height=2.2):
    h = nrows * height + 1.95
    fig = Figure(figsize=(13.2, h), facecolor="white")
    fig.subplots_adjust(left=.077, right=.98, top=1-1.57/h, bottom=.55/h,
                        hspace=.39, wspace=.22)
    fig.text(.077, 1-.38/h, title, color=INK, weight="bold", size=17)
    fig.text(.077, 1-.68/h, caption, color=INK, size=10)
    marks = [Line2D([], [], color=c, label=str(s), lw=1, marker="o", ms=4)
             for s, c in zip(SEEDS, SEED_COLORS)]
    marks.append(Line2D([], [], color=INK, label="Seed mean", marker="D", ms=5, lw=2))
    for label in legend:
        marks.append(Line2D([], [], color=RED, label=label, ls="--", lw=1.7))
    fig.legend(handles=marks, loc="lower left", bbox_to_anchor=(.077, 1-1.08/h),
               borderaxespad=0, borderpad=0, frameon=False, ncol=len(marks), fontsize=9.5)
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#DFE6EC", lw=.75)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5, labelsize=9, colors=INK)
    return fig, axes


def _traces(ax, x, y, reference=None, offset=.026):
    for i, color in enumerate(SEED_COLORS):
        ax.plot(x + offset*(i-2), y[i], lw=1, color=color, alpha=.78, marker="o", ms=4)
    ax.plot(x, _mean(y), color=INK, marker="D", mec="white", mew=.6, ms=6, lw=2)
    if reference is not None:
        ax.plot(x, reference, color=RED, ls="--", lw=1.7)
    ax.margins(x=.08, y=.15)


def _learning(path, names, alpha, labels, v, fixed, curve, counts):
    if fixed:
        panels = [("test_r2", "Test signal R²"), ("train_r2", "Training signal R²"),
                  ("test_mse", "Test signal MSE"), ("pred_sd", "Test prediction SD")]
    else:
        panels = [("test_r2", "Test signal R²"), ("test_minus_ols_r2", "Test R² minus OLS R²"),
                  ("tpr", "Input recall"), ("fdp", "False discovery proportion"),
                  ("n_pairs", "Complete pairs selected"), ("empty_fraction", "Draws with no complete path")]
    fig, axes = _figure("Signal recovery" if fixed else "Signal recovery and input selection",
                        counts + "    •    OLS uses the five true products and noisy training responses.",
                        2, len(panels)//2, ("OLS mean in panel A",), height=2.58)
    x = np.asarray(alpha) if curve else np.arange(len(names))
    ticks = ([f"{v:.4f}".rstrip("0").rstrip(".") for v in alpha] if curve else labels)
    for j, (ax, (key, title)) in enumerate(zip(axes.flat, panels)):
        _traces(ax, x, v[key], _mean(v["ols_r2"]) if j == 0 else None, 0 if curve else .024)
        ax.set_title(f"{chr(65+j)}    {title}", loc="left", weight="bold", color=INK, size=11, pad=9)
        if key in ("tpr", "fdp", "empty_fraction"):
            ax.set(ylim=(-.06, 1.06), yticks=(0, .25, .5, .75, 1))
        if key == "n_pairs":
            ax.set(ylim=(-.3, 5.3), yticks=range(6))
        if curve:
            ax.invert_xaxis()
            ax.set_xticks(x, ticks, rotation=65, ha="right")
        else:
            ax.set_xticks(x, ticks)
    if curve:
        fig.subplots_adjust(hspace=.64, bottom=.15)
        fig.text(.53, .025, "Population variance explained by products (α)", ha="center", color=INK)
    fig.savefig(path, dpi=180)


def _facets(path, data, labels, title, caption, panels, ticks, *, components=False):
    fig, axes = _figure(title, caption, len(labels), len(panels),
                        ("True coefficient (L, D)",) if components else ())
    x = np.arange(len(ticks))
    for j, (key, heading) in enumerate(panels):
        column = axes[:, j]
        column[0].set_title(heading, loc="left", pad=10, weight="bold", color=INK, size=11)
        for i, ax in enumerate(column):
            if not j:
                ax.set_ylabel(labels[i], color=INK, fontsize=10, weight="bold")
            if components:
                prefix = key + "{}_pred" if key in ("L", "D") else "joint_pair{}"
                scores = np.column_stack([data[prefix.format(k)][:, i] for k in range(1, 6)])
                target = np.repeat(_mean(data[key+"_target"][:, i]), 5) if key in ("L", "D") else None
                _traces(ax, x, scores, target, offset=.053)
            else:
                ax.axvspan(-.4, 1.4, color="#EAF0F5", zorder=-1)
                _traces(ax, x, data[key][:, i], offset=.043)
            ax.set_xticks(x, ticks if i == len(labels)-1 else [])
        low = min(0., min(a.get_ylim()[0] for a in column))
        high = max(a.get_ylim()[1] for a in column)
        if key in ("joint", "diag_empty"):
            low, high = -.06, 1.06
        for ax in column:
            ax.set_ylim(low, high)
    fig.savefig(path, dpi=180)


def summarize(records, root, stage):
    """Summarize successes without dropping anomalous scores or hiding failed seeds."""
    fixed = stage == "branches"
    index, alpha = {}, {}
    for r in records:
        name = r["branch"] if fixed else r["name"]
        key = int(r["seed"]), name
        if key in index:
            raise ValueError(f"Repeated record for {key}")
        index[key], alpha[name] = r, float(r["alpha"])
    names = ["normal", "all_on", "true_only"] if fixed else sorted(alpha, key=alpha.get, reverse=True)
    if not names:
        raise ValueError("Expected at least one condition")
    alphas = [alpha.get(k, np.nan) for k in names]
    labels = [LABELS.get(k, f"α = {a:g}") for k, a in zip(names, alphas)]
    v = {}
    for j, name in enumerate(names):
        for i, seed in enumerate(SEEDS):
            r = index.get((seed, name))
            if r and r["status"] == "ok":
                for key, value in _metrics(r, fixed).items():
                    if key not in v:
                        v[key] = np.full((len(SEEDS), len(names)), np.nan)
                    v[key][i, j] = value
    diag = _tables(stage, root, names, alphas, index, v, fixed)
    if not diag:
        return
    path = root / "figures/bnn/homogeneous"
    path.mkdir(parents=True, exist_ok=True)
    counts = f"{np.isfinite(v['test_r2']).sum()} of {v['test_r2'].size} fits"
    if fixed:
        counts += f"    •    {LABELS[records[0]['name']]}"
    _learning(path / f"{stage}_learning.png", names, alphas, labels, v, fixed, stage == "curve", counts)
    component_panels = [("L", "Standardized product (L)"), ("D", "Orthogonal residual (D)")]
    gate_panels = [("diag_r2", "Test signal R²"), ("diag_var", "Test prediction variance")]
    if fixed:
        gate_panels.insert(0, ("diag_train_r2", "Training signal R²"))
    else:
        component_panels.append(("joint", "Both inputs open in a draw"))
        gate_panels.append(("diag_empty", "Draws with no complete path"))
    _facets(path / f"{stage}_components.png", v, labels, "Recovery of the five interactions",
            counts + "    •    Joint projection of the posterior mean onto all ten basis terms on test rows.",
            component_panels, [f"X{i}, X{i+1}" for i in range(1, 10, 2)], components=True)
    _facets(path / f"{stage}_gates.png", diag, labels, "Readout before and after switching the gates",
            counts + "    •    Shaded region shows two readouts of the same draws after update 300. Later points follow each indicated update.",
            gate_panels, ["300\nopen", "300\nswitch", "301", "350", "500", "1,000", "2,000"])
