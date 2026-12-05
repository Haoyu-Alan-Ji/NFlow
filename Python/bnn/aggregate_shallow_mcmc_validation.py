#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from ..metric import _skl_grid


def pair_density_grid(x, y, n_grid=120):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != 2 or y.shape[1] != 2:
        raise ValueError("x and y must be n x 2")
    both = np.vstack([x, y])
    lo = np.quantile(both, 0.005, axis=0)
    hi = np.quantile(both, 0.995, axis=0)
    pad = 0.10 * (hi - lo + 1e-8)
    lo, hi = lo - pad, hi + pad
    gx = np.linspace(lo[0], hi[0], int(n_grid))
    gy = np.linspace(lo[1], hi[1], int(n_grid))
    xx, yy = np.meshgrid(gx, gy)
    pts = np.vstack([xx.ravel(), yy.ravel()])
    px = gaussian_kde(x.T)(pts).reshape(xx.shape)
    py = gaussian_kde(y.T)(pts).reshape(xx.shape)
    px = np.maximum(px, 1e-300)
    py = np.maximum(py, 1e-300)
    px /= px.sum()
    py /= py.sum()
    value = _skl_grid(px, py, eps=1e-300)
    return float(value), (gx, gy, xx, yy, px, py)


def _load_pair(seed_dir: Path, pair_targets):
    z = np.load(seed_dir / "true_active_draws.npz", allow_pickle=False)
    active_idx = z["active_idx"].astype(int)
    pos = {int(target): j for j, target in enumerate(active_idx)}
    pair_targets = [int(x) for x in pair_targets]
    if any(target not in pos for target in pair_targets):
        raise RuntimeError(f"selected targets {pair_targets} not found in saved true-active draws")
    cols = [pos[target] for target in pair_targets]
    return {
        "idx": np.asarray(pair_targets, dtype=int),
        "vi_active": z["vi_active"][:, cols].astype(bool),
        "vi_strength": z["vi_strength"][:, cols].astype(float),
        "mcmc_active": z["mcmc_active"][:, cols].astype(bool),
        "mcmc_strength": z["mcmc_strength"][:, cols].astype(float),
    }


def _pair_joint_counts(seed_dir: Path, pair_targets):
    z = _load_pair(seed_dir, pair_targets)
    vi_joint = np.all(z["vi_active"], axis=1)
    mcmc_joint = np.all(z["mcmc_active"], axis=1)
    return int(vi_joint.sum()), int(mcmc_joint.sum())


def _density_plot(seed_dir: Path, output_dir: Path, pair_targets, pair_skls, tag: str, seed: int):
    z = _load_pair(seed_dir, pair_targets)
    idx = z["idx"]
    va = z["vi_active"]
    vs = z["vi_strength"]
    ma = z["mcmc_active"]
    ms = z["mcmc_strength"]
    vmask = np.all(va, axis=1)
    mmask = np.all(ma, axis=1)
    vx = vs[vmask]
    mx = ms[mmask]
    if len(vx) < 50 or len(mx) < 50:
        raise RuntimeError("insufficient joint-active draws for density plot")

    joint_skl, payload = pair_density_grid(vx, mx)
    gx, gy, xx, yy, pv, pm = payload

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    lv = np.quantile(pv[pv > 0], [0.70, 0.85, 0.95])
    lm = np.quantile(pm[pm > 0], [0.70, 0.85, 0.95])
    ax.contour(xx, yy, pv, levels=np.unique(lv), linestyles="-")
    ax.contour(xx, yy, pm, levels=np.unique(lm), linestyles="--")
    ax.plot([], [], linestyle="-", label="DSS-LVR")
    ax.plot([], [], linestyle="--", label="MCMC")
    ax.set_xlabel(f"Predictor x{idx[0] + 1} slab strength")
    ax.set_ylabel(f"Predictor x{idx[1] + 1} slab strength")
    ax.set_title(
        f"Seed {seed}: best true-active pair; joint SKL={joint_skl:.3f}"
    )
    ax.text(
        0.02, 0.02,
        f"marginal SKL: {pair_skls[0]:.3f}, {pair_skls[1]:.3f}",
        transform=ax.transAxes, fontsize=8, alpha=0.75,
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{tag}_joint_density.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{tag}_joint_density.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for j, ax in enumerate(axes):
        vj = vs[va[:, j], j]
        mj = ms[ma[:, j], j]
        allv = np.concatenate([vj, mj])
        lo, hi = np.quantile(allv, [0.005, 0.995])
        pad = 0.10 * (hi - lo + 1e-8)
        grid = np.linspace(lo - pad, hi + pad, 250)
        ax.plot(grid, gaussian_kde(vj)(grid), linestyle="-", label="DSS-LVR")
        ax.plot(grid, gaussian_kde(mj)(grid), linestyle="--", label="MCMC")
        ax.set_xlabel(f"Predictor x{idx[j] + 1} slab strength")
        ax.set_ylabel("Density")
        ax.set_title(f"marginal SKL={pair_skls[j]:.3f}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{tag}_marginal_density.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{tag}_marginal_density.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return joint_skl, len(vx), len(mx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/bnn")
    ap.add_argument("--condition", default="relu")
    ap.add_argument("--min-joint-draws", type=int, default=50)
    args = ap.parse_args()

    base = Path(args.root) / "shallow_mcmc_validation"
    rows = []
    target_tables = []

    for p in sorted((base / "seeds").glob("seed_*/summary.json")):
        q = json.loads(p.read_text())
        if q.get("condition") != args.condition:
            continue
        seed = int(q["seed"])
        seed_dir = p.parent
        t = pd.read_csv(seed_dir / "target_metrics.csv")
        t.insert(0, "seed", seed)
        target_tables.append(t)

        active = t[
            t["truth_active"].astype(bool)
            & np.isfinite(pd.to_numeric(t["active_skl"], errors="coerce"))
        ].copy()
        active["active_skl"] = pd.to_numeric(active["active_skl"], errors="coerce")
        active = active.sort_values(["active_skl", "target"]).reset_index(drop=True)
        if len(active) < 2:
            q.update({
                "seed_dir": str(seed_dir),
                "best_pair_target_1": np.nan,
                "best_pair_target_2": np.nan,
                "best_pair_skl_1": np.nan,
                "best_pair_skl_2": np.nan,
                "best_pair_skl_mean": np.nan,
                "best_pair_vi_joint_draws": 0,
                "best_pair_mcmc_joint_draws": 0,
            })
            rows.append(q)
            continue

        best2 = active.iloc[:2]
        pair_targets = best2["target"].astype(int).tolist()
        pair_skls = best2["active_skl"].astype(float).tolist()
        vi_joint, mcmc_joint = _pair_joint_counts(seed_dir, pair_targets)
        q.update({
            "seed_dir": str(seed_dir),
            "best_pair_target_1": int(pair_targets[0]),
            "best_pair_target_2": int(pair_targets[1]),
            "best_pair_skl_1": float(pair_skls[0]),
            "best_pair_skl_2": float(pair_skls[1]),
            "best_pair_skl_mean": float(np.mean(pair_skls)),
            "best_pair_skl_sum": float(np.sum(pair_skls)),
            "best_pair_vi_joint_draws": int(vi_joint),
            "best_pair_mcmc_joint_draws": int(mcmc_joint),
        })
        rows.append(q)

    if not rows:
        raise SystemExit("no completed MCMC validation seeds found")

    df = pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)
    valid = df[
        np.isfinite(df["best_pair_skl_mean"])
        & (df["best_pair_vi_joint_draws"] >= int(args.min_joint_draws))
        & (df["best_pair_mcmc_joint_draws"] >= int(args.min_joint_draws))
    ].copy()
    if valid.empty:
        raise RuntimeError("no seed has two finite true-active SKLs and enough joint-active draws")

    # Selection is intentionally based only on the two best truth-active
    # marginal SKLs within each seed. Zero-JS is reported but never used to
    # choose the density figure.
    valid = valid.sort_values([
        "best_pair_skl_mean", "best_pair_skl_sum", "seed"
    ])
    best = valid.iloc[0]
    pair_targets = [int(best["best_pair_target_1"]), int(best["best_pair_target_2"])]
    pair_skls = [float(best["best_pair_skl_1"]), float(best["best_pair_skl_2"])]

    out = Path("results/bnn/shallow") / args.condition
    figures = Path("figures/bnn/shallow") / args.condition
    figures.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "seed_metrics.csv", index=False)
    if target_tables:
        pd.concat(target_tables, ignore_index=True).to_csv(
            out / "target_metrics_all.csv", index=False
        )

    joint_skl, vi_joint, mcmc_joint = _density_plot(
        Path(best["seed_dir"]),
        figures,
        pair_targets,
        pair_skls,
        "best_true_pair",
        int(best["seed"]),
    )

    selected = {
        "selection_rule": (
            "within each seed, choose the two truth-active predictors with the smallest "
            "finite marginal Active SKL; among seeds with enough joint-active draws, "
            "choose the pair with the smallest mean of those two SKLs; Zero JS is not "
            "used for figure selection"
        ),
        "seed": int(best["seed"]),
        "target_1_zero_based": int(pair_targets[0]),
        "target_2_zero_based": int(pair_targets[1]),
        "predictor_1_one_based": int(pair_targets[0] + 1),
        "predictor_2_one_based": int(pair_targets[1] + 1),
        "marginal_skl_1": float(pair_skls[0]),
        "marginal_skl_2": float(pair_skls[1]),
        "pair_skl_mean": float(np.mean(pair_skls)),
        "seed_zero_js": float(best["zero_js"]),
        "joint_skl": float(joint_skl),
        "vi_joint_active_draws": int(vi_joint),
        "mcmc_joint_active_draws": int(mcmc_joint),
    }
    (out / "selected_true_pair.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )

    cols = [
        "seed", "active_skl", "zero_js", "n_valid_active_skl",
        "best_pair_target_1", "best_pair_target_2",
        "best_pair_skl_1", "best_pair_skl_2", "best_pair_skl_mean",
        "best_pair_vi_joint_draws", "best_pair_mcmc_joint_draws",
    ]
    print(df[cols].to_string(index=False))
    print("\nSelected true-active pair:")
    print(json.dumps(selected, indent=2))
    print(f"\nFigures saved in: {figures}")


if __name__ == "__main__":
    main()
