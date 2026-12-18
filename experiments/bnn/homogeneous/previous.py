"""Describe the saved variance-study predictions without refitting any model."""
import csv
import json

import numpy as np

from ..run import DATA, ROOT, destination, read, save
from ..fit import fingerprint
from .. import design
from .projection import project


SD_T = design.HALF_WIDTH**2 / 3


def correlations():
    nodes, weights = np.polynomial.legendre.leggauss(design.ORDER)
    x = design.HALF_WIDTH * nodes
    t = np.outer(x, x).ravel()
    mass = np.outer(weights, weights).ravel() / 4
    z = (design._terms([t] * 5) - design.MU) / np.sqrt(design.V)
    rho = (mass * (t / SD_T)) @ z
    np.testing.assert_allclose(rho[2:4], 0, atol=1e-13)
    rho[2:4] = 0.  # The two squared trigonometric terms are even.
    return rho


def previous_fit(seed, level, rho):
    tag = level if level == "swap" else f"t{level:.2f}"
    paths = list((DATA / str(seed) / tag).glob("*/fit.npz"))
    if len(paths) != 1:
        raise ValueError(f"Expected one archived fit for {seed} {tag}, found {len(paths)}")
    folder = paths[0].parent
    fit = read(paths[0])
    data = read(folder / "data.npz")
    cfg = json.loads(fit["config"])
    if (fit["status"] != "ok" or data["config"] != fit["config"] or
            (cfg["seed"], cfg["t"]) != (seed, level) or destination(cfg) != folder):
        raise ValueError(f"Mismatched fit and dataset in {folder}")

    train, test = data["train_idx"], data["test_idx"]
    digest = fingerprint(data["X"], data["noise"], train, test)
    if fit["design_hash"] != digest:
        raise ValueError(f"Mismatched design hash in {folder}")
    order = np.random.default_rng(seed + 123456).permutation(design.N)
    np.testing.assert_array_equal(test, order[4000:])
    truth, pred = data["signal"][test].astype(float), fit["pred_full"].astype(float)
    mse = np.mean((truth - pred)**2)
    np.testing.assert_allclose([mse, 1 - mse / truth.var()],
                               [fit["full_mse"], fit["full_r2"]], atol=1e-12, rtol=0)

    # The five component moments are population quantities. Only the final
    # combined signal was centered and scaled over all 5,000 rows.
    x = data["X"][:, :10].astype(float)
    t = x[:, ::2] * x[:, 1::2]
    z = (design._terms(t.T) - design.MU) / np.sqrt(design.V)
    weights = np.sqrt(data["shares"])
    g = (z * weights).sum(axis=1)
    scale = design.TARGET_SD / g.std()
    np.testing.assert_array_equal(
        data["signal"], (design.TARGET_SD * (g - g.mean()) / g.std()).astype(np.float32))
    L = t[test] / SD_T
    remainder = np.sqrt(1. - rho**2)
    D = (z[test] - rho * L) / remainder
    result = project(L, D, truth, pred)
    exact = (scale * weights[:, None]) * np.column_stack((rho, remainder))
    np.testing.assert_allclose(result["truth_coef"], exact, atol=2e-8, rtol=0)
    np.testing.assert_allclose(result["truth_intercept"], -scale * g.mean(), atol=2e-8, rtol=0)
    return dict(**result, seed=seed, case=tag, source=folder.relative_to(ROOT).as_posix(),
                design_hash=digest, prediction_hash=fingerprint(fit["pred_full"]),
                test_idx=test, expected_coef=exact, full_r2=fit["full_r2"])


def main():
    rho = correlations()
    groups = {}
    runs = []
    for level in (*design.LEVELS, "swap"):
        name = {0.: "Balanced", 1.: "Original", "swap": "Reverse"}.get(level, f"t={level}")
        seeds = range(561, 566 if level == "swap" else 581)
        groups[name] = [previous_fit(s, level, rho) for s in seeds]
        runs.extend(groups[name])
    groups["Original (matched)"] = groups["Original"][:5]
    for seed in range(561, 581):
        if len({r["design_hash"] for r in runs if r["seed"] == seed}) != 1:
            raise ValueError(f"Unpaired design for seed {seed}")

    records = {k: np.array([r[k] for r in runs]) for k in runs[0]}
    save(DATA / "homogeneous/previous/coefficients.npz", rho=rho, **records)
    path = ROOT / "results/bnn/homogeneous/previous.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        cols = [f"{b}_{m}" for b in ("L", "D") for m in
                ("truth_mean", "pred_mean", "pred_sd", "mean_error", "mae")]
        writer.writerow(["condition", "n", "pair", "rho_sq", *cols])
        for name, group in groups.items():
            truth = np.stack([r["truth_coef"] for r in group])
            pred = np.stack([r["pred_coef"] for r in group])
            delta = pred - truth
            values = np.stack([truth.mean(0), pred.mean(0), pred.std(0, ddof=1),
                               delta.mean(0), np.abs(delta).mean(0)], axis=-1)
            for j, row in enumerate(values):
                writer.writerow([name, len(group), j+1, f"{rho[j]**2:.9g}",
                                 *(f"{x:.8g}" for x in row.ravel())])
    print("Projection count", len(runs), "rho^2", rho**2)
    print("Max truth coefficient error",
          np.max(np.abs(records["expected_coef"] - records["truth_coef"])))


if __name__ == "__main__":
    main()
