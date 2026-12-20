"""Read fixed formal draws on P2's check points without fitting or resampling."""
import json

import numpy as np
import pandas as pd
import torch

from . import common as c, design
from ..recovery.projection_predict import decoder

STEPS = (0, 20, 40, 80, 120, 1000)
SHAPES = ("square", "product", "sin_product")
METRICS = ("true_check_r2", "teacher_mean_mse", "teacher_draw_mse",
           "predictive_variance", "path_density", "no_path", "h1", "h2")


@torch.no_grad()
def measure(dec, x, truth, teacher, draws):
    # The saved value already includes that step's conditional output transform.
    xi = torch.as_tensor(draws, device=x.device)
    if xi.shape != (500, dec.layout.dim):
        raise ValueError(f"Unexpected joint draws: {xi.shape}")
    pred = torch.cat([dec(block, xi) for block in x.split(512)], dim=1).double()
    mu = pred.mean(0)
    paths = dec.paths(xi).double()
    pip = dec.events(xi)["active"].double().mean(0)
    h1, h2 = pip[20:].reshape(2, 20).sum(1)
    stats = torch.stack((1 - (mu - truth).square().mean() / 2.25,
                         (mu - teacher).square().mean(),
                         (pred - teacher).square().mean(),
                         (pred - mu).square().mean(),
                         paths.mean(), (paths == 0).double().mean(), h1, h2))
    return stats.cpu().numpy()


def rows(shape, seed, device):
    case = ("formal", shape, seed, 2000)
    folder = c.folder(*case)
    dec = decoder(20, device)
    with np.load(folder / "starts/P2.npz") as start, np.load(folder / "data.npz") as data:
        cfg = json.loads(str(start["config"]))
        if tuple(cfg["case"]) != case or cfg["source"] != "P2":
            raise ValueError(f"Mismatched P2 archive for {case}")
        points = start["check_x"]
        x = torch.as_tensor(points, device=device)
        teacher = torch.as_tensor(start["check_y"], device=device)
        truth = torch.as_tensor(design.values(design.components(data), points).sum(1),
                                dtype=torch.float64, device=device)
        if x.shape != (2048, 20) or teacher.shape != (2048,):
            raise ValueError(f"Unexpected check set for {case}")

    for method in ("N0", "N1", "N2", "N3", "N4", "N5"):
        with np.load(folder / "bnn" / f"{method}.npz") as fit:
            cfg = json.loads(str(fit["config"]))
            if tuple(cfg["case"]) != case or cfg["method"] != method:
                raise ValueError(f"Mismatched fit for {case}, {method}")
            np.testing.assert_array_equal(fit["step"], STEPS)
            hidden = fit["group_pip"][:, 20:].reshape(len(STEPS), 2, 20).sum(2, dtype=float)
            structural = np.column_stack((fit["path_density"], fit["no_path"], hidden))
            for step, draws, expected in zip(STEPS, (*fit["early_xi"], fit["xi"]),
                                              structural, strict=True):
                v = measure(dec, x, truth, teacher, draws)
                np.testing.assert_allclose(v[4:], expected, atol=2e-6, rtol=0)
                np.testing.assert_allclose(v[2], v[1] + v[3], rtol=1e-10, atol=1e-12)
                yield dict(shape=shape, n=2000, seed=seed, method=method, step=step,
                           **dict(zip(METRICS, v, strict=True)))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    table = pd.DataFrame(row for shape in SHAPES for seed in c.FRESH
                         for row in rows(shape, seed, device))
    if len(table) != 1080 or not np.isfinite(table[list(METRICS)]).all().all():
        raise ValueError("Incomplete or nonfinite dynamics")
    table.to_csv(c.RESULTS / "transfer_dynamics.csv", index=False, lineterminator="\n",
                 float_format="%.12g")
    print(f"transfer_dynamics: {len(table)} rows ({device})")


if __name__ == "__main__":
    main()
