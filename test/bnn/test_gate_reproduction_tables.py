"""Reference support, density, continuous prediction and paired-t calculations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch

from experiments.bnn.gate_reproduction import base, scoring, tables
from experiments.bnn.fit import LAYOUT


def artificial():
    """Four draws, one PIP tie, exactly two connected draws, and one nonzero scalar path."""
    x = np.zeros((6, 200), np.float32)
    x[:, 0] = [-1, 1, 2, -2, 3, 4]
    data = dict(X=x, signal=x[:, 0], feature_true=np.arange(200) < 10,
                train_idx=np.arange(3), test_idx=np.arange(3, 6))
    xi = torch.zeros(4, LAYOUT.dim)
    for w, _ in LAYOUT.blocks:
        xi[:, w.start] = 1.
    v = xi[:, LAYOUT.J:LAYOUT.J+LAYOUT.G]
    v[:3, 0] = 1.
    v[[0, 2], 1] = 1.
    v[[0, 1, 3], 200] = 1.
    v[:3, 220] = 1.
    return data, xi


class FinalScores(unittest.TestCase):
    def test_gates_and_masks(self):
        data, xi = artificial()
        initial = torch.get_rng_state()
        for gate, width, multiplier in ((tables.ORIGINAL, 1., .5), (tables.SMOOTH, 1., 1.),
                                        (tables.SMOOTH, 2., .5)):
            row = scoring.score(data, xi, gate, width)
            pred = .5*multiplier**3*np.maximum(data["X"][:, 0], 0)
            np.testing.assert_array_equal(row["test_pred"], pred[3:])
            np.testing.assert_array_equal(row["train_pred"], pred[:3])
            f = data["signal"][3:].astype(float)
            self.assertAlmostEqual(row["r2"], 1-((pred[3:]-f)**2).mean()/f.var())
            self.assertEqual(row["pip"][1], .5)
            np.testing.assert_array_equal(row["selected"], [1])
            self.assertEqual((row["tp"], row["fn"], row["fp"]), (1, 9, 0))
            self.assertEqual(row["dparam"], 3/4420)
            self.assertAlmostEqual(row["network_density"], 8/(4*4420), places=10)
            self.assertAlmostEqual(row["path_density"], 3/(4*80000), places=10)
            self.assertEqual(row["no_path"], .5)
            self.assertEqual((row["x_open"], row["h1"], row["h2"]), (1.25, .75, .75))
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))

    def test_disconnected_and_dense(self):
        data, xi = artificial()
        for value in (0, 1):
            xi[:, LAYOUT.J:LAYOUT.J+LAYOUT.G] = value
            row = scoring.score(data, xi, tables.SMOOTH, 1.)
            self.assertEqual(row["all_selected"], value)
            for name in ("dparam", "network_density", "path_density"):
                self.assertEqual(row[name], value)
            for name in ("empty", "near_constant", "no_path"):
                self.assertEqual(row[name], 1-value)
        xi[0, 0] = float("nan")
        with self.assertRaises(FloatingPointError):
            scoring.score(data, xi, tables.ORIGINAL, 1.)


def toy_frames(root, width, failure=False):
    data, xi = artificial()
    stats = scoring.score(data, xi, tables.ORIGINAL, 1.)
    arrays = {k: v for k, v in stats.items() if isinstance(v, np.ndarray)}
    row = {k: v for k, v in stats.items() if k not in arrays}
    np.savez(root/"example.npz", **arrays)
    records = []
    for stage, options in (("development", base.WIDTHS), ("main", sorted({1., 2., width})),
                           ("transfer", [width])):
        for seed in base.DEV if stage == "development" else base.FORMAL:
            for gate, scale in [(tables.ORIGINAL, 1.), *[(tables.SMOOTH, w) for w in options]]:
                dgp = "sine" if stage != "transfer" else "product"
                info = dict(stage=stage, dgp=dgp, seed=seed, gate_type=gate, gate_scale=scale,
                            path="example.npz", source="test", steps=2000, draws=500, train_s=9.)
                if failure and stage == "transfer" and seed == base.FORMAL[0] and gate == tables.ORIGINAL:
                    records.append(dict(info, status="failed", error="bad score"))
                else:
                    records.append(dict(info, status="ok", **row))
    return tables.collect(records[::-1], width, root)


class Tables(unittest.TestCase):
    def test_small_sample_and_finite_outlier(self):
        ci = tables.mean_ci([1., 3., np.inf, np.nan])
        self.assertEqual(ci["n"], 2)
        self.assertEqual(ci["mean"], 2.)
        self.assertAlmostEqual(ci["hi"], 2+12.7062047364, places=8)
        self.assertAlmostEqual(ci["lo"], 2-12.7062047364, places=8)
        self.assertTrue(np.isnan(tables.mean_ci([])["mean"]))
        self.assertTrue(np.isnan(tables.mean_ci([-1e6])["lo"]))
        self.assertEqual(tables.mean_ci([0., 1., -1e6])["n"], 3)

    def test_grid_and_csv(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for width, expected in ((2., 156), (1.5, 176)):
                fits, pips = toy_frames(root, width)
                self.assertEqual(len(fits), expected)
                result = tables.aggregate(fits, pips)
                self.assertEqual(len(result["paired"]), expected-48)
                for name, d in dict(fits=fits, inputs=pips, **result).items():
                    tables.write(root/(name+".csv"), d)
                tables.rebuild(root, check=True)
                with self.assertRaises(ValueError):
                    tables.check_grid(pd.concat([fits, fits.head(1)]))
                with self.assertRaises(ValueError):
                    tables.check_grid(fits.iloc[1:])
                pips.loc[0, "pip_1"] = 0.
                with self.assertRaises(ValueError):
                    tables.check_pips(fits, pips)

    def test_pair_by_seed_and_failures(self):
        with TemporaryDirectory() as tmp:
            fits, pips = toy_frames(Path(tmp), 1., failure=True)
        arm = (fits.stage == "transfer") & (fits.gate_type == tables.SMOOTH)
        fits.loc[arm, "r2"] += fits.loc[arm, "seed"]-560
        result = tables.aggregate(fits, pips)
        paired, ci = result["paired"], result["contrasts"]
        paired = paired[paired.stage == "transfer"]
        self.assertTrue(np.isnan(paired.iloc[0].d_r2))
        np.testing.assert_allclose(paired.d_r2.iloc[1:], np.arange(2, 21))
        block = ci[(ci.stage == "transfer") & (ci.metric == "r2")].iloc[0]
        self.assertEqual((block.n_total, block.n_valid, block.n_failed), (20, 19, 1))
        self.assertEqual((block.left_failed, block.right_failed), (0, 1))
        self.assertEqual(block["mean"], 11.)
        self.assertAlmostEqual(block.hi, 11.+2.10092204*np.std(np.arange(2, 21), ddof=1)/np.sqrt(19))
