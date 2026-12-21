"""Joint endpoint pairing and small-table reproducibility, using synthetic scores."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.bnn.poly_input import base as c, tables as t


def records():
    for shape, n, width in c.ENVS:
        for i, seed in enumerate(c.SEEDS):
            for method, step in t.CHECKPOINTS:
                teacher = method == "teacher"
                assisted = method == "assisted"
                r2 = -.5 + i/16 + step/8000
                if assisted:
                    r2 += (i % 3 - 1)/4
                if teacher:
                    r2 = .875
                row = dict(shape=shape, n=n, seed=seed, width=width, method=method, step=step,
                           population_r2=r2, test_y_mse=2-r2, teacher_s=1. if teacher or assisted else 0.)
                if not teacher:
                    row.update(h1=1.1 if assisted else 1.3,
                               h2=2.2+(i % 2) if assisted else 2., h1_selected=1, h2_selected=2,
                               second_off=.1, first_only_off=.2, both_on=.7)
                if method in ("plain", "assisted"):
                    row.update(k=3 if assisted else 0, train_s=step/100., fit_s=step/100.+2*assisted,
                               feature_s=float(assisted), hidden_r2=r2-.5*assisted, peak_mb=1200.,
                               extra_weights=3*(2*width+1)*assisted, latent_dim=2000, iaf_params=45000)
                if shape == "sin_product":
                    row.update(g4_pair=.25*r2, g6_pair=.5*r2)
                if shape == "mixed":
                    row["mixed8"] = r2-.125
                yield row


class PolyInputTablesTest(unittest.TestCase):
    def test_paired_checkpoints_and_joint_wins(self):
        data = pd.DataFrame(records()).sample(frac=1, random_state=5)
        fits = t.fits(data)
        self.assertEqual(len(fits), 240)
        self.assertTrue(fits[fits.method == "teacher"].active.isna().all())
        paired = t.differences(fits)
        self.assertEqual(len(paired), 320)
        self.assertFalse(paired.duplicated(t.CASE + ["contrast"]).any())
        rows = paired[paired["shape"] == "sin_product"]
        points = rows[rows.contrast == "assisted1000-plain1000"].sort_values("seed")
        delta = (np.arange(10) % 3 - 1)/4
        np.testing.assert_array_equal(points.d_population_r2, delta)
        np.testing.assert_array_equal(points.d_active, np.arange(10) % 2)
        np.testing.assert_allclose(points.d_sparsity, -(np.arange(10) % 2)/40)
        np.testing.assert_array_equal(points.joint_win, (delta > 0) & (np.arange(10) % 2 == 0))
        np.testing.assert_array_equal(rows[rows.contrast == "assisted2000-assisted1000"]
                                      .d_population_r2, .125)
        self.assertTrue(rows[rows.right_method == "teacher"].joint_win.isna().all())

        stats = t.contrasts(paired)
        by_metric = stats[(stats["shape"] == "sin_product") &
                          (stats.contrast == "assisted1000-plain1000")].set_index("metric")
        score = by_metric.loc["population_r2"]
        self.assertEqual((score.n_pairs, score.wins, score.ties, score.losses, score.joint_wins),
                         (10, 3, 3, 4, 2))
        self.assertEqual(by_metric.loc["h1", "wins"], 10)
        self.assertEqual(by_metric.loc["test_y_mse", "wins"], 3)
        self.assertEqual(by_metric.loc["active", "ties"], 5)
        self.assertAlmostEqual(score.sd, np.std(delta, ddof=1))
        self.assertAlmostEqual(score["mean"], -.025)
        idx = np.random.default_rng(c.BOOT).integers(10, size=(10_000, 10))
        np.testing.assert_allclose([score.low, score.high], np.quantile(delta[idx].mean(1), [.025, .975]))
        self.assertAlmostEqual(by_metric.loc["g4_pair", "mean"], -.025/4)
        self.assertNotIn("mixed8", by_metric.index)

    def test_failed_cells_and_incomplete_archives(self):
        data = pd.DataFrame(records())
        with self.assertRaisesRegex(ValueError, "Missing"):
            t.fits(data.iloc[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            t.fits(pd.concat([data, data.iloc[:1]]))
        bad = (data["shape"] == "mixed") & (data.method == "assisted") & (data.step == 2000)
        data.loc[bad, "failure"] = "Nonfinite objective"
        frame = t.fits(data)
        self.assertTrue(frame.loc[frame.failed == 1, "population_r2"].isna().all())
        stats = t.contrasts(t.differences(frame))
        row = stats[(stats["shape"] == "mixed") & (stats.metric == "population_r2")
                    & (stats.contrast == "assisted2000-assisted1000")].iloc[0]
        self.assertEqual((row.n_seeds, row.n_pairs, row.n_failed), (10, 0, 10))
        self.assertTrue(np.isnan(row["mean"]))
        self.assertEqual(row.ties, 0)

    def test_rebuild_without_checkpoints(self):
        with TemporaryDirectory() as tmp, patch.multiple(
                c, DATA=Path(tmp), RESULTS=Path(tmp)/"results", ENVS=c.ENVS[:1], SEEDS=c.SEEDS[:3]):
            for row in records():
                path = c.folder(("formal", row["shape"], row["seed"], row["n"])) / "scores"
                path.mkdir(parents=True, exist_ok=True)
                np.savez(path/f"{row['method']}_{row['step']}.npz", **row, hidden_counts=np.ones((500, 2)))
            with redirect_stdout(io.StringIO()):
                t.rebuild(t.read())
                first = {p: p.read_bytes() for p in c.RESULTS.glob("*.csv")}
                fits = pd.read_csv(c.RESULTS/"fits.csv", float_precision="round_trip")
                t.rebuild(fits, save_fits=False)
            self.assertEqual(len(first), 5)
            self.assertNotIn("hidden_counts", fits)
            self.assertEqual(first, {p: p.read_bytes() for p in first})
            self.assertEqual((fits.method == "teacher").sum(), 3)
            np.testing.assert_array_equal(fits[fits.method == "assisted"].direct_gain, .5)


if __name__ == "__main__":
    unittest.main()
