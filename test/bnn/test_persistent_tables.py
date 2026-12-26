"""Independent endpoint calculations, complete-pair resampling and CSV reconstruction."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from experiments.bnn import design
from experiments.bnn.persistent_cp import tables as t


def toy():
    x = np.zeros((5, design.P), dtype=np.float32)
    x[:, 0] = [-1., 2., 1., 4., 8.]
    return dict(X=x, test_idx=np.array([2, 1, 0, 3]), y=np.arange(5, dtype=float),
                signal=np.array([2., -1., 1., 3., 0.]), feature_true=np.arange(design.P) < 10)


class PersistentScoreTest(unittest.TestCase):
    def test_smooth_predictions_events_and_endpoints(self):
        layout = t.LAYOUT
        draws = np.zeros((4, layout.dim))
        # Single nonzero path, with a continuous input multiplier and unit hidden gates.
        for w, _ in layout.blocks:
            draws[:, w.start] = 1.
        draws[:, layout.blocks[-1][1]] = .25
        draws[:, -layout.R:] = (.125, -1.)
        v = draws[:, layout.J:layout.J+layout.G]
        v[:, :design.P] = .125
        v[:, design.P:] = -1.
        v[:3, 0] += .5
        v[1:, 1] += .5
        v[:2, 2] += .5
        v[:, 10] += 1.
        v[[0, 2, 3], design.P] += 1.
        v[:, design.P+layout.widths[1]] += 1.
        data = toy()
        s = t.score(data, draws, chunk=2)
        f = data["signal"][data["test_idx"]]
        pred = .25 + .25 * np.array([1., 2., 0., 4.])
        np.testing.assert_allclose(s["test_pred"], pred)
        self.assertAlmostEqual(s["mse"], np.mean((f-pred)**2))
        self.assertAlmostEqual(s["r2"], 1 - s["mse"]/np.var(f))
        self.assertAlmostEqual(s["test_y_mse"], np.mean((data["y"][data["test_idx"]]-pred)**2))
        np.testing.assert_array_equal(s["selected"], [1, 2, 11])
        self.assertEqual((s["tp"], s["fn"], s["fp"]), (2, 8, 1))
        self.assertEqual((s["tpr"], s["fpr"], s["fdp"]), (.2, 1/190, 1/3))
        self.assertEqual((s["pip"][2], s["pair_selected"][0], s["joint"][0]), (.5, True, .5))
        self.assertEqual((s["pair_selected"][5], s["joint"][5]), (False, .5))
        self.assertEqual((s["h1"], s["h2"], s["hidden"], s["no_path"]), (.75, 1., 1.75, .25))
        self.assertAlmostEqual(s["path_density"], (3+0+3+2)/(4*200*20*20))
        self.assertEqual(len(t.score(dict(data, shares=np.ones(5)), draws)["joint"]), 5)

    def test_all_off_all_on_exact_and_first_four(self):
        layout = t.LAYOUT
        draws = np.zeros((2, layout.dim), np.float32)
        for width, event in [(0, "empty"), (4, "first4_only"), (10, "exact"), (200, "all_selected")]:
            draws[:, layout.J:layout.J+width] = 1.
            s = t.score(toy(), draws)
            self.assertEqual((s[event], s["near_constant"], s["no_path"]), (1, 1, 1.))
            self.assertEqual(s["fdp"], max(width-10, 0)/max(width, 1))
        draws[0, 0] = np.nan
        with self.assertRaises(FloatingPointError):
            t.score(toy(), draws)

    def test_rescore_rejects_stale_prediction(self):
        xi = np.zeros((500, t.LAYOUT.dim), dtype=np.float32)
        result = t.score(design.generate(561, "sine"), xi)
        row = dict(seed=561, dgp="sine", draws=500, path="example.npz",
                   **{k: v for k, v in result.items() if np.isscalar(v)})
        saved = dict(xi=xi, **{k: v for k, v in result.items() if not np.isscalar(v)})
        t.rescore(row, saved)
        saved["test_pred"][0] += 1.
        with self.assertRaises(AssertionError):
            t.rescore(row, saved)


def artificial(root, zero=False):
    """All 20 seeds with unequal failure patterns, and transfer at just one lock."""
    start = (0., 0., 0.) if zero else (-.3, .5, .7)
    lock = dict(ax=start[0], a1=start[1], a2=start[2], mode="ordinary" if zero else "full")
    records = []
    for dgp, stage in [("sine", "main"), ("product", "transfer")]:
        data = toy()
        if stage == "transfer":
            data["shares"] = np.ones(5)
        xi = np.zeros((4, t.LAYOUT.dim))
        xi[:, t.LAYOUT.J:t.LAYOUT.J+4] = .5
        stats = t.score(data, xi)
        path = dgp + ".npz"
        np.savez(root/path, **{k: v for k, v in stats.items() if not np.isscalar(v)})
        settings = [(start, mode) for mode in t.MODES]
        if not zero:
            settings.append(((0., 0., 0.), "ordinary"))
        if stage == "transfer":
            settings = [(start, lock["mode"])]
        for (ax, a1, a2), mode in settings:
            for i, seed in enumerate(t.base.FORMAL):
                row = dict(seed=seed, stage=stage, dgp=dgp, ax=ax, a1=a1, a2=a2, mode=mode, path=path)
                if stage == "main" and (mode, i) in [("full", 0), ("short", 2)]:
                    row.update(status="failed", error="synthetic non-finite fit")
                else:
                    row.update({k: v for k, v in stats.items() if np.isscalar(v)})
                    row.update(status="ok", train_s=4., total_s=5., peak_mb=300., steps=1000, draws=500,
                               r2=.5 + i/100*(mode == "full") + .05*(ax != 0), negative=0)
                records.append(row)
    np.random.default_rng(7).shuffle(records)
    return t.collect(records, lock, root)


class PersistentTablesTest(unittest.TestCase):
    def test_failures_seed_resampling_and_reconstruction(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            fits, inputs = artificial(root)
            self.assertEqual(len(fits), 120)
            results = t.aggregate(fits, inputs)
            summary, selection = results["summary"], results["selection"]
            transfer = summary[summary.stage == "transfer"].iloc[0]
            self.assertEqual((transfer.first4_only_count, transfer.last6_recall_mean), (20, 0.))
            pair = selection[(selection.stage == "transfer") & (selection.kind == "pair")]
            np.testing.assert_array_equal(pair.selected_count, [20, 20, 0, 0, 0])
            self.assertEqual(len(selection), 5*16+15)
            paired = results["paired"]
            self.assertEqual(len(paired), 120)
            delta = paired[paired.contrast == "full_minus_short"].set_index("seed")
            self.assertTrue(delta.loc[[561, 563]].d_r2.isna().all())
            expected = np.delete(np.arange(20), [0, 2])/100
            np.testing.assert_allclose(delta.d_r2.dropna(), expected)
            contrasts = results["contrasts"]
            r2 = contrasts[contrasts.metric == "r2"].set_index("contrast")
            row = r2.loc["full_minus_short"]
            self.assertEqual((row.n_total, row.n_valid, row.left_failed, row.right_failed), (20, 18, 1, 1))
            self.assertAlmostEqual(row["mean"], expected.mean())
            rng = np.random.default_rng(t.BOOT_SEED)
            samples = rng.choice(expected, size=(10_000, 18)).mean(1)
            np.testing.assert_allclose([row.lo, row.hi], np.percentile(samples, [2.5, 97.5]))
            self.assertAlmostEqual(r2.loc["gate", "mean"], .05)
            self.assertAlmostEqual(r2.loc["total", "mean"], .15)
            with redirect_stdout(io.StringIO()):
                for name, df in dict(fits=fits, inputs=inputs, **results).items():
                    t.write(root/(name+".csv"), df)
                t.rebuild(root, check=True)
                t.rebuild(root)
                t.rebuild(root, check=True)

    def test_zero_lock_deduplication_and_protocol_checks(self):
        with TemporaryDirectory() as d:
            fits, inputs = artificial(Path(d), zero=True)
        self.assertEqual(len(fits), 100)
        result = t.aggregate(fits, inputs)
        contrasts = result["contrasts"]
        self_comparisons = contrasts[contrasts.contrast.isin(["gate", "total"])]
        np.testing.assert_array_equal(self_comparisons[["mean", "lo", "hi"]], 0.)
        with self.assertRaises(ValueError):
            t.validate(pd.concat([fits, fits.iloc[:1]]), inputs)
        with self.assertRaises(ValueError):
            t.validate(fits.assign(draws=499), inputs)
        with self.assertRaises(ValueError):
            t.validate(fits, inputs.assign(pip_1=.5))
