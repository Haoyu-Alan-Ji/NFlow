"""Population and paired-stream checks for the homogeneous interaction study."""
import json
from pathlib import Path
import unittest

import numpy as np

from experiments.bnn import design as previous
from experiments.bnn.homogeneous import design as d


class HomogeneousDesign(unittest.TestCase):
    def test_population(self):
        np.testing.assert_allclose((d.B, d.D_SD), (.05350510007, .65412627925),
                                   rtol=0, atol=5e-12)
        np.testing.assert_allclose(d.moments(48), (d.B, d.D_SD), rtol=0, atol=1e-13)
        t, w = d.quadrature()
        L, D = d.basis(t)
        moments = [np.sum(w * x) for x in (L, D, L**2, D**2, L*D)]
        np.testing.assert_allclose(moments, [0., 0., 1., 1., 0.], rtol=0, atol=2e-14)
        for condition in (*d.MAIN, *d.EXTRA):
            with self.subTest(condition=condition):
                g = d.shape(t, condition)
                np.testing.assert_array_equal(d.shape(-t, condition), -g)
                np.testing.assert_allclose([np.sum(w*g), np.sum(w*g**2), np.sum(w*g*L)**2],
                                           [0., 1., d.spec(condition)["alpha"]], rtol=0, atol=2e-14)

    def test_parameterizations(self):
        t, w = d.quadrature()
        for name, raw, target in zip(d.MAIN, (t, t+np.sin(t), np.sin(t)), (1., .918422, .028220)):
            alpha = d.spec(name)["alpha"]
            self.assertAlmostEqual(alpha, target, places=6)
            self.assertEqual(d.spec(name), d.spec(alpha))
            g = d.shape(t, name)
            np.testing.assert_allclose(g, raw / np.sqrt(np.sum(w*raw**2)), rtol=0, atol=2e-14)
            np.testing.assert_allclose(g, d.shape(t, alpha), rtol=0, atol=2e-14)
        for gamma in (0., .1, 1., 3., 1e300):
            np.testing.assert_allclose(d.shape(t, gamma=gamma), d.shape(t, d.alpha_from_gamma(gamma)),
                                       rtol=0, atol=2e-14)
        self.assertEqual(d.spec(gamma=1.), d.spec("product_sine"))
        self.assertNotEqual(d.spec(.028220), d.spec("sine"))
        self.assertEqual(7, len({d.spec(c)["alpha"] for c in (*d.MAIN, *d.EXTRA, *d.ALPHAS.values())}))
        for bad in (-1., 1.1, True, np.inf, np.nan, "unknown"):
            with self.assertRaises(ValueError):
                d.spec(bad)
        for bad in (-1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                d.spec(gamma=bad)

    def test_all_paired_inputs(self):
        old = Path(__file__).resolve().parents[2] / "data/bnn"
        for seed in range(561, 566):
            ref = previous.generate(seed, 1.)
            fields = ("X", "noise", "train_idx", "test_idx", "feature_true")
            # Actual archived inputs when installed, reproducible generator otherwise.
            for path in (old / str(seed) / "t1.00").glob("*/data.npz"):
                with np.load(path, allow_pickle=False) as saved:
                    for key in fields:
                        np.testing.assert_array_equal(ref[key], saved[key])
            for condition in (*d.MAIN, *d.EXTRA):
                with self.subTest(seed=seed, condition=condition):
                    sample = d.generate(seed, condition)
                    json.dumps(d.spec(condition), allow_nan=False)
                    for key in fields:
                        np.testing.assert_array_equal(sample[key], ref[key])
                    x = sample["X"][:, :10].astype(float)
                    t = x[:, ::2] * x[:, 1::2]
                    np.testing.assert_array_equal(t, sample["T"])
                    a = sample["alpha"]
                    terms = np.sqrt(a)*sample["L"] + np.sqrt(1-a)*sample["D"]
                    expected = (1.5 / np.sqrt(5) * terms.sum(axis=1)).astype(np.float32)
                    np.testing.assert_array_equal(expected, sample["signal"])
                    np.testing.assert_array_equal((expected + ref["noise"]).astype(np.float32), sample["y"])
                    self.assertAlmostEqual(sample["signal_var"],
                                           sample["component_var"].sum() + sample["cov_term"], places=7)
                    self.assertNotAlmostEqual(sample["signal_var"], 2.25, places=7)
