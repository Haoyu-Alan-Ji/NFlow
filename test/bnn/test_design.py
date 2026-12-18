"""Check the study design against the actual generator in the fixed Git tree."""
import sys
import unittest
from unittest.mock import patch

import numpy as np

from experiments.bnn import design
from test.bnn.reference import fixed_source


class VarianceDesignTest(unittest.TestCase):
    def test_population_moments(self):
        mu, v = design.moments(48)
        np.testing.assert_allclose(design.MU, mu, rtol=0, atol=2e-13)
        np.testing.assert_allclose(design.V, v, rtol=0, atol=2e-13)
        np.testing.assert_allclose(v, [5.24504, 4.84848, .12909, .12909, .44031],
                                   rtol=0, atol=5e-6)
        self.assertAlmostEqual(design.BASE_SHARES[:2].sum(), .935276693767687, places=12)

    def test_paired_streams_variance_and_oracle(self):
        balanced = design.generate(561, 0)
        b = design.BASE_SHARES
        for t in (*design.LEVELS, "swap"):
            with self.subTest(t=t):
                d = design.generate(561, t)
                for key in ("X", "noise", "feature_true", "train_idx", "test_idx"):
                    np.testing.assert_array_equal(d[key], balanced[key])
                w = b[[2, 3, 0, 1, 4]] if t == "swap" else .2 + t * (b - .2)
                np.testing.assert_allclose(d["shares"], w, rtol=0, atol=1e-15)
                self.assertAlmostEqual(d["component_var"].sum() + d["cov_term"], 2.25)
                self.assertAlmostEqual(d["signal"].astype(float).std(), 1.5)
                x = d["X"][:, :10].astype(float)
                t1, t2, t3, t4, t5 = (x[:, ::2] * x[:, 1::2]).T
                values = np.column_stack([t1 + np.sin(t1), t2 + np.cos(t2),
                                          np.sin(t3)**2, np.cos(t4)**2, np.sin(t5)])
                terms = (values - d["mu"]) * np.sqrt(w / d["v"])
                g = terms.sum(axis=1)
                np.testing.assert_allclose(d["g"], g, rtol=0, atol=1e-13)
                np.testing.assert_allclose(d["component_var_g"], terms.var(axis=0))
                expected = 1.5 * (g - g.mean()) / g.std()
                np.testing.assert_array_equal(d["signal"], expected.astype(np.float32))
                oracle = (terms[:, :2].sum(axis=1) - g.mean()) * 1.5 / g.std()
                np.testing.assert_allclose(d["oracle"], oracle, rtol=0, atol=1e-13)

    def test_fixed_git_generators(self):
        # The fixed package is imported as bnn, distinct from today's Python.bnn.
        with fixed_source() as source, patch.dict(sys.modules), \
                patch.object(sys, "path", [str(source), *sys.path]):
            from bnn import final_mlp_simulator, paired_product_0924

            cases = [(561, "sine", "baseline")]
            cases += [(seed, 1., "paired_product_0924") for seed in range(561, 581)]
            for seed, t, regime in cases:
                with self.subTest(seed=seed, t=t):
                    d = design.generate(seed, t)
                    X, y, truth, f, _, tr, _, te = final_mlp_simulator.simulate(regime, seed)
                    for key, old in dict(X=X, y=y, feature_true=truth, signal=f,
                                         train_idx=tr, test_idx=te).items():
                        np.testing.assert_array_equal(d[key], np.asarray(old), err_msg=key)
                    if t == 1:
                        active = np.arange(10)
                        signal, _, _ = paired_product_0924.signal_from_X(d["X"], active)
                        np.testing.assert_array_equal(d["signal"], signal)
                        raw = paired_product_0924.raw_mean(d["X"], active)
                        expected = (raw - d["mu"].sum()) / np.sqrt(d["v"].sum())
                        np.testing.assert_allclose(d["g"], expected, rtol=0, atol=1e-13)
