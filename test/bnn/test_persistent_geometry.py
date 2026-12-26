"""Independent population checks for the original 200-dimensional simulations."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Python.bnn.model import Decoder
from experiments.bnn import design
from experiments.bnn.fit import LAYOUT
from experiments.bnn.persistent_cp import base, decompose, geometry as geo


class SignalTests(unittest.TestCase):
    def test_quadrature_and_shared_terms(self):
        sine, product = geo.geometry("sine"), geo.geometry("product")
        for dgp, g in (("sine", sine), ("product", product)):
            coarse = geo.geometry(dgp, design.ORDER)
            np.testing.assert_allclose(g.coverage, coarse.coverage, atol=1e-12)
            np.testing.assert_allclose(g.degrees, coarse.degrees, atol=1e-12)
            self.assertAlmostEqual(g.main.sum() + sum(g.interactions.values()), 1.)
            self.assertLessEqual(g.degrees.sum(), 1.)
            self.assertTrue((g.degrees >= 0).all())
        # X1 and X3 each contribute the same sine main effect twice before squaring.
        self.assertAlmostEqual(sine.main[0], 4 * sine.main[1])
        self.assertAlmostEqual(sine.main[2], 4 * sine.main[3])
        self.assertAlmostEqual(sine.degrees[1] * sine.variance, .5)
        self.assertAlmostEqual(sine.variance * design.generate(4, "sine")["signal_scale"]**2, 2.25)
        self.assertAlmostEqual(product.variance, 1.)
        np.testing.assert_allclose(product.degrees[::2], 0., atol=1e-20)
        self.assertAlmostEqual(product.coverage[15], design.BASE_SHARES[:2].sum())

    def test_bounds_and_coverage_include_noise_in_size_only(self):
        for dgp in geo.DGPS:
            g = geo.geometry(dgp)
            self.assertEqual(len(g.coverage), 1024)
            self.assertEqual(len(g.bounds), 201)
            self.assertTrue((np.diff(g.bounds) >= 0).all())
            self.assertEqual(g.bounds[0], 0.)
            self.assertEqual(g.bounds[1], g.main.max())
            self.assertTrue((g.bounds[10:] == 1.).all())
            for i in range(design.ACTIVE):
                self.assertAlmostEqual(g.total[i], 1 - g.coverage[1023 ^ (1 << i)])
            for bits, value in enumerate(g.coverage):
                self.assertLessEqual(value, g.bounds[bits.bit_count()])
            mask = np.arange(design.P) < 4
            mask[-6:] = True
            self.assertEqual(g.score(mask), g.coverage[15])
            self.assertLess(g.score(mask), g.bounds[mask.sum()])

    def test_fixed_simulation_scale_and_conditional_means(self):
        nodes, w = np.polynomial.legendre.leggauss(64)
        for dgp, t in geo.DGPS.items():
            data = design.generate(1704, t)
            x = data["X"][:, :design.ACTIVE].astype(np.float64)
            params = dgp, data.get("g_mean", 0.), data["signal_scale"]
            all_on = np.ones(design.ACTIVE, dtype=bool)
            truth = geo.conditional_signal(x, *params, all_on)
            np.testing.assert_allclose(truth, data["signal"], atol=1.5e-6)
            np.testing.assert_allclose(geo.conditional_signal(x, *params, ~all_on),
                                       -params[1] * params[2])
            # Integrate each missing coordinate in turn, including shared coordinates.
            for i in range(design.ACTIVE):
                keep = all_on.copy()
                keep[i] = False
                grid = np.repeat(x[:5], len(nodes), axis=0)
                grid[:, i] = np.tile(nodes * design.HALF_WIDTH, 5)
                ref = geo.conditional_signal(grid, *params, all_on).reshape(5, -1) @ (w / 2)
                actual = geo.conditional_signal(x[:5], *params, keep)
                np.testing.assert_allclose(actual, ref, atol=1e-12)


class FrozenPredictionTests(unittest.TestCase):
    def setUp(self):
        self.decoder = Decoder(LAYOUT, gate_type="smooth_step")
        self.xi = torch.zeros(4, LAYOUT.dim, dtype=torch.float64)
        self.xi[:, 0] = torch.arange(4)  # intercept
        for layer, weight in enumerate((2., 3., 2.)):
            self.xi[:, LAYOUT.blocks[layer][0].start] = weight
        self.xi[:, LAYOUT.blocks[0][0].start + 1] = 4.
        v = self.xi[:, LAYOUT.J:LAYOUT.J + LAYOUT.G]
        v[:, [0, 200, 220]] = .5
        v[:2, 1] = .5  # PIP exactly .5, must be masked

    def test_mask_keeps_continuous_gates_and_intercept(self):
        x = np.ones((7, design.P))
        x[:, 0] = np.arange(len(x))
        mask = np.arange(design.P) == 0
        xi_before = self.xi.clone()
        full = decompose.frozen_mean(self.decoder, self.xi, x, chunk=3)
        masked = decompose.frozen_mean(self.decoder, self.xi, x, mask, chunk=2)
        np.testing.assert_allclose(masked, 1.5 + 1.5 * x[:, 0])
        np.testing.assert_allclose(full, masked + 1.5)
        x[:, 1:] = 1000
        np.testing.assert_array_equal(decompose.frozen_mean(self.decoder, self.xi, x, mask), masked)
        self.assertTrue(torch.equal(self.xi, xi_before))

    def test_crosscheck_and_unclipped_score(self):
        selected = np.zeros(design.P, dtype=bool)
        self.xi.zero_()
        g = geo.geometry("product")
        result = decompose.integrate(self.decoder, self.xi, selected, "product", g, .2, 1.4,
                                     sobol_seed=77001, power=5, repeats=3)
        self.assertEqual(result["check_seed"], 77004)
        self.assertEqual(result["k"], 0)
        self.assertAlmostEqual(result["direct_third"], -.2**2 / g.variance)
        self.assertAlmostEqual(result["decomposition_residual"], 0.)
        self.assertEqual(result["full_minus_masked"], 0.)
        self.assertAlmostEqual(result["orthogonality_residual"],
                               result["r2_masked_minus_C"] - result["direct_third"])
        # Deliberately poor integration to verify finite-sample sign deviations survive.
        with patch.object(decompose, "sobol_points", return_value=np.zeros((4, design.P))):
            result = decompose.integrate(self.decoder, self.xi, selected, "sine",
                                         geo.geometry("sine"), 0., 1., 777, power=2, repeats=2)
        self.assertEqual(result["r2_masked_minus_C"], 1.)
        self.assertEqual(result["positive_term"], 1)

    def test_only_locked_main_and_transfer(self):
        spec = dict(ax=0., a1=.3, a2=.5, mode="full")
        rows = {stage: [dict(seed=seed, dgp=group, **spec) for seed in base.FORMAL]
                for stage, group in (("main", "sine"), ("transfer", "product"))}
        rows["main"].append(dict(rows["main"][0], mode="short"))
        with patch.object(base, "records", side_effect=rows.get), \
                patch.object(base, "lock", return_value=dict(selected=spec)):
            selected = list(decompose.locked_rows())
            self.assertEqual(len(selected), 40)
            self.assertTrue(all(row["mode"] == "full" for row in selected))
            rows["transfer"].pop()
            with self.assertRaises(ValueError):
                list(decompose.locked_rows())


if __name__ == "__main__":
    unittest.main()
