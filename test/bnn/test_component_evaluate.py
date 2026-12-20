"""Projection, out-of-support errors and decoded diagnostics at both widths."""
import io
import unittest

import numpy as np
import torch

from experiments.bnn.component_transfer import evaluate as ev
from experiments.bnn.poly_transfer import basis, design, evaluate as old
from experiments.bnn.recovery import projection_math as pm


class ComponentEvaluationTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        ev._grid.cache_clear()
        ev._inputs.cache_clear()
        ev._truth.cache_clear()

    def test_signed_pair_order_and_projection(self):
        data = design.generate("mixed", 811, 100)
        a, b = sorted(data["groups"][-1])
        u, v = sorted(data["permutation"][-2:])
        terms = np.array([[a, 3, b, 1], [a, 1, b, 3], [u, 5, v, 1], [u, 1, v, 5],
                          [data["groups"][0, 0], 1, -1, 0]])
        beta = np.array([.17, -.31, .08, -.20, .43])
        t = basis.Teacher(terms, -.09, beta)
        raw = ev.score(data, teacher=t, device="cpu")
        out, degree, comp, _ = ev.rows(raw)
        self.assertEqual(raw["a6"].shape, (8, 2970))
        self.assertEqual(out["points_each"], 16384)
        self.assertNotEqual(ev.DEV_SEED, ev.FORMAL_SEED)
        self.assertNotIn(ev.DEV_SEED, (old.DEV_SEED, old.FORMAL_SEED))
        x = ev._inputs(False)[:ev.POINTS]
        pred = t(x) - t(np.zeros((1, 20)))[0]
        chosen = [ev.INDEX[tuple(term)] for term in terms]
        ref = (pred @ basis.dictionary(x, terms))/len(x)
        np.testing.assert_allclose(raw["a6"][0, chosen], ref, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(raw["exact6"][chosen], beta)
        self.assertAlmostEqual(out["exact_false_pair_error"], .08**2+.2**2)
        self.assertAlmostEqual(out["false_pair_error"],
                               pm.cross_square(raw["a6"][:, self._off_pairs(data)]).sum())
        self.assertAlmostEqual(out["true_error"],
                               pm.cross_square((raw["a"]-raw["c"])[:, raw["c"] != 0]).sum())
        self.assertAlmostEqual(out["covered_gain"], sum(r["gain"] for r in degree))
        self.assertEqual(len([r for r in comp if r["d"] == 0]), 8)
        for r in comp:
            self.assertAlmostEqual(r["normalized_gain"], 8*r["gain"])
        self.assertAlmostEqual(out["g_true4_pair"],
                               sum(r["gain"] for r in comp if r["k"] >= 0 and r["d"] == 4))
        self.assertLess(abs(out["population_r2"]-out["polynomial_exact_r2"]), .01)

    @staticmethod
    def _off_pairs(data):
        pairs = {tuple(sorted(g)) for g in data["groups"] if -1 not in g}
        return np.array([k >= 0 and (j, k) not in pairs for j, _, k, _ in ev.TERMS])

    def test_constant_and_no_path(self):
        data = design.generate("mixed", 811, 100)
        t = basis.Teacher(np.empty((0, 4), int), .5, np.empty(0))
        direct = ev.score(data, teacher=t, device="cpu")
        np.testing.assert_array_equal(direct["a6"], 0.)
        self.assertAlmostEqual(ev.rows(direct)[0]["polynomial_exact_r2"], -.5**2/pm.VAR)
        dec = ev.decoder(64, "cpu")
        xi = np.zeros((500, dec.layout.dim), np.float32)
        xi[:, 0] = .5
        xi[:, dec.layout.J:dec.layout.J+20] = 1.
        raw = ev.score(data, xi=xi, width=64, device="cpu")
        np.testing.assert_allclose(raw["loss"], direct["loss"])
        summary = ev.rows(raw)[0]
        self.assertTrue(summary["near_constant"])
        self.assertEqual(summary["no_path"], 1.)
        self.assertEqual(summary["n_selected"], 20)
        self.assertEqual(summary["h2"], 0.)
        self.assertEqual(summary["covered_gain"], 0.)

    def test_both_widths_and_draw_decomposition(self):
        data = design.generate("square", 812, 100)
        check = data["X"][:60]
        labels = data["y"][:60]
        for width in (20, 64):
            dec = ev.decoder(width, "cpu")
            layout = dec.layout
            xi = np.zeros((500, layout.dim), np.float32)
            xi[:, 0] = np.arange(500)/500
            xi[:2, layout.J:layout.J+layout.G] = 1.
            for weights, _ in layout.blocks:
                xi[:2, weights.start] = 4.
            pred = dec(torch.as_tensor(check), torch.as_tensor(xi)).double().numpy()
            summary = ev.dynamics(check, labels, {1000: xi, 0: xi}, width=width, device="cpu")
            np.testing.assert_array_equal(summary["step"], [0, 1000])
            np.testing.assert_allclose(summary["teacher_mean_mse"],
                                       np.square(pred.mean(0)-labels).mean())
            np.testing.assert_allclose(summary["teacher_draw_mse"], np.square(pred-labels).mean())
            np.testing.assert_allclose(summary["predictive_variance"], pred.var(0).mean())
            raw = ev.score(data, xi=xi, width=width, device="cpu")
            buf = io.BytesIO()
            np.savez(buf, **raw)
            buf.seek(0)
            with np.load(buf, allow_pickle=False) as d:
                out = ev.rows(d)[0]
            self.assertAlmostEqual(out["no_path"], 498/500)
            self.assertAlmostEqual(out["path_density"], 2/500)
            self.assertAlmostEqual(out["h1"], width*2/500)
            self.assertAlmostEqual(out["h2"], width*2/500)
            self.assertFalse(out["near_constant"])
            x = ev._inputs(False).astype(np.float32)
            mu = xi[:, 0].mean(dtype=float) + .004*64*np.maximum(x[:, 0].astype(float), 0)
            signal = design.values(design.components(data), ev._inputs(False)).sum(1)
            self.assertAlmostEqual(out["population_r2"], 1-np.square(signal-mu).mean()/2.25,
                                   places=6)


if __name__ == "__main__":
    unittest.main()
