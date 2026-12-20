"""Check the state-independent estimands with independent references."""
import io
import unittest

import numpy as np
import torch

from experiments.bnn.hidden_layers.starts import extend
from experiments.bnn.poly_transfer import basis, design, evaluate as ev, geometry, oracle
from experiments.bnn.recovery import projection_math as pm
from experiments.bnn.small_n import design as small


class GeneratorTests(unittest.TestCase):
    def test_nested_and_paired(self):
        for seed in (811, 812, 813):
            ref = design.generate("mixed", seed, 2000)
            for kind in design.SHAPES:
                base = design.generate(kind, seed, 100)
                data = design.generate(kind, seed, 2000)
                for key in ("X", "noise", "train", "test", "permutation", "active"):
                    np.testing.assert_array_equal(data[key], ref[key])
                for key in ("X", "y", "noise", "signal", "parts"):
                    np.testing.assert_array_equal(data[key][:125], base[key])
                np.testing.assert_array_equal(base["train"], data["train"][:100])
                np.testing.assert_array_equal(data["train"][100:], np.arange(125, 2025))
                np.testing.assert_array_equal(base["test"], data["test"])
                if kind != "mixed":
                    old = extend(small.generate("A2", kind, seed), seed)
                    for k, v in old.items():
                        np.testing.assert_array_equal(data[k], v)

    def test_mixed_moments_and_mapping(self):
        # Independent, unsplit quadrature and the explicit pre-permutation map.
        x, w = np.polynomial.legendre.leggauss(65)
        x, w = x*2.5, w/2
        cross = np.outer(x, x)
        pair_mass = np.outer(w, w)
        functions = [x, x, x**2, x**2, np.sin(x), np.sin(x), cross, np.sin(cross)]
        data = design.generate("mixed", 812, 2000)
        columns = data["X"][:, data["permutation"]].astype(float).T
        a, b, c, d, e, f, g, h, i, j = columns[:10]
        direct = [a, b, c*c, d*d, np.sin(e), np.sin(f), g*h, np.sin(i*j)]
        means, variance = [], []
        for component, z in enumerate(functions):
            mass = w if component < 6 else pair_mass
            m = (mass*z).sum()
            v = (mass*(z-m)**2).sum()
            np.testing.assert_allclose([m, v],
                                       [data["raw_mean"][component], data["raw_var"][component]],
                                       atol=1e-13, rtol=0)
            expected = (direct[component]-m)*1.5/np.sqrt(8*v)
            np.testing.assert_allclose(expected, data["parts"][:, component], atol=1e-13, rtol=0)
            z = (z-data["raw_mean"][component])*1.5/np.sqrt(8*data["raw_var"][component])
            means.append((mass*z).sum())
            variance.append((mass*z**2).sum())
        np.testing.assert_allclose(means, 0., atol=1e-14)
        np.testing.assert_allclose(variance, 2.25/8, atol=1e-14, rtol=0)
        # Components have disjoint inputs, hence independent under the product measure.
        cols = [j for _, group in design.components(data) for j in group]
        np.testing.assert_array_equal(cols, data["permutation"][:10])
        self.assertAlmostEqual(sum(variance), 2.25, places=12)
        np.testing.assert_array_equal(data["signal"], data["parts"].sum(1).astype(np.float32))
        np.testing.assert_array_equal(data["y"], (data["signal"]+data["noise"]).astype(np.float32))
        spec = design.components(data)
        alpha, c = geometry.evaluation_basis(spec)
        self.assertEqual(len(alpha), 200+2*45)
        for kind, group in spec:
            mask = np.zeros(20, bool)
            mask[list(group)] = True
            ix = np.all((alpha > 0) == mask, 1)
            target = pm.component(kind, 96)
            np.testing.assert_allclose(c[1:][ix], target[tuple(alpha[ix][:, group].T)]/np.sqrt(8),
                                       atol=1e-13)

    def test_oracle_structure_and_projection(self):
        terms = basis.indices()
        j, r, k, s = terms.T
        for seed in (811, 812, 813):
            for shape in ("square", "product", "sin_product"):
                data = design.generate(shape, seed, 100)
                mask = oracle.restrict(data, terms)
                self.assertEqual(mask.sum(), 60 if shape == "square" else 135)
                self.assertEqual((mask & (k < 0)).sum(), 60)
                for group in data["groups"]:
                    if len(group) == 2:
                        ix = mask & (j == group.min()) & (k == group.max())
                        self.assertEqual(set(zip(r[ix], s[ix])),
                                         {(a, b) for a in range(1, 6) for b in range(1, 7-a)})
                intercept, beta = oracle.coefficients(data, terms)
                self.assertEqual(intercept, 0.)
                np.testing.assert_array_equal(beta[~mask], 0.)
                if shape == "sin_product":
                    self.assertAlmostEqual(beta@beta/2.25, .939514037356, places=10)
                    self.assertTrue(((r[beta != 0] % 2 == 1) & (s[beta != 0] % 2 == 1)).all())
                else:
                    pred = basis.Teacher(terms, intercept, beta)(data["X"])
                    np.testing.assert_allclose(pred, data["parts"].sum(1), atol=1e-12, rtol=0)
                # Supplying an arbitrary column order must permute the coefficients too.
                np.testing.assert_array_equal(oracle.coefficients(data, terms[::-1])[1], beta[::-1])


class ScoringTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        ev._grid.cache_clear()
        ev._signal.cache_clear()
        ev._inputs.cache_clear()

    def test_projection_and_ranking(self):
        data = design.generate("sin_product", 812, 100)
        terms = basis.indices()
        intercept, beta = oracle.coefficients(data, terms)
        pip = (beta != 0).astype(float)
        t = basis.Teacher(terms, intercept, beta, pip, basis.groups(terms, pip))
        raw = ev.score(data, teacher=t, device="cpu")
        buf = io.BytesIO()
        np.savez(buf, **raw)
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as d:
            out, degree, comp, ranks = ev.rows(d)
        self.assertTrue(out["exact"] and out["pair_exact"])
        self.assertEqual((out["ap"], out["energy_ap"], out["pair_energy_ap"]), (1., 1., 1.))
        self.assertEqual(sum(row["n_terms"] for row in degree), 425)
        self.assertEqual(len(ranks), 210)
        self.assertAlmostEqual(sum(row["energy"] for row in ranks), beta@beta)
        self.assertAlmostEqual(sum(row["gain"] for row in comp if row["d"] == 4), out["g4_pair"])
        self.assertAlmostEqual(sum(row["gain"] for row in degree), out["covered_gain"])
        self.assertAlmostEqual(out["population_r2"], out["covered_gain"]+out["constant_gain"]+
                               out["remainder_gain"])
        self.assertAlmostEqual(out["polynomial_exact_r2"], beta@beta/2.25)
        self.assertLess(abs(out["population_r2"]-out["polynomial_exact_r2"]), .002)
        # Validate both axes and order of selected spectrum terms independently.
        x = pm.sobol(20, 0)
        np.testing.assert_array_equal(x, ev._inputs(False)[:ev.POINTS])
        self.assertNotEqual(ev.FORMAL_SEED, ev.DEV_SEED)
        pred = t(x)
        subset = np.array([0, 5, 100, 202, 239, 312, 424])
        expected = pm.products(x, raw["alpha"][subset]).T@pred/len(x)
        np.testing.assert_allclose(raw["a"][0, subset+1], expected, atol=1e-13, rtol=0)

    def test_intercept_and_closed_network(self):
        data = design.generate("product", 813, 100)
        t = basis.Teacher(np.empty((0, 4), int), 0., np.empty(0))
        raw = ev.score(data, teacher=t, device="cpu")
        out, _, _, ranks = ev.rows(raw)
        self.assertTrue(np.isnan(out["tpr"]) and np.isnan(out["pair_ap"]))
        self.assertTrue(all(np.isnan(r["pip"]) for r in ranks))
        self.assertAlmostEqual(out["population_r2_cv"], 0.)
        self.assertAlmostEqual(out["population_r2_cv_se"], 0.)
        net = ev.pp.decoder(20, torch.device("cpu"))
        xi = np.zeros((500, net.layout.dim), np.float32)
        xi[:250, net.layout.J:net.layout.J+20] = 1.
        xi[:250, 0] = .5
        raw = ev.score(data, xi=xi, device="cpu")
        out, _, _, ranks = ev.rows(raw)
        self.assertTrue(out["empty"])  # exactly .5 stays out
        self.assertEqual((out["h1"], out["h2"], out["path_density"]), (0., 0., 0.))
        self.assertEqual(len(ranks), 0)
        self.assertAlmostEqual(out["constant_gain"], -.25**2/2.25)
        self.assertEqual(out["covered_gain"], 0.)
        np.testing.assert_array_equal(raw["test_pred"], .25)

    def test_blind_predictions_and_missed_interaction(self):
        data = design.generate("square", 811, 100)
        terms = np.array([[2, 1, -1, 0], [1, 5, 19, 1], [1, 1, 19, 5]])
        beta = np.array([.3, .08, -.2])
        t = basis.Teacher(terms, .17, beta)
        raw = ev.score(data, teacher=t, device="cpu")
        out, _, _, ranks = ev.rows(raw)
        self.assertAlmostEqual(out["polynomial_exact_r2"], -(.17**2+beta@beta)/2.25)
        self.assertLess(out["remainder_gain"], -.01)
        self.assertTrue(np.isnan(out["pair_energy_ap"]))
        xi = ev._inputs(False)
        spec = design.components(data)
        mu, origin, pred, _ = ev._poly(t, spec, ev._grid(False, torch.device("cpu"))[1],
                                       data["X"][data["test"]])
        np.testing.assert_allclose(mu[::1207].numpy(), t(xi[::1207]), rtol=0, atol=1e-13)
        np.testing.assert_allclose(pred, raw["test_pred"])
        self.assertAlmostEqual(origin, .17)
        self.assertAlmostEqual(ranks[1]["strength"], .08**2+.2**2)
        self.assertEqual(ranks[1]["energy"], 0.)


if __name__ == "__main__":
    unittest.main()
