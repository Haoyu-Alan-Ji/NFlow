"""Structural initialization is learned only from signed, frozen estimates."""
import unittest

import numpy as np
import torch

from experiments.bnn.component_transfer import network, structure as s
from experiments.bnn.poly_transfer import basis, starts


class ComponentStructure(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(781)
        self.x = self.rng.uniform(-2.5, 2.5, (512, 20)).astype(np.float32)

    def test_original_scale_and_permutations(self):
        terms = basis.indices()
        beta = self.rng.normal(size=len(terms)) * .02
        # Both asymmetric permutations contribute to a single degree column.
        pip = self.rng.uniform(1.e-5, .05, len(beta))
        pip[-1] = 1.e-14
        beta[-1] = -2.e-14
        center = basis.Center.fit(basis.dictionary(self.x, terms), self.x[:, 1])
        intercept, coef = center.invert(beta*center.scale)
        teacher = basis.Teacher(terms, intercept, coef, pip)
        comp = s.Components(teacher)
        self.assertEqual(comp.keys.shape, (1070, 3))
        ids = comp.archive()["term_group"]
        np.testing.assert_array_equal(comp.keys[ids],
            np.column_stack((terms[:, 0], terms[:, 2], terms[:, 1]+terms[:, 3])))
        self.assertAlmostEqual(comp.energy.sum(), beta @ beta)
        x = self.rng.uniform(-2.5, 2.5, (45, 20))
        y = comp.values(x)
        ix = np.flatnonzero((comp.keys == (1, 7, 5)).all(1))[0]
        sel = ids == ix
        self.assertEqual(sel.sum(), 4)
        np.testing.assert_allclose(y[:, ix], basis.dictionary(x, terms[sel]) @ beta[sel],
                                   atol=1e-13)
        np.testing.assert_allclose(y.sum(1)+intercept, teacher(x), atol=1e-12)
        np.testing.assert_allclose(comp.values(torch.from_numpy(x)).numpy(), y, atol=1e-13)
        # Renumber physical columns and reorder the dictionary independently.
        p = self.rng.permutation(20)
        inv = np.argsort(p)
        perm = self.rng.permutation(len(terms))
        trans = terms.copy()
        trans[:, 0] = inv[terms[:, 0]]
        pair = terms[:, 2] >= 0
        trans[pair, 2] = inv[terms[pair, 2]]
        swap = pair & (trans[:, 0] > trans[:, 2])
        trans[swap] = trans[swap][:, [2, 3, 0, 1]]
        alt = s.Components(basis.Teacher(trans[perm], intercept, coef[perm]))
        np.testing.assert_allclose(alt.values(x[:, p]).sum(1), y.sum(1), atol=1.e-12)

    def test_constant_and_weak_high_order(self):
        t = np.array([[4, 6, -1, 0], [1, 3, 7, 3], [2, 1, -1, 0]])
        for terms in (t, np.empty((0, 4), dtype=int)):
            constant = s.Components(basis.Teacher(terms, -1.6, np.zeros(len(terms))))
            self.assertTrue(constant.constant)
            self.assertEqual(constant.values(self.x).shape, (len(self.x), 0))
            self.assertEqual(constant.values(torch.from_numpy(self.x)).numel(), 0)
            self.assertTrue((constant.term_group == -1).all())
            self.assertEqual(s.initialize(None, constant, self.x, "greedy")["nodes"], 0)
        tiny = s.Components(basis.Teacher(t, .3, np.array([.1, -1.e-20, 0.])))
        self.assertEqual(len(tiny.keys), 2)
        self.assertNotEqual(tiny.term_group[1], -1)
        self.assertGreater(tiny.energy.min(), 0)
        self.assertEqual(tiny.term_group[2], -1)
        np.testing.assert_allclose(tiny.values(self.x).sum(1)+tiny.intercept,
                                   tiny.teacher(self.x), atol=1.e-13)

    def test_signed_ridge_identities(self):
        x, y = self.x[:, :2].astype(float).T
        np.testing.assert_allclose(x*y, ((x+y)**2-(x-y)**2)/4, atol=1.e-14)
        terms = np.array([[0, 1, 1, 1], [0, 1, 1, 5], [0, 3, 1, 2], [0, 2, 1, 4]])
        leg = s.legendre_powers()
        mono = leg[terms[:, 1], :, None]*leg[terms[:, 3], None, :]
        ridge, bias, condition, error = s.homogeneous(mono)
        self.assertLess(condition, 10.)
        self.assertLess(error, 2.e-12)
        z = np.column_stack((x, y)) @ s.DIRECTIONS.T / 2.5
        projected = sum(z**k @ ridge[:, :, k].T for k in range(7)) + bias
        np.testing.assert_allclose(projected[:, 0], 3*x*y/2.5**2, atol=1.e-13)
        np.testing.assert_allclose(projected, basis.dictionary(self.x, terms), atol=2.e-12)

    def test_spline_and_linear_orientation(self):
        poly = np.zeros((4, 7))
        poly[:, 0] = .7
        poly[1, 1], poly[2, 1], poly[3, 2] = 1., -1., 1.
        knots, sign, mse = s.spline(poly, np.ones(4))
        np.testing.assert_array_equal(sign[1:3], [1., -1.])
        np.testing.assert_allclose(mse[:3], 0., atol=1.e-28)
        self.assertEqual(knots[3, 0], 0.)
        self.assertGreater(mse[3], 0.)
        self.assertLess(mse[3], 1.e-3)
        comp = s.Components(basis.Teacher(np.array([[2, 1, -1, 0], [4, 1, -1, 0]]),
                                         1.7, np.array([.85, -.3])))
        a = s.select(comp, self.x, 20, "algebra")
        self.assertEqual(a["nodes"], 2)
        np.testing.assert_array_equal(a["direction"], np.eye(20)[[2, 4]]*np.array([[1], [-1]]))
        self.assertAlmostEqual(a["gain"].sum(), a["initial_component_mse"], places=12)

    def test_gains_are_post_refit_component_errors(self):
        terms = np.array([[2, 2, 5, 1], [2, 1, 5, 2], [2, 3, 5, 3], [2, 1, 5, 1]])
        comp = s.Components(basis.Teacher(terms, .2, np.array([.4, -.1, .7, .2])))
        y = comp.values(self.x)
        prev = y.var(0).sum()
        for kind in ("algebra", "greedy"):
            with self.subTest(kind=kind):
                out = s.select(comp, self.x, 12, kind)
                self.assertEqual(out["nodes"], 12)
                h = np.maximum(self.x @ out["direction"].T - out["knot"], 0.)
                a = np.ones((len(y), 1))
                loss = prev
                for col, gain in zip(h.T, out["gain"], strict=True):
                    a = np.column_stack((a, col))
                    coeff, _, rank, _ = np.linalg.lstsq(a, y, rcond=None)
                    self.assertEqual(rank, a.shape[1])
                    mse = np.square(a @ coeff - y).sum()/len(y)
                    self.assertAlmostEqual(loss-mse, gain, places=10)
                    loss = mse
                self.assertGreater(out["pivot"].min(), s.MIN_PIVOT)
                self.assertGreater(loss, 0.)  # Exact algebra does not make a finite ReLU fit exact.

    def test_locations_and_gated_response(self):
        c = s.Components(basis.Teacher(np.array([[1, 2, -1, 0], [1, 1, 5, 1]]),
                                       1., np.array([.8, .2])))
        x = torch.from_numpy(self.x)
        model = network.m50(self.x[:100], self.x[:100, 0], 813, 20, "cpu")
        noise = starts._fixed_bases(model, 2310813)[:16]
        loc = model.q0.loc.detach().clone()
        scales = model.q0.raw_log_scale.detach().clone()
        s.initialize(model, c, x, "plain", noise)
        self.assertTrue(torch.equal(loc, model.q0.loc))
        a = s.initialize(model, c, x, "algebra", noise)
        self.assertGreater(a["gated_hinge_draw_mse"], a["gated_hinge_mean_mse"])
        self.assertTrue(torch.equal(scales, model.q0.raw_log_scale))
        w, b = model.layout.blocks[0]
        self.assertTrue(torch.equal(loc[:w.start], model.q0.loc[:w.start]))
        self.assertTrue(torch.equal(loc[b.stop:], model.q0.loc[b.stop:]))
        np.testing.assert_allclose(model.q0.loc[w].detach().reshape(20, 20)[:a["nodes"]],
                                   a["direction"]*s.GAIN_SCALE, atol=2.e-7)
