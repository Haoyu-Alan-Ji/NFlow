"""Numerical checks for population Legendre projections, independent of any fit."""
import unittest
from math import comb

import numpy as np

from experiments.bnn.recovery import projection_math as p


class ProjectionTest(unittest.TestCase):
    def test_complete_and_restricted_bases(self):
        for width, groups, count in (
            (6, [[2, 1]], comb(16, 6)-1), (20, [[2], [1]], 200),
            (20, np.arange(10).reshape(5, 2), 425)
        ):
            alpha = p.basis_indices(width, groups)
            self.assertEqual(len(np.unique(alpha, axis=0)), count)
            self.assertEqual(alpha.shape, (count, width))
            self.assertTrue(np.all((alpha.sum(1) >= 1) & (alpha.sum(1) <= 10)))

    def test_true_moments(self):
        f = p.truth_geometry().set_index(["study", "shape", "d"])
        self.assertAlmostEqual(f.loc[("A2", "square", 2), "main"], 1, places=12)
        self.assertAlmostEqual(f.loc[("A2", "product", 2), "interaction"], 1, places=12)
        self.assertGreater(f.loc[("A1", "cos_product", 10), "main_to_d"], .01)
        self.assertEqual(len(f), 160)
        self.assertLess(abs(f.loc[("A1", "sin_product", 8), "cumulative"]-.9926), .00005)
        # Duplicating a component doubles energy at fixed K^(-1/2) scaling.
        c = p.truth_map("linear", 3, np.array([[1], [1]]), 48)
        self.assertAlmostEqual(c[0, 1, 0]**2, 2*p.VAR, places=12)

    def test_gauss_and_rqmc_polynomial(self):
        x, w = p.design.nodes(24)
        psi = p.orthonormal(x)
        np.testing.assert_allclose((psi.T*w)@psi, np.eye(11), atol=1e-13, rtol=0)
        a = np.zeros((5, 20), dtype=int)
        a[1, 3], a[2, 7], a[3, [0, 4]], a[4, [8, 15]] = 1, 2, 1, [3, 1]
        coeff = np.array([.38, .42, -.75, .30, .55])
        values = []
        for r in range(p.SCRAMBLES):
            x = p.sobol(20, r)
            b = p.products(x, a)
            y = b @ coeff
            values.append(b.T@y/len(y))
        np.testing.assert_allclose(np.mean(values, 0), coeff, atol=.004, rtol=0)
        gains = p.statistics(np.asarray(values), coeff)
        self.assertAlmostEqual(gains[0], 0., delta=.0001)
        np.testing.assert_allclose(gains[1:], coeff[1:]**2/p.VAR, atol=.0001, rtol=0)

    def test_cross_product_and_leakage(self):
        a = np.array([[2., 3.], [4., -2.], [-1., 7.]])
        np.testing.assert_array_equal(p.cross_square(a),
                                      (a[0]*a[1]+a[0]*a[2]+a[1]*a[2])/3)
        c = np.array([.1, 1.5])
        # constant is an offset; a coefficient with wrong sign is harmful
        np.testing.assert_allclose(p.statistics(np.tile([.4, -.2], (4, 1)), c)*p.VAR,
                                   [-.09, -.64], atol=1e-13)

    def test_device_basis(self):
        import torch
        from experiments.bnn.recovery.projection_predict import basis_gpu
        for width, groups in ((6, [[1, 5]]), (20, [[0, 12], [3, 4]])):
            x = p.sobol(width, 0, 6)
            alpha = p.basis_indices(width, groups)
            device = torch.from_numpy(p.orthonormal(x))
            b = torch.cat(list(basis_gpu(device, alpha)), dim=1).numpy()
            np.testing.assert_allclose(b, p.products(x, alpha), atol=1e-12, rtol=1e-12)

    def test_fixed_draw_prediction(self):
        import torch
        from experiments.bnn.recovery.projection_predict import decoder, mean_function
        g = torch.Generator().manual_seed(8091)
        net = decoder(6, "cpu")
        xi = torch.randn((40, net.layout.dim), generator=g)*.25
        xi[:15, -2:] = 2.
        xi[15:, -2:] = -.55
        x = torch.randn((100, 6), generator=g)
        for a in (xi, xi[:15]):
            mu, control = mean_function(x, a, net, batch=27)
            torch.testing.assert_close(mu, net(x, a).double().mean(0), rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(control, net(x[:1]*0, a).double().mean())

    def test_score_identity_and_control(self):
        from unittest.mock import patch
        from experiments.bnn.recovery import projection as r, projection_tables as t
        with patch.object(r, "archive", p.design.generate):
            job = r.Readout("recovery", "product", 812, 100, "M50_CP", 80, False, "")
            loss = t.truth_squares(job.study, job.shape, job.seed)
            a = np.zeros((p.SCRAMBLES, len(job.c)))
            scores, degree, _ = t.summarize(job, a, loss)
            self.assertAlmostEqual(scores["t"], .5)
            self.assertAlmostEqual(scores["population_r2_cv"], 0.)
            self.assertAlmostEqual(scores["population_r2_cv_se"], 0.)
            self.assertAlmostEqual(scores["population_r2"], scores["remainder_gain"])
            self.assertEqual(sum(d["n_terms"] for d in degree), 425)
            scores, _, _ = t.summarize(job, a+job.c, loss*0)
            self.assertAlmostEqual(scores["g2"], 1.)
            self.assertAlmostEqual(scores["g_pair"], 1.)
            self.assertAlmostEqual(scores["population_r2"], 1.)
            self.assertAlmostEqual(scores["remainder_gain"], 0.)
            r.terms.cache_clear()
            t.partitions.cache_clear()
