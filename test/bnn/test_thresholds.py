"""Numerical checks for the threshold layouts and the two ELBO coordinates."""
import math
import unittest

import numpy as np
from scipy.special import betaln, log_ndtr, ndtri_exp
import torch
from torch.testing import assert_close

from Python.bnn.model import BNN, Decoder, Layout
from Python.bnn.thresholds import (LAYOUTS, closed_probability, configure, layout_for,
                                   no_path_probability, shapes, threshold)


class Sharing(unittest.TestCase):
    def test_layouts(self):
        base = layout_for()
        self.assertEqual(base.r, (1,)*200 + (2,)*40)
        for name, count in zip(LAYOUTS, (2, 1, 3, 87, 201, 240)):
            layout = layout_for(name)
            self.assertEqual((layout.G, layout.R), (240, count))
            self.assertEqual(layout.members, base.members)
            self.assertEqual(set(layout.r), set(range(1, count+1)))
        block = layout_for("blocks")
        self.assertEqual(np.bincount(block.r)[1:].tolist(), [2, 2, 3]*28 + [2, 2, 40])
        self.assertNotEqual(block.r, layout_for("blocks", seed=49732).r)
        seven = Layout((7, 1), R=3, r=(1, 1, 2, 2, 3, 3, 3))
        xi = torch.zeros(1, seven.dim)
        xi[:, -3:] = torch.tensor([[1., -1., 0.]])
        self.assertEqual(Decoder(seven).events(xi)["active"].int().tolist(),
                         [[0, 0, 1, 1, 0, 0, 0]])
        self.assertAlmostEqual(no_path_probability(seven), 1/3 * 1/3 * 1/4)

    def test_closure_law_and_paths(self):
        x, w = np.polynomial.legendre.leggauss(48)
        # The marginal law is on *closure* p, not opening 1-p.
        for a in (.5, 1., 3., 9., 19.):
            p = (1+x)/2
            wt = w/2 * a * p**(a-1)
            if a == .5:
                p, wt = p**2, w/2
            self.assertAlmostEqual(wt @ (1-p), 1/(a+1))
            self.assertAlmostEqual(wt @ (1-p)**2, 2/((a+1)*(a+2)))
            self.assertAlmostEqual((wt @ (1-p))**2, 1/(a+1)**2)
            self.assertAlmostEqual(wt @ p**20, a/(a+20))
            for h in (1, a):
                expected = 1 - 200/(200+a) * (1-2*h/(20+h)+h/(40+h))
                self.assertAlmostEqual(no_path_probability(layout_for(), a_in=a, a_hid=h),
                                       expected)
        layout = layout_for("group")
        self.assertAlmostEqual(no_path_probability(layout), 1-(1-2**-200)*(1-2**-20)**2)
        self.assertAlmostEqual(closed_probability(layout, shapes(layout), [0]), 2**-200)
        for a in (0, 3, -1, float("nan")):
            with self.assertRaises(ValueError):
                shapes(layout_for("global"), a_in=a)


def small(dtype):
    torch.manual_seed(202610)
    x, y = torch.randn(11, 3, dtype=dtype), torch.randn(11, dtype=dtype)
    model = BNN(x, y, layout_for("base", (3, 3, 2, 1)), K_flow=2, flow_hidden_units=8)
    with torch.no_grad():
        model.q0.loc.normal_(std=.15)
        for layer in model.flow.layers:
            layer.conditioner.output.weight.normal_(std=.05)
            layer.conditioner.output.bias.normal_(std=.05)
    return model


class Coordinates(unittest.TestCase):
    def test_tails_and_gradients(self):
        grid = np.array([-1e3, -100., -40., -32., -20., -8., -1., 0., 1., 8., 10.,
                         19., 32., 37., 40., 100., 1e3])
        for a in (.5, 1., 3., 9., 19.):
            lp = log_ndtr(grid)/a
            lq = np.where(grid > 8, log_ndtr(-grid) - math.log(a),
                          np.log(-np.expm1(np.minimum(lp, -1e-300))))
            ref = np.where(lp < -math.log(2), ndtri_exp(lp), -ndtri_exp(lq))
            z = torch.tensor(grid, requires_grad=True)
            y = threshold(z, a)
            np.testing.assert_allclose(y.detach().numpy(), ref, rtol=2e-11, atol=1e-11)
            g = torch.autograd.grad(y.sum(), z)[0]
            self.assertTrue((torch.isfinite(g) & (g > 0)).all())
            self.assertTrue(torch.autograd.gradcheck(lambda v: threshold(v, a), z,
                                                     eps=1e-5, fast_mode=True))
            z32 = z.detach().float().requires_grad_()
            y32 = threshold(z32, a)
            assert_close(y32, y.float())
            assert_close(torch.autograd.grad(y32.sum(), z32)[0], g.float())

    def test_identity_including_adam(self):
        for dtype in (torch.float32, torch.float64):
            models = [small(dtype)] + [configure(small(dtype), coordinate=c)
                                       for c in ("z", "tau")]
            runs = []
            for model in models:
                opt = torch.optim.Adam(model.parameters(), lr=.0003)
                torch.manual_seed(4003)
                row = model.elbo_draws(32)
                row["pred"] = model.decoder(model.X, row["xi"])
                (-row["elbo"].mean()).backward()
                row["grad"] = [p.grad for p in model.parameters()]
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step()
                row["after"] = model.state_dict()
                runs.append(row)
            for candidate in runs[1:]:
                assert_close(candidate, runs[0], rtol=0, atol=0)

    def test_pushed_forward_q(self):
        # Transform the *same* IAF draws and account for d tau / d Z in q_tau.
        for dtype, tol in ((torch.float64, 2e-11), (torch.float32, 2e-5)):
            z_model = configure(small(dtype), a_in=19, a_hid=.5)
            t_model = configure(small(dtype), a_in=19, a_hid=.5, coordinate="tau")
            draw, q = z_model.sample_posterior(32)
            z = draw[:, -2:]
            tau = threshold(z, [19., .5])
            jac = torch.autograd.grad(tau.sum(), z, create_graph=True)[0].log().sum(1)
            physical = torch.cat((draw[:, :-2], tau), dim=1)
            pz = z_model.log_prior(draw)
            pt = t_model.log_prior(physical)
            assert_close(pt + jac, pz, rtol=0, atol=tol)
            assert_close(t_model.decoder.events(physical), z_model.decoder.events(draw))
            obj_z = z_model.log_likelihood(draw) + pz - q
            obj_t = t_model.log_likelihood(physical) + pt - (q-jac)
            assert_close(obj_z, obj_t, rtol=0, atol=tol)
            g_z = torch.autograd.grad(obj_z.mean(), draw, retain_graph=True)[0]
            g_t = torch.autograd.grad(obj_t.mean(), draw)[0]
            assert_close(g_z, g_t, rtol=0, atol=tol)

    def test_physical_coordinates_hold_initial_q_fixed(self):
        base = small(torch.float64)
        for concentration in (2, 4, 12):
            a, b = .75*concentration, .25*concentration
            model = configure(small(torch.float64), a_in=a, b_in=b, coordinate="tau")
            assert_close(base.state_dict(), model.state_dict(), rtol=0, atol=0)
            t = np.array([-100., -10., -2., 0., 3., 10., 100.])
            xi = torch.zeros(len(t), model.layout.dim, dtype=torch.float64)
            xi[:, -2] = torch.tensor(t)
            xi.requires_grad_()
            assert_close(model.decoder.events(xi), base.decoder.events(xi))
            correction = model.log_prior(xi) - base.log_prior(xi)
            reference = (a-1)*log_ndtr(t) + (b-1)*log_ndtr(-t) - betaln(a, b)
            np.testing.assert_allclose(correction.detach().numpy(), reference, atol=1e-9)
            self.assertTrue(torch.isfinite(torch.autograd.grad(correction.sum(), xi)[0]).all())
        with self.assertRaises(ValueError):
            configure(base, a_in=1.5, b_in=.5)
