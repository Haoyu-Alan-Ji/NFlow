"""Projection, random-stream and mask checks without optimization."""
import unittest
import numpy as np
import torch

from Python.bnn import BNN, Layout
from experiments.bnn.homogeneous import design
from experiments.bnn.homogeneous.projection import project
from experiments.bnn.homogeneous.run import tasks
from experiments.bnn.homogeneous.training import (diagnostic_draws, get_rng, intervention,
                                                 set_rng, structure)


class HomogeneousDiagnostics(unittest.TestCase):
    def test_simultaneous_projection(self):
        # The finite-sample columns are not orthogonal. Recover all ten terms jointly.
        sample = design.generate(561, "product_sine")
        rows = sample["test_idx"]
        L, D = (sample[k][rows] for k in ("L", "D"))
        pred = -2. + L[:, 0] + 3*D[:, 2] - D[:, 4]
        r = project(L, D, sample["signal"][rows], pred)
        expected = np.zeros((5, 2))
        expected[0, 0], expected[2, 1], expected[4, 1] = 1., 3., -1.
        np.testing.assert_allclose(r["pred_coef"], expected, rtol=0, atol=1e-13)
        self.assertAlmostEqual(r["pred_intercept"], -2)
        a = sample["alpha"]
        truth = np.tile(design.SCALE*np.sqrt([a, 1-a]), (5, 1))
        np.testing.assert_allclose(r["truth_coef"], truth, rtol=0, atol=1e-8)

    def test_diagnostics_do_not_advance_training(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(731)
            model = BNN(torch.eye(2), torch.zeros(2), Layout((2, 2, 1), 2, (1, 1, 2, 2)),
                        K_flow=3, flow_hidden_units=8)
            cfg = dict(diagnostic_seed=29, train=dict(final_draws=500))
            before = get_rng(model.X.device)
            xi, q = diagnostic_draws(model, cfg)
            self.assertTrue(torch.equal(before["torch"], torch.get_rng_state()))
            a = model.sample_posterior(32)
            x, l = diagnostic_draws(model, cfg)
            self.assertTrue(torch.equal(x, xi) and torch.equal(q, l))
            set_rng(before, model.X.device)
            b = model.sample_posterior(32)
            for left, right in zip(a, b):
                self.assertTrue(torch.equal(left, right))

    def test_fixed_gates_ignore_inactive_latents(self):
        layout = Layout((200, 20, 20, 1), 2, (1,)*200 + (2,)*40)
        from Python.bnn import Decoder
        decoder = Decoder(layout)
        x = torch.randn(7, 200)
        xi = torch.randn(4, layout.dim)
        xi[:, layout.J:] = 0.
        xi[:, 0] = 0.
        normal = decoder(x, xi, **intervention("normal", x.device))
        self.assertFalse(normal.any())
        oracle = decoder(x, xi, **intervention("true_only", x.device))
        zeroed = x.clone()
        zeroed[:, 10:] = 0.
        torch.testing.assert_close(oracle, decoder(zeroed, xi, **intervention("all_on", x.device)))
        active, closed, empty = structure(decoder, xi, "true_only")
        self.assertEqual(active.tolist(), [10, 20, 20])
        self.assertFalse(closed.any() or empty.item())

    def test_separate_budgets(self):
        self.assertEqual(len(tasks("main", None)), 3)
        curve = tasks("curve", None)
        self.assertEqual(len({design.spec(c)["alpha"] for c, _ in curve}), 7)
        self.assertEqual(sum(branch != "normal" for _, branch in tasks("branches", "sine")), 2)
