"""Independent cross-fit and optimizer checks on synthetic training rows."""
import unittest
from unittest.mock import patch

import torch
import numpy as np
from torch.optim.optimizer import register_optimizer_step_post_hook

from experiments.bnn.small_n import donors


def gains_by_row(x, y, fold, j):
    """Slow reference fitting each held-out row from the other four folds."""
    b = (x >= -2.5/3).astype(int) + (x >= 2.5/3)
    gains = []
    for i, response in enumerate(y):
        train = fold != fold[i]
        mu = y[train].mean()
        same_j = train & (b[:, j] == b[i, j])

        def shrink(rows, prior):
            return (y[rows].sum() + 3*prior)/(rows.sum() + 3)

        row = []
        for k in range(x.shape[1]):
            if k == j:  # the marginal gain
                base, fitted = mu, shrink(same_j, mu)
            else:
                same_k = train & (b[:, k] == b[i, k])
                base = shrink(same_k, mu)
                fitted = shrink(same_k & same_j, base)
            row.append((response - base)**2 - (response - fitted)**2)
        gains.append(row)
    return np.mean(gains, axis=0)


class SmallDonorTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(47332)
        self.train = rng.permutation(125)[:100]
        self.x = rng.uniform(-2.5, 2.5, (125, 4))
        self.y = self.x[:, 0] + self.x[:, 1]*self.x[:, 2] + rng.standard_normal(125)

    def test_directional_gains_and_permuted_partner_search(self):
        x, y = self.x[self.train], self.y[self.train]
        x[:4, 0] = [-2.5, -2.5/3, 2.5/3, 2.5]
        x[1:, 3] = -2.5  # an empty fitting cell for row zero
        x[0, 3] = 2.5
        result = donors.nonparametric(x, y, 327)
        fold = result["fold"]
        np.testing.assert_array_equal(np.bincount(fold), np.full(5, 20))
        full = result["G_conditional"].copy()
        self.assertTrue(np.isnan(full.diagonal()).all())
        np.fill_diagonal(full, result["G"])
        for j in range(x.shape[1]):
            np.testing.assert_allclose(full[j], gains_by_row(x, y, fold, j), atol=1e-13)
        np.testing.assert_array_equal(result["D"], full.max(axis=1))

        # Reconstruct every null search for one column from its child stream.
        rng = np.random.default_rng(np.random.SeedSequence(327).spawn(5)[2])
        permuted = x.copy()
        null = []
        for _ in range(99):
            permuted[:, 1] = rng.permutation(x[:, 1])
            null.append(gains_by_row(permuted, y, fold, 1).max())
        np.testing.assert_allclose(result["D_perm"][1], null, atol=1e-13)
        u = (1 + (result["D_perm"] >= result["D"][:, None]).sum(axis=1))/100
        np.testing.assert_array_equal(result["u"], u)
        expected = np.where(result["D"] > 0, np.maximum(0, 1-u/.1), 0)
        np.testing.assert_array_equal(result["s"], expected)
        np.testing.assert_array_equal(result["score"], expected)

    def test_all_tied_no_forced_ranking(self):
        result = donors.nonparametric(self.x[self.train], np.zeros(100), 19)
        np.testing.assert_array_equal(result["u"], 1)
        np.testing.assert_array_equal(result["score"], 0)

    def test_gaussian_em_protocol_and_final_e_steps(self):
        x, y = self.x[self.train], self.y[self.train]
        before = torch.get_rng_state()
        steps = []

        def count_step(optimizer, args, kwargs):
            self.assertIsInstance(optimizer, torch.optim.Adam)
            group = optimizer.param_groups[0]
            self.assertEqual(group["lr"], .035)
            self.assertTrue(all(p.dtype == torch.float64 for p in group["params"]))
            steps.append(optimizer.state[group["params"][0]]["step"].item())

        handle = register_optimizer_step_post_hook(count_step)
        try:
            with patch.object(donors, "fit_mfvb", wraps=donors.fit_mfvb) as fit:
                result = donors.traditional(x, y, 641)
        finally:
            handle.remove()
        fit.assert_called_once()
        xc, yc = fit.call_args.args
        np.testing.assert_array_equal(xc, x - x.mean(axis=0))
        np.testing.assert_array_equal(yc, y - y.mean())
        self.assertEqual(fit.call_args.kwargs, dict(
            family="gaussian", sigma2=1., epochs=700, lr=.035, seed=641,
            draws=0, slab_var=1., slab_mode="em", restarts=1, print_every=0))
        self.assertEqual(steps, list(range(1, 711)))
        self.assertEqual(result["em_iterations"], 30)
        self.assertEqual(result["optimizer"], "gaussian_Adam_variational_EM")
        np.testing.assert_array_equal(result["score"], result["rho"])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_training_only(self):
        data = dict(X=self.x.copy(), y=self.y.copy(), signal=self.y.copy(),
                    feature_true=np.array([True, True, True, False]))

        def scores():
            return [fn(data["X"][self.train], data["y"][self.train], 984)["score"]
                    for fn in (donors.nonparametric, donors.traditional)]

        original = scores()
        test = np.setdiff1d(np.arange(125), self.train)
        data["X"][test] = data["y"][test] = np.nan
        del data["signal"], data["feature_true"]
        np.testing.assert_array_equal(scores(), original)
        for fn in (donors.nonparametric, donors.traditional):
            with self.assertRaises(ValueError):
                fn(self.x, self.y, 984)
