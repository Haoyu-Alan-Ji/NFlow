"""Post-fit surface checks on deterministic backgrounds, without training."""
import unittest

import numpy as np
import torch

from experiments.bnn.fit import LAYOUT
from experiments.bnn.nonlinear import slices
from Python.bnn.model import Decoder


class TestSlices(unittest.TestCase):
    def test_truth_and_probability(self):
        self.assertLess(slices.verify_truth(slices.s.ADDED), 1e-12)
        _, w, weights = slices.grid()
        np.testing.assert_allclose(weights[1:].sum(0), np.outer(w, w), atol=1e-14)
        self.assertTrue((weights >= 0).all())

    def test_pure_interaction(self):
        x, w, _ = slices.grid()
        f = 2+x[:, None]**2-x+np.outer(x, x)
        full, pure = slices.decompose(f, w)
        np.testing.assert_allclose(pure, np.outer(x, x), atol=2e-14, rtol=0)
        np.testing.assert_allclose([w @ full @ w, w @ pure @ w], [0., 0.], atol=1e-14)
        np.testing.assert_allclose(w @ pure, 0., atol=1e-14)
        np.testing.assert_allclose(pure @ w, 0., atol=1e-14)

    def test_same_as_direct_decoder(self):
        gen = torch.Generator().manual_seed(6820)
        xi = .4*torch.randn(7, LAYOUT.dim, dtype=torch.float64, generator=gen)
        decoder = Decoder(LAYOUT)
        bg = slices.background()[:5]
        x, _, _ = slices.grid(3)
        X = torch.tensor(bg)[:, None, None, :].expand(-1, len(x), len(x), -1).clone()
        X[:, :, :, 6] = torch.tensor(x)[:, None]
        X[:, :, :, 7] = torch.tensor(x)
        for mode in ("normal", "true_only", "all_on"):
            out = slices.surface(decoder, xi, mode, bg, x, 3)
            direct = decoder(X.flatten(0, 2), xi, force_all_on=mode != "normal",
                             input_mask=torch.arange(200) < 10 if mode == "true_only" else None)
            actual = direct.reshape(len(xi), len(bg), len(x), len(x)).mean(dim=1)
            np.testing.assert_allclose(out, actual.numpy(), atol=1e-12, rtol=0)
