"""Joint readouts, posterior gate counts and signed high-order contributions."""
import unittest

import numpy as np
import torch

from experiments.bnn.poly_input import evaluate as ev, model
from experiments.bnn.poly_transfer import basis, design, geometry


class PolyInputEvaluationTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        ev.previous._grid.cache_clear()
        ev.previous._inputs.cache_clear()
        ev.previous._truth.cache_clear()

    def test_mutually_exclusive_states_and_strict_pip(self):
        for width in (20, 64):
            dec = model.decoder(width, 3, "cpu")
            xi = torch.zeros((500, dec.layout.dim))
            j = dec.layout.J + 20
            xi[:, -1] = .2
            xi[:, j:j+2*width] = .2  # equality is off
            xi[:250, j] += .001       # active even at a tiny smooth weight
            xi[100:, j+width] += .5
            xi[:25, j+width+1] += .9
            d = ev.nodes(dec, xi)
            active = (xi[:, j:j+2*width] > xi[:, -1:]).numpy()
            np.testing.assert_array_equal(d["hidden_pip"], active.mean(0))
            np.testing.assert_array_equal(d["hidden_counts"], active.reshape(500, 2, width).sum(2))
            self.assertEqual((d["h1"], d["h2"]), (.5, .85))
            self.assertEqual((d["h1_selected"], d["h2_selected"]), (0, 1))
            self.assertEqual((d["second_off"], d["first_only_off"], d["both_on"]),
                             (75/500, 250/500, 175/500))

    def test_chunked_means_and_direct_only_path(self):
        # Even when H2 is off, the prediction can vary with x via A3.
        t = basis.Teacher(np.array([[0, 1, -1, 0], [0, 1, 1, 1]]), 7., np.array([.3, -.1]))
        comp = model.components(t)
        dec = model.decoder(20, len(comp.keys), "cpu")
        x = torch.from_numpy(np.random.default_rng(315).uniform(-2.5, 2.5, (31, 20)))
        g = torch.from_numpy(comp.values(x.numpy())).float()
        draws = torch.zeros(500, dec.layout.dim)
        draws[:, 0] = .125
        draws[:, dec.layout.auxiliary.stop-2:dec.layout.auxiliary.stop] = (
            torch.arange(500)[:, None]/500)
        full, hidden = ev._assisted_mean(comp, dec, draws, x, 9)
        torch.testing.assert_close(hidden, torch.full_like(hidden, .125))
        torch.testing.assert_close(full-hidden, g.double().sum(1)*.499, rtol=1e-6, atol=1e-8)
        self.assertEqual(ev.nodes(dec, draws)["second_off"], 1.)
        draws.normal_(generator=torch.Generator().manual_seed(54), std=.15)
        direct, residual = dec(x.float(), draws, g, both=True)
        a3 = draws[:, dec.layout.auxiliary][:, -2:]
        torch.testing.assert_close(direct-residual, a3@g.T, atol=1e-7, rtol=1e-6)
        full, hidden = ev._assisted_mean(comp, dec, draws, x, 9)
        torch.testing.assert_close(full, direct.double().mean(0), atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(hidden, residual.double().mean(0), atol=1e-7, rtol=1e-6)

    def test_complex_gains(self):
        for shape in ("sin_product", "mixed"):
            data = design.generate(shape, 811, 2000)
            alpha, c = geometry.evaluation_basis(design.components(data))
            a = np.tile(c, (8, 1))
            d = ev._complex(shape, data["groups"], alpha, c, a)
            if shape == "sin_product":
                for degree in (4, 6):
                    mask = alpha.sum(1) == degree
                    self.assertAlmostEqual(d[f"g{degree}_pair"], np.square(c[1:][mask]).sum()/2.25)
            else:
                # Only the eighth component contributes to this score.
                j, k = data["groups"][7]
                selected = (alpha[:, j] > 0) & (alpha[:, k] > 0)
                expected = np.square(c[1:][selected]).sum()/(2.25/8)
                self.assertAlmostEqual(d["mixed8"], expected)
                a[:, 1:][:, selected] = 0.
                self.assertEqual(ev._complex(shape, data["groups"], alpha, c, a)["mixed8"], 0.)

    def test_intercept_fallback_and_no_rng_use(self):
        data = design.generate("product", 811, 100)
        t = basis.Teacher(np.empty((0, 4), int), 2., np.empty(0))
        xi = np.zeros((500, model.layout(20, 0).dim), np.float32)
        xi[:, 0] = .125
        state = torch.random.get_rng_state()
        d = ev.score(data, t, xi, 20, "product", True, "cpu", formal=False)
        torch.testing.assert_close(state, torch.random.get_rng_state(), rtol=0, atol=0)
        f = design.values(design.components(data), ev.previous._inputs(False)).sum(1)
        self.assertEqual(d["loss"].shape, (8,))
        self.assertEqual(d["points_each"], 16384)
        self.assertAlmostEqual(d["population_r2"], 1-np.square(f-.125).mean()/2.25)
        self.assertEqual(d["population_r2"], d["hidden_r2"])
        y = data["y"][data["test"]].astype(float)
        self.assertAlmostEqual(d["test_y_mse"], np.square(y-.125).mean())


if __name__ == "__main__":
    unittest.main()
