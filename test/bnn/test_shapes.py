"""Population and paired-stream checks for the nonlinear recovery contrasts."""
import json
import unittest

import numpy as np

from experiments.bnn.homogeneous import design
from experiments.bnn.nonlinear import shapes as s


class Shapes(unittest.TestCase):
    def test_split_quadrature(self):
        # Independent order, including the discontinuity, and an analytic sign result.
        for h in ("half", "tanh", "steep", "sign", "transfer"):
            np.testing.assert_allclose(s.moments(h), s.moments(h, 192), atol=5e-14, rtol=0)
        np.testing.assert_allclose(s.moments("sign"), [.36, np.sqrt(7/16), 1.], atol=1e-14, rtol=0)
        x, w = s.nodes(128)
        t = np.outer(x, x)
        for name in (*s.CURVE, *s.ADDED, "transfer"):
            cfg = s.spec(name)
            json.dumps(cfg, allow_nan=False)
            z = s.evaluate(name, x[:, None], x)
            direct = [w @ z @ w, w @ (z*z) @ w, (w @ (z*t/s.SIGMA) @ w)**2,
                      w @ (z @ w)**2, w @ (w @ z)**2]
            np.testing.assert_allclose(direct, [0, 1, cfg["alpha"], cfg["m"]/2, cfg["m"]/2],
                                       atol=5e-14, rtol=0, err_msg=name)

    def test_orientation(self):
        t = np.linspace(-s.B, s.B, 1001)
        b, _, sd = s.moments("half")
        for name, raw in (("half_turn", np.sin(t/2)), ("half_inc", 2*b*t - np.sin(t/2))):
            np.testing.assert_allclose(s.interaction(name, t), raw/sd, atol=5e-14, rtol=0)
        for inc, turn in (("half_inc", "half_turn"), ("tanh_inc", "tanh_turn")):
            a, b = (s.generate(562, name) for name in (inc, turn))
            self.assertEqual(a["alpha"], b["alpha"])
            np.testing.assert_array_equal(a["D"], b["D"])
            np.testing.assert_array_equal(s.derivatives(inc, t)[1], -s.derivatives(turn, t)[1])
            self.assertTrue(np.all(s.derivatives(inc, t)[0] > 0))
        for name, z in (("half_turn", np.pi), ("tanh_turn", s.TANH_TURN)):
            self.assertAlmostEqual(s.derivatives(name, z)[0], 0., places=12)

    def test_probability_weighting(self):
        self.assertAlmostEqual(s.abs_cdf(s.TAIL), .95, places=12)
        self.assertAlmostEqual(s.properties("half_turn")["reverse_mass"], .1515932612)
        self.assertAlmostEqual(s.properties("tanh_turn")["reverse_mass"], .2863311459)
        self.assertAlmostEqual(s.properties("sign")["jump"], 1.2744180815)
        self.assertEqual(s.properties("product_sine")["turns"], 0)
        for name in ("old_sine_sq", "old_cosine_sq"):
            row = s.properties(name)
            self.assertIsNone(row["reverse_mass"])
            self.assertEqual(row["turns"], 7)
            self.assertAlmostEqual(row["positive_mass"], .5)
            self.assertAlmostEqual(row["M"], .4192182488)
        # Integral of 9 exp(-2s) against s exp(-s) up to -log(q95/B).
        r = -np.log(s.TAIL/s.B)
        self.assertAlmostEqual(s.properties("product")["tail_share"], 1-(1+3*r)*np.exp(-3*r))

    def test_paired_design(self):
        for seed in range(561, 566):
            ref = design.generate(seed, "sine")
            for name in s.ADDED:
                data = s.generate(seed, name)
                for k in ("X", "noise", "train_idx", "test_idx", "L", "T"):
                    np.testing.assert_array_equal(data[k], ref[k])
                x = data["X"][:, :10]
                signal = (design.SCALE*s.evaluate(name, x[:, ::2], x[:, 1::2])).sum(axis=1)
                np.testing.assert_array_equal(signal.astype(np.float32), data["signal"])
                np.testing.assert_array_equal((data["signal"]+ref["noise"]).astype(np.float32), data["y"])
                self.assertAlmostEqual(data["signal_var"], data["component_var"].sum()+data["cov_term"],
                                       places=7)

    def test_legacy_aliases(self):
        for name, level in zip(s.CURVE, (*design.MAIN, *design.EXTRA)):
            ref = design.generate(561, level)
            data = s.generate(561, name)
            for key in ref:
                np.testing.assert_array_equal(ref[key], data[key])
