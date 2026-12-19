"""Paired initialization and sample extension, without formal optimization."""
import unittest

import torch
import numpy as np
from scipy.integrate import quad
from scipy.special import expit

from experiments.bnn.hidden_layers import starts
from experiments.bnn.small_n import engine as e, design


class HiddenStarts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = design.generate("A2", "sine", 84)
        cls.cfg = e.settings("A2", "sine", 84, dict(device="cpu"))
        cls.base = e.start_model(data["X"][data["train"]], data["y"][data["train"]], cls.cfg)
        cls.t = cls.base.layout.J + cls.base.layout.G

    def test_unchanged_and_weight_scales(self):
        old = self.base.state_dict()
        for branch in ("D", "N2000", "SmallW"):
            model = starts.build(self.base, branch, self.cfg)
            self.assertIsNot(model, self.base)
            self.assertIsNot(model.q0.loc, self.base.q0.loc)
            for key, value in model.state_dict().items():
                expected = old[key]
                if branch == "SmallW" and key == "q0.raw_log_scale":
                    expected = expected.exp().clone()
                    for w, _ in model.layout.blocks:
                        expected[w] *= .5
                    actual = value.clamp(-5, 2).exp()
                    torch.testing.assert_close(actual, expected, rtol=3e-7, atol=0)
                else:
                    self.assertTrue(torch.equal(expected, value), key)

    @torch.no_grad()
    def test_hidden_positions(self):
        for name, target in (("P90", .9), ("P99", .99), ("P95A", .95), ("M50", .5)):
            model = starts.build(self.base, name, self.cfg)
            q = model.q0
            torch.testing.assert_close(q.loc[:-1], self.base.q0.loc[:-1], rtol=0, atol=0)
            self.assertTrue(torch.equal(q.raw_log_scale, self.base.q0.raw_log_scale))
            for a, b in zip(self.base.flow.parameters(), model.flow.parameters()):
                self.assertTrue(torch.equal(a, b))
            stats = starts.initial(model)
            k = "margin_mean" if name == "M50" else "pip_mean"
            self.assertAlmostEqual(stats[k], target, delta=1e-7)
            np.testing.assert_allclose(stats["off"]+stats["transition"]+stats["on"], 1.)
            normal = torch.distributions.Normal
            kl = torch.distributions.kl_divergence(normal(q.loc.double(), q.raw_log_scale.exp().double()),
                                                   normal(0., 1.)).sum()
            self.assertAlmostEqual(stats["kl"], kl.item(), places=9)
            a, d = stats["margin"][0], stats["sd"][0]
            area = quad(lambda x: expit(1/(1-x)-1/x)*np.exp(-.5*((x-a)/d)**2) /
                        (np.sqrt(2*np.pi)*d), 0., 1.)[0]
            self.assertAlmostEqual(stats["gate"][0], stats["on"][0] + area, places=9)

    @torch.no_grad()
    def test_p95_pair_by_draw(self):
        a, b = [starts.build(self.base, name, self.cfg) for name in ("P95A", "P95B")]
        sa, sb = starts.initial(a), starts.initial(b)
        np.testing.assert_allclose(sa["pip"], sb["pip"], atol=1e-7)
        self.assertAlmostEqual(sb["margin_mean"], .5, delta=1e-7)
        c = .5 / sa["margin_mean"]
        eps = torch.randn(500, a.layout.dim, generator=torch.Generator().manual_seed(912341))
        def decode(model):
            q = model.q0
            z = q.loc + q.raw_log_scale.clamp(-5, 2).exp()*eps
            xi = model.flow(z)
            self.assertTrue(torch.equal(xi, z))
            return xi, model.decoder.events(xi), model.decoder.paths(xi)

        xa, ea, paths_a = decode(a)
        xb, eb, paths_b = decode(b)
        self.assertTrue(torch.equal(xa[:, :self.t-40], xb[:, :self.t-40]))
        self.assertTrue(torch.equal(xa[:, self.t], xb[:, self.t]))
        torch.testing.assert_close(eb["margin"][:, 20:], ea["margin"][:, 20:]*c, rtol=0, atol=4e-7)
        self.assertTrue(torch.equal(ea["active"], eb["active"]))
        self.assertTrue(torch.equal(paths_a, paths_b))
        self.assertGreater(sb["transition_mean"]-sa["transition_mean"], .45)
        self.assertGreater((ea["gate"]-eb["gate"]).abs().mean().item(), .1)

    @torch.no_grad()
    def test_prior_and_layout(self):
        for name, count, off, both in (("D", 2, 1/21, 1/41), ("Layer", 3, 1/21, 1/441),
                                       ("Node", 41, 2.**-20, 2.**-40)):
            stats = starts.prior(name)
            self.assertEqual(stats["pip"], .5)
            self.assertEqual(stats["h1"], off)
            self.assertEqual(stats["h2"], off)
            self.assertAlmostEqual(stats["both"], both, delta=1e-18)
            self.assertAlmostEqual(stats["either"], 2*off-both)
            model = starts.build(self.base, name, self.cfg)
            self.assertEqual(model.layout.R, count)
            hidden = {"D": (2,)*40, "Layer": (2,)*20+(3,)*20, "Node": tuple(range(2,42))}
            self.assertEqual(model.layout.r, (1,)*20 + hidden[name])
            self.assertTrue(torch.equal(model.q0.loc[:self.t+1], self.base.q0.loc[:self.t+1]))
            np.testing.assert_array_equal(starts.initial(model)["pip"], starts.initial(self.base)["pip"])
            self.assertTrue(model.q0.loc.requires_grad and model.q0.raw_log_scale.requires_grad)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(57839)
                z = model.q0.sample(500)
                self.assertEqual(torch.unique(z[:, self.t:], dim=1).shape[1], count)
        self.assertEqual(self.cfg["layout"]["R"], 2)

    def test_nested_training(self):
        reference = design.generate("A2", "linear", 84)
        new = starts.extend(reference, 84)
        for shape in ("linear", "sine", "square", "product", "sin_product"):
            data = design.generate("A2", shape, 84)
            enlarged = starts.extend(data, 84)
            for k in ("train", "test", "parts", "X", "noise", "signal", "y", "groups", "active"):
                np.testing.assert_array_equal(data[k], enlarged[k][:len(data[k])])
            for k in ("X", "noise", "train", "test"):
                np.testing.assert_array_equal(new[k], enlarged[k])
            self.assertEqual(len(enlarged["train"]), 2000)
            np.testing.assert_array_equal(np.sort(np.r_[enlarged["train"], enlarged["test"]]),
                                          np.arange(2025))
            np.testing.assert_array_equal(enlarged["parts"].sum(1).astype(np.float32), enlarged["signal"])
            np.testing.assert_array_equal((enlarged["signal"]+enlarged["noise"]).astype(np.float32),
                                          enlarged["y"])
            self.assertFalse(np.shares_memory(data["test"], enlarged["test"]))
