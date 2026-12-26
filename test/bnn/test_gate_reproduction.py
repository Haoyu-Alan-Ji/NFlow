"""The clocks, selection rule and gate decoder must agree before formal comparison."""
import unittest

import pandas as pd
import torch

from Python.bnn.model import BNN
from Python.bnn.train import initialize
from experiments.bnn.gate_reproduction import base as b, protocol, training as tr


class Gates(unittest.TestCase):
    def test_protocol_and_cache(self):
        cases = [(b.REQU, 1.)]+[(b.SMOOTH, v) for v in b.WIDTHS]
        configs = [b.config({}, "sine", 561, g, w) for g, w in cases]
        self.assertEqual(len({b.fit.key(c) for c in configs}), 7)
        for cfg, (g, w) in zip(configs, cases):
            self.assertEqual((cfg["model"]["gate_type"], cfg["model"]["gate_scale"]), (g, w))
            self.assertEqual(cfg["fit_seed"], 100761)
            self.assertEqual(cfg["model"]["flow_seed"], 100778)
            self.assertEqual(cfg["jitter_seed"], 199934)
            self.assertEqual(cfg["train"], dict(epochs=2000, warmup=300, train_draws=32, final_draws=500,
                                                lr=.0003, grad_clip=5., graphs=True))

    def test_derivatives_and_shared_thresholds(self):
        self.assertEqual(b.LAYOUT.r, (1,)*200+(2,)*40)
        for g, w, derivative in [(b.REQU, 1., .5), (b.SMOOTH, 2., 1.)]:
            model = BNN(torch.zeros(4, 200), torch.ones(4), b.LAYOUT, gate_type=g, gate_scale=w,
                        K_flow=1, flow_hidden_units=8)
            tr.check_gate(model, b.config({}, "sine", 561, g, w))
            x = torch.zeros((1, b.LAYOUT.dim), dtype=torch.float64)
            x[:, b.LAYOUT.J:-2] = 1.
            x.requires_grad_()
            gate = model.decoder.events(x)["gate"]
            torch.testing.assert_close(gate, torch.full_like(gate, .5))
            grad = torch.autograd.grad(gate.sum(), x)[0]
            self.assertEqual(float(grad[0, -2]), -200*derivative)
            self.assertEqual(float(grad[0, -1]), -40*derivative)

    def test_all_on_only_in_likelihood(self):
        x, y = torch.randn(11, 200), torch.randn(11)
        original = b.fit.config(561, "sine", {}, False)
        ref = initialize(x, y, b.LAYOUT, original["fit_seed"], **original["model"])
        xi, q = ref.sample_posterior(5)
        ll = ref.log_likelihood(xi, force_all_on=True)
        for w in b.WIDTHS:
            cfg = b.config({}, "sine", 561, b.SMOOTH, w)
            net = initialize(x, y, b.LAYOUT, cfg["fit_seed"], **cfg["model"])
            fresh, density = net.sample_posterior(5)
            self.assertTrue(torch.equal(fresh, xi) and torch.equal(q, density))
            self.assertTrue(torch.equal(net.log_prior(fresh), ref.log_prior(xi)))
            self.assertTrue(torch.equal(net.log_likelihood(fresh, force_all_on=True), ll))
            self.assertFalse(torch.equal(net.decoder(x, fresh), ref.decoder(x, xi)))


class WidthRule(unittest.TestCase):
    def fixture(self):
        rows = []
        for seed in b.DEV:
            for gate, w in [(b.REQU, 1.)]+[(b.SMOOTH, d) for d in b.WIDTHS]:
                rows.append(dict(stage="development", dgp="sine", seed=seed, gate_type=gate, gate_scale=w,
                                 r2=w/4., tpr=.9, fp=3., path_density=.005, status="ok",
                                 train_r2=.7, mse=1., fpr=.02, fn=1., dparam=.1, network_density=.1,
                                 x_open=11., h1=7., h2=3., no_path=0., train_s=22.))
        return pd.DataFrame(rows)

    def test_constraints(self):
        df = self.fixture()
        df.loc[df.gate_scale == 3, "tpr"] = .8
        df.loc[df.gate_scale == 2.5, "fp"] = 4.
        df.loc[df.gate_scale == 2, "path_density"] = .006
        df.loc[(df.gate_scale == 1.5) & (df.seed == b.DEV[0]), "status"] = "failed"
        _, width, fallback = protocol.choose(df)
        self.assertEqual((width, fallback), (1., False))
        df.loc[df.gate_type == b.SMOOTH, "fp"] = 7.
        _, width, fallback = protocol.choose(df)
        self.assertEqual((width, fallback), (2., True))

    def test_no_formal_data(self):
        df = self.fixture()
        df.loc[0, "stage"] = "main"
        with self.assertRaises(AssertionError):
            protocol.choose(df)
        with self.assertRaises(AssertionError):
            protocol.choose(self.fixture().iloc[1:])
