"""Independent direct checks of the matched hidden-layer diagnostics."""
import unittest

import torch
import numpy as np

from Python.bnn.model import BNN, Layout
from experiments.bnn.hidden_layers.measure import measure


class HiddenMeasure(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(71002)
        rand = lambda *dims: torch.randn(dims, generator=gen, dtype=torch.float64)
        self.x, self.y, self.signal = rand(17, 3), rand(17), rand(17)
        layout = self.layout = Layout((3, 4, 3, 1), 2, (1,)*3+(2,)*7)
        self.model = BNN(self.x, self.y, layout, sigma2=1.3,
                         gate_type="smooth_step", flow_hidden_units=12)
        self.xi = rand(73, layout.dim)
        v = self.xi[:, layout.J:layout.J+layout.G]
        v[:, 3] = -10  # Never open
        v[:, 4] = -10
        self.xi[0, layout.J:] = .65
        self.xi[0, -2:] = 0
        v[0, 3] = -10  # Exactly one eligible draw for the second hidden node
        self.args = (self.model, self.xi, self.x, self.y, self.signal)

    def test_node_removal_matches_direct_redecode(self):
        state = torch.get_rng_state()
        d = measure(*self.args, ablate=True)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        dec = self.model.decoder
        eligible = dec.paths(self.xi) > 0
        opened = dec.events(self.xi)["active"]
        f = dec(self.x, self.xi)
        self.assertAlmostEqual(float(((f-self.y)**2).mean()), d["R"], places=12)
        self.assertAlmostEqual(float(f.var(0, correction=0).mean()), d["V"], places=12)
        self.assertAlmostEqual(float(((f.mean(0)-self.y)**2).mean()), d["B"], places=12)

        def summarize(pred):
            mu = pred.mean(0)
            return np.array([((mu-self.y)**2).mean(), -pred.var(0, correction=0).mean(),
                             ((pred-self.y)**2).mean(), ((mu-self.signal)**2).mean()])
        for j in range(7):
            xi = self.xi.clone()
            xi[:, self.layout.J+3+j] = -20
            dropped = dec(self.x, xi)
            subset = eligible & opened[:, j+3]
            self.assertEqual(d["node_cond_count"][j], int(subset.sum()))
            for suffix, rows in (("", slice(None)), ("_cond", subset)):
                observed = [d["node_"+k+suffix][j] for k in ("G", "C", "N", "signal_G")]
                if not len(f[rows]):
                    self.assertTrue(np.isnan(observed).all())
                    continue
                expected = summarize(dropped[rows])-summarize(f[rows])
                np.testing.assert_allclose(observed, expected, atol=1e-12)
                if j >= 4:
                    ll = len(self.y)*expected[2]/(2*float(self.model.sigma2))
                    self.assertAlmostEqual(ll, d["h2_ll_check"+suffix][j-4], places=10)
        self.assertTrue(d["node_low_count"][0])
        self.assertTrue(d["node_single"][1])
        self.assertEqual(0., d["node_C_cond"][1])
        self.assertTrue((d["node_C"] < 0).any())

    def test_layer_and_node_moments(self):
        d = measure(*self.args)
        dec = self.model.decoder
        e = dec.events(self.xi)
        parts = dec.by_layer(e["active"])
        i, a, b = [(~p.any(1)).numpy() for p in parts]
        self.assertEqual(d["both"], (a & b).mean())
        self.assertEqual(d["excess"], (a & b).mean()-a.mean()*b.mean())
        self.assertEqual(d["hidden_only"], ((a | b) & ~i).mean())
        self.assertEqual(d["no_path"], (i | a | b).mean())
        np.testing.assert_allclose(d["path_density"], dec.paths(self.xi).double().mean())
        np.testing.assert_allclose(d["layer_closed"]+d["layer_transition"]+d["layer_above"], 1.)
        g0, g1, g2 = dec.by_layer(e["gate"])
        u = dec._slabs(self.xi)
        w = dec._weights(u, 0)
        raw = self.x[None]*g0[:, None]
        h1 = (raw @ w.transpose(1, 2)+u[:, None, self.layout.blocks[0][1]]).relu()
        gh1 = h1*g1[:, None]
        np.testing.assert_allclose(h1.std(1, correction=0), d["draw_h_sd"][:, :4])
        np.testing.assert_allclose(gh1.mean(0).std(0, correction=0), d["node_gh_mean_sd"][:4])
        np.testing.assert_array_equal((h1 == 0).all(1), d["draw_relu_zero"][:, :4])
        self.assertAlmostEqual(d["layer_w_sd"][0], float(w.var(0, correction=0).mean().sqrt()))
        self.assertAlmostEqual(d["layer_w_eff_sd"][0],
                               float((w*g0[:, None]).var(0, correction=0).mean().sqrt()))

    def test_applied_gates_and_reference(self):
        dec = self.model.decoder
        e = dec.events(self.xi)
        override = torch.ones_like(e["gate"])
        opened = torch.ones_like(e["active"])
        override[:, :3] = e["gate"][:, :3]
        opened[:, :3] = e["active"][:, :3]
        ref = self.xi.clone()
        ref[:, self.layout.J:self.layout.J+self.layout.G] += 10
        d = measure(*self.args, gate=override, active=opened, gate_xi=ref)
        self.assertEqual(d["no_path"], d["no_input"])
        np.testing.assert_array_equal(d["node_pip"], 1.)
        np.testing.assert_allclose(d["node_margin"], e["margin"][:, 3:].mean(0)+10.)
        self.assertAlmostEqual(d["layer_margin_mean"][0], float(e["margin"][:, :3].mean()))
        self.assertTrue(np.allclose(d["draw_gh_sd"], d["draw_h_sd"]))
