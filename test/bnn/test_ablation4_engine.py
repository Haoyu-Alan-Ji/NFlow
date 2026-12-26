"""Fixed-input arithmetic checks independent of any formal data or held-out scores."""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Python.bnn.flow import AffineIAFLayer, StackedIAF
from experiments.bnn.ablation4 import engine, models


class AblationEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.unit = engine.streams(999)
        gen = torch.Generator().manual_seed(27)
        cls.x = torch.randn(12, 200, generator=gen)
        cls.y = torch.randn(12, generator=gen)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_actual_degree_audit_and_anchor(self):
        audit = engine.audit(999)
        json.dumps(audit, allow_nan=False)
        if audit["anchor"]["checked"]:
            self.assertEqual(max(audit["anchor"]["max_abs_errors"].values()), 0.)
        else:
            self.assertIsNone(engine.importlib.util.find_spec("experiments.bnn.iaf_group_a"))
        rows = audit["methods"]
        self.assertEqual([rows[str(i)]["effective_connections"] for i in range(1, 5)],
                         [2582016, 2721408, 2721408, 2721556])
        cuts = [[4461, 4701], [240, 242], [2, 4463]] * 2
        uniform = torch.linspace(1, 4702, 64).round().long().tolist()
        for i, (a, b, c) in enumerate(zip(*(rows[m]["layers"] for m in ("2", "3", "4")))):
            self.assertEqual(a["hidden_degrees"], [uniform, uniform])
            self.assertEqual(a["mask_sha256"], b["mask_sha256"])
            self.assertNotEqual(a["permutation_sha256"], b["permutation_sha256"])
            self.assertEqual(b["permutation_sha256"], c["permutation_sha256"])
            self.assertEqual(c["boundaries"], cuts[i])
            for degrees in c["hidden_degrees"]:
                self.assertEqual(len(degrees), 64)
                for boundary in cuts[i]:
                    self.assertEqual(degrees.count(boundary), 1)

    def test_dense_uses_only_U(self):
        dense = models.prepare(1, self.unit, self.x, self.y)
        sparse = models.prepare(2, self.unit, self.x, self.y)
        self.assertEqual(dense.layout.dim, 4461)
        self.assertFalse(hasattr(dense.decoder, "events"))
        self.assertFalse(any("threshold" in k for k in dense.state_dict()))
        self.assertEqual(dense.q0.loc.numel(), 4461)
        self.assertEqual(tuple(dense.flow.orderings.shape), (6, 4461))
        self.assertEqual(tuple(sparse.flow.orderings.shape), (6, 4703))
        for j, (w, b) in enumerate(dense.layout.blocks):
            target = .1 * math.sqrt((1. if j == 2 else 2.) / dense.layout.widths[j])
            for idx, sd in ((w, target), (b, .02)):
                a = dense.q0.raw_log_scale[idx].exp()
                torch.testing.assert_close(a, torch.full_like(a, sd))
        for i in range(6):
            p = sparse.flow.orderings[i]
            layer = dense.flow.layers[i]
            self.assertTrue(torch.equal(p[p < 4461], layer.permutation))
            a, b = layer.conditioner.hidden, sparse.flow.layers[i].conditioner.hidden
            torch.testing.assert_close(a[0].weight, b[0].weight[:, p < 4461]*math.sqrt(4703/4461))
            torch.testing.assert_close(a[1].weight, b[1].weight)
        for step in (1, 226, 2000, None):
            eps = models.noise(dense, self.unit, step, 7)
            full = models.noise(sparse, self.unit, step, 7)
            self.assertTrue(torch.equal(eps, full[:, :4461]))
        u, logq = models.transform(dense, eps)
        xi, _ = models.transform(sparse, full)
        self.assertTrue(torch.equal(u, xi[:, :4461]))
        torch.testing.assert_close(dense.decoder(self.x, u),
                                   sparse.decoder(self.x, xi, force_all_on=True))
        normal = torch.distributions.Normal
        q = normal(dense.q0.loc.double(), dense.q0.raw_log_scale.double().exp())
        torch.testing.assert_close(logq.double(), q.log_prob(u.double()).sum(1), rtol=2e-6, atol=1e-6)
        prior = normal(0., 1.).log_prob(u.double()).sum(1)
        torch.testing.assert_close(dense.log_prior(u).double(), prior, rtol=2e-6, atol=1e-6)
        ll = normal(dense.decoder(self.x, u), 1.).log_prob(self.y[None]).sum(1)
        expected = (ll + dense.log_prior(u) - logq).mean()
        torch.testing.assert_close(models.objective(dense, eps, False), expected)

    def test_thresholds_groups_and_gate(self):
        net = models.prepare(4, self.unit, self.x, self.y)
        layout = net.layout
        self.assertEqual((layout.J, layout.G, layout.R, layout.dim), (4461, 240, 2, 4703))
        self.assertEqual(layout.nodes, layout.sources)
        self.assertEqual(layout.r, (1,)*200 + (2,)*40)
        self.assertEqual([len(g) for g in layout.members], [20]*220+[1]*20)
        weights = [i for w, _ in layout.blocks for i in range(w.start,w.stop)]
        self.assertEqual(sorted(i for group in layout.members for i in group), weights)
        xi = torch.zeros(5, 4703)
        xi[:, -2] = -2.25*torch.tensor([0., .25, .5, .75, 1.])
        xi[:, -1] = -xi[:, -2]
        out = net.decoder.events(xi)
        self.assertFalse(out["active"][:, 200:].any())
        self.assertFalse(out["active"][0].any())
        self.assertTrue(out["active"][1:, :200].all())
        value = 1/(1+math.exp(8/3))
        torch.testing.assert_close(out["gate"][:, 0], torch.tensor([0., value, .5, 1-value, 1.]))
        self.assertFalse(any(hasattr(layer, "lam") for layer in net.flow.layers))

    def test_original_cycle_and_ordinary_interleaving(self):
        role = models.prepare(3, self.unit, self.x, self.y)
        for i, p in enumerate(role.flow.orderings):
            order = models.ordinary_order(self.unit, i)
            codes = lambda q: (q>=4461).int()+(q>=4701).int()
            self.assertEqual(codes(p).unique_consecutive().tolist(), [[0,1,2],[1,2,0],[2,0,1]][i%3])
            self.assertGreater(codes(order).unique_consecutive().numel(), 100)
            for k in range(3):
                self.assertTrue(torch.equal(p[codes(p)==k], order[codes(order)==k]))
            self.assertTrue(torch.equal(order, models.ordinary_order(self.unit, i)))

    def test_streams_do_not_collide(self):
        seen = set()
        for seed in [*range(400, 500), 999]:
            u = engine.streams(seed)
            starts = [seed, seed+90000000, seed+123456, u["init_seed"], u["init_seed"]+99173,
                      u["final_seed"], *(u["mix_seed"]+i for i in range(6)),
                      *(u["flow_seed"] + 100003*(i+1) + StackedIAF._stable_role_code(name)
                        for name in ("U", "V", "tau") for i in range(6)),
                      *(u["mc_seed"]+j for j in range(1, 2001))]
            self.assertEqual(len(set(starts)), len(starts))
            self.assertFalse(seen.intersection(starts))
            seen.update(starts)

    def test_nonzero_conditioner_gradients_and_determinant(self):
        gen = torch.Generator().manual_seed(13)
        # A small stack with all six distinct fixed permutations. Nonconstant
        # heads and positive hidden preactivations exercise the strict masks.
        for i in range(6):
            p = torch.randperm(7, generator=gen)
            layer = AffineIAFLayer(7, p, 5, 2, 3.).double()
            h1, h2 = layer.conditioner.hidden
            head = layer.conditioner.output
            with torch.no_grad():
                for linear in (h1, h2, head):
                    linear.weight.uniform_(.03, .15, generator=gen)
                    linear.bias.fill_(.2)
            x = torch.rand(1, 7, generator=gen, dtype=torch.float64, requires_grad=True)
            y, ld = layer(x, return_logdet=True)
            recovered, inverse = layer.inverse(y, return_logdet=True)
            torch.testing.assert_close(recovered, x)
            torch.testing.assert_close(inverse, -ld)
            jac = torch.autograd.functional.jacobian(layer, x).reshape(7,7)
            ordered = jac[p][:,p]
            self.assertFalse(ordered.triu(1).count_nonzero())
            self.assertGreater(ordered.tril(-1).count_nonzero(), 0)
            torch.testing.assert_close(torch.linalg.slogdet(jac).logabsdet, ld[0])
            self.assertTrue(torch.autograd.gradcheck(lambda a:layer(a, True), (x,)))
            (y.sum()+ld.sum()).backward()
            for linear in (h1, h2, head):
                self.assertTrue(linear.weight.grad.isfinite().all())
                self.assertFalse(linear.weight.grad[linear.mask==0].count_nonzero())
                self.assertGreater(linear.weight.grad[linear.mask==1].count_nonzero(), 0)

    def test_common_final_draws_and_independent_prediction_checks(self):
        net = models.prepare(3, self.unit, self.x, self.y)
        data = dict(xa=self.x, xb=self.x[:4])
        reason, out = engine._readout(net, 3, self.unit, data)
        self.assertFalse(reason)
        with torch.no_grad():
            eps = models.noise(net, self.unit, None, 500)
            xi, _ = models.transform(net, eps)
            v, t = xi[:,4461:4701], xi[:,-2:]
            events = torch.cat((v[:,:200]>t[:,0:1], v[:,200:]>t[:,1:2]), 1)
            pred = torch.cat([net.decoder(self.x, part) for part in xi.split(50)]).mean(0)
        np.testing.assert_array_equal(out["gates"], events.numpy())
        np.testing.assert_array_equal(out["pred_a"], pred.numpy())
        np.testing.assert_allclose(out["pred_b"], pred[:4].numpy(), atol=1e-7)
        data["xa"] = torch.full_like(self.x, float("nan"))
        reason, out = engine._readout(net, 3, self.unit, data)
        self.assertFalse(reason)
        self.assertFalse(np.isfinite(out["pred_a"]).all())
        self.assertTrue(np.isfinite(out["pred_b"]).all())

    def test_no_cpu_training_or_formal_seed_pilot(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                engine.configure_cuda()
        with self.assertRaises(ValueError):
            engine.fit(1, 400, {}, pilot=True)
        with self.assertRaises(ValueError):
            engine.fit(2, 999, {}, pilot=False)


if __name__ == "__main__":
    unittest.main()
