"""CPU arithmetic tests. All inputs are synthetic and isolated from the fitted cohorts."""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Python.bnn.flow import StackedIAF
from experiments.bnn.multistart550 import diagnostics as diag, engine, models
from experiments.bnn.multistart550.protocol import tasks, STEPS


class MultistartEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.unit = models.streams(7090, 200)
        gen = torch.Generator().manual_seed(19)
        cls.x, cls.y = torch.randn(48, 200, generator=gen), torch.randn(48, generator=gen)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_ablation4_reference_all_rows(self):
        rows = engine.reference()["methods"]
        json.dumps(rows, allow_nan=False)
        for m in ("1", "2", "3", "4"):
            self.assertEqual(max(rows[m]["max_abs_errors"].values()), 0.)
        self.assertEqual(len({rows[m]["init_sha256"] for m in ("2", "3", "4")}), 1)
        self.assertEqual([r["effective_connections"] for r in rows.values()],
                         [2582016, 2721408, 2721408, 2721556])
        for plain, role, full in zip(*(rows[m]["layers"] for m in ("2", "3", "4"))):
            self.assertEqual(plain["mask_sha256"], role["mask_sha256"])
            self.assertEqual(role["permutation_sha256"], full["permutation_sha256"])
            self.assertNotEqual(role["mask_sha256"], full["mask_sha256"])

    def test_stream_offsets_and_dense_projection(self):
        seen = set()
        for s, p in sorted({(t["run_seed"], t["p"]) for t in tasks()+tasks(True)}):
            u = models.streams(s, p)
            seeds = [u["init_seed"], u["jitter_seed"], u["diagnostic_seed"], u["final_seed"],
                     *(u["mix_seed"]+i for i in range(6)),
                     *(u["mc_seed"]+i for i in range(1, 2001)),
                     *(u["flow_seed"] + 100003*(i+1)+StackedIAF._stable_role_code(name)
                       for name in ("U", "V", "tau") for i in range(6))]
            self.assertTrue(140_000_000 < min(seeds) <= max(seeds) < 2**32)
            self.assertEqual(len(seeds), len(set(seeds)))
            self.assertFalse(seen.intersection(seeds))
            seen.update(seeds)
        dense, role, full = [models.prepare(m, self.unit, self.x, self.y) for m in (1, 3, 4)]
        for n in (role, full):
            self.assertTrue(torch.equal(n.q0.loc[:dense.layout.dim], dense.q0.loc))
        for step in ("diagnostic", 1, 226, 2000, None):
            d, r, f = [models.noise(n, self.unit, step, 12) for n in (dense, role, full)]
            self.assertTrue(torch.equal(d, f[:, :dense.layout.dim]) and torch.equal(r, f))

    def test_high_dimensional_layout_masks_and_events(self):
        for p in (500, 1000, 4000):
            with self.subTest(p=p):
                self.check_width(p)

    def check_width(self, p):
        x = torch.ones(4, p)
        net = models.prepare(4, models.streams(7090, p), x, self.y[:4])
        j = 20*p+461
        dim = 21*p+503
        self.assertEqual((net.layout.J, net.layout.G, net.layout.dim), (j, p+40, dim))
        self.assertEqual(net.decoder.thresholds.tolist(), [0]*p+[1]*40)
        self.assertEqual([len(g) for g in net.layout.members], [20]*(p+20)+[1]*20)
        w, _ = net.layout.blocks[0]
        self.assertTrue((net.q0.raw_log_scale[w] == -5.).all())
        info = engine.ab4._describe(net, 4)
        self.assertEqual([rec["boundaries"] for rec in info["layers"]],
                         [[j, j+p+40], [p+40, p+42], [2, j+2]]*2)
        xi = torch.zeros(4, dim)
        xi[0, -2] = -1
        xi[1, -1] = -1
        xi[2, -2:] = -1
        xi[3, j:j+p] = 2.25
        xi[3, j+p] = .5
        out = {}
        diag._gates(out, net, xi)
        self.assertEqual((out["x_pip_count"], out["h1_pip_count"], out["h2_pip_count"]), (p, 1, 0))
        self.assertEqual((out["path_rate"], out["all_open_rate"]), (.25, .25))
        self.assertEqual(out["x_saturated"], .25)

    def test_nonzero_boundary_jacobians(self):
        gen = torch.Generator().manual_seed(15)
        flow = StackedIAF(11, dict(U=range(6), V=range(6, 9), tau=range(9, 11)),
                          K=6, hidden_units=5, scale_clip=3.).double()
        models.conditioners.configure(flow, "boundary")
        for layer in flow.layers:
            with torch.no_grad():
                for param in layer.parameters():
                    param.uniform_(.03, .12, generator=gen)
            x = torch.rand(1, 11, generator=gen, dtype=torch.float64)
            y, ld = layer(x, return_logdet=True)
            inv, ild = layer.inverse(y, return_logdet=True)
            jac = torch.autograd.functional.jacobian(layer, x).reshape(11, 11)
            perm = layer.permutation
            ordered = jac[perm][:, perm]
            self.assertFalse(ordered.triu(1).count_nonzero())
            self.assertGreater(ordered.tril(-1).count_nonzero(), 0)
            torch.testing.assert_close(torch.linalg.slogdet(jac).logabsdet, ld[0])
            torch.testing.assert_close(inv, x)
            torch.testing.assert_close(ild, -ld)

    def test_blocked_256_draw_gradient_update_and_readout(self):
        nets = [models.prepare(4, self.unit, self.x, self.y) for _ in range(2)]
        opts = [torch.optim.Adam(net.parameters(), **engine.ADAM) for net in nets]
        for step in (1, 2):
            eps = models.noise(nets[0], self.unit, step, 256)
            obj = []
            for net, opt, block in zip(nets, opts, (256, 64)):
                opt.zero_grad(set_to_none=True)
                obj.append(models.backward(net, eps, step == 1, block))
            torch.testing.assert_close(*obj, atol=1e-5, rtol=1e-6)
            grads = [[p.grad for p in net.parameters()] for net in nets]
            error = diag._sumsq(a-b for a, b in zip(*grads))
            self.assertLess(float((error/diag._sumsq(grads[0])).sqrt()), 1e-5)
            for opt, net in zip(opts, nets):
                torch.nn.utils.clip_grad_norm_(net.parameters(), engine.CLIP)
                opt.step()
            for a, b in zip(*(net.parameters() for net in nets)):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)
        net = nets[0]
        with torch.no_grad():
            reason, arr = engine._readout(net, 4, self.unit, self.x, self.x[:9])
            self.assertFalse(reason)
            xi, _ = models.transform(net, models.noise(net, self.unit, None, 500))
            pred = net.decoder(self.x, xi).mean(0).numpy()
            np.testing.assert_allclose(arr["pred_a"], pred, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(arr["pred_b"], pred[:9], rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(arr["gates"], net.decoder.events(xi)["active"].numpy())

    def test_read_only_probes_across_switch(self):
        self.assertEqual(diag.CHECKPOINTS, STEPS)
        nets = [models.prepare(4, self.unit, self.x, self.y) for _ in range(2)]
        opts = [torch.optim.Adam(net.parameters(), **engine.ADAM) for net in nets]
        audit = engine.ab4._describe(nets[0], 4)
        xa, ya = self.x[:16], self.y[:16]
        for step in range(3):
            updates = {}
            if step > 0:
                for i, (net, opt) in enumerate(zip(nets, opts)):
                    opt.zero_grad(set_to_none=True)
                    models.backward(net, models.noise(net, self.unit, step, 16), step == 1, 16)
                    if i == 0:
                        pre, norms = diag.before_step(net)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), engine.CLIP)
                    opt.step()
                    if i == 0:
                        updates = diag.after_step(net, pre, norms)
            state = torch.random.get_rng_state()
            record = diag.checkpoint(nets[0], self.unit, audit, xa, ya, step, 1, updates)
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
            json.dumps(record, allow_nan=False)
            self.assertEqual(record["probe_forced"], step <= 1)
            self.assertLess(record["grad_check_rel"], 1e-4)
            self.assertAlmostEqual(record["ell_per_n"]-record["kl_per_n"],
                                   record["elbo_per_n"], delta=.001)
            self.assertGreater(record["made_rank"], 0.)
            self.assertTrue(0 <= record["made_boundary_active"] <= 1)
            if step == 0:
                self.assertAlmostEqual(record["init_jitter_var"], .05**2*200*2.5**2/3)
                self.assertAlmostEqual(record["init_target_sd"], .01)
                self.assertAlmostEqual(record["init_kl1_per_n"]/record["init_kl1_mc_per_n"],
                                       1., delta=.005)
                self.assertAlmostEqual(record["init_kl_per_n"]/record["kl_per_n"], 1., delta=.005)
                self.assertIsNone(record["v_grad_cos"])
                self.assertEqual(record["made_saturation"], 0.)
            else:
                self.assertGreater(record["grad_pre"], 0.)
                self.assertGreater(record["made_update_rms"], 0.)
                self.assertGreater(record["relative_update"], 0.)
            for a, b in zip(*(n.parameters() for n in nets)):
                self.assertTrue(torch.equal(a, b))
                if step > 0:
                    self.assertTrue(torch.equal(a.grad, b.grad))
                    for name in ("step", "exp_avg", "exp_avg_sq"):
                        self.assertTrue(torch.equal(opts[0].state[a][name], opts[1].state[b][name]))
        # Terminal 500-draw A predictions, selection score and structure are bit-identical.
        left, right = [engine._readout(n, 4, self.unit, xa, self.x)[1] for n in nets]
        for key in left:
            np.testing.assert_array_equal(left[key], right[key])
        mse = [float(np.mean((r["pred_a"].astype(float)-ya.numpy())**2)) for r in (left, right)]
        self.assertEqual(mse[0], mse[1])

    def test_rank_and_training_guards(self):
        self.assertEqual(diag.effective_rank(torch.zeros(4, 3)), 0.)
        self.assertAlmostEqual(diag.effective_rank(torch.eye(4)), 3.)
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                engine.configure_cuda()
        with self.assertRaises(ValueError):
            engine.fit(4, 6100, dict(x=self.x, y=self.y, xa=self.x, ya=self.y,
                                     xb=self.x, true_support=[1]))


if __name__ == "__main__":
    unittest.main()
