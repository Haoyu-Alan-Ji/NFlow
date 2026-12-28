"""Synthetic CPU checks only. No study datasets or GPU training on the login node."""
import io
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Python.bnn.flow import StackedIAF
from experiments.bnn.depth_tuning import design as d, diagnostics as diag, engine, models
from experiments.bnn.multistart550 import models as old
from experiments.bnn.multistart550.datasets import seed_map


class DepthEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        generator = torch.Generator().manual_seed(595)
        cls.x, cls.y = torch.randn(24, 200, generator=generator), torch.randn(24, generator=generator)
        cls.unit = engine.streams(d.PILOT, 200)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_old_full_parity_at_identical_tensors(self):
        cfg = d.config(d.OSC)
        net = models.prepare(cfg, self.unit, self.x, self.y)
        ref = old.prepare(4, self.unit, self.x, self.y)
        # Match only stochastic parameter values, not decoder state, masks,
        # permutations, scale initializers or other buffers.
        with torch.no_grad():
            ref.q0.loc.copy_(net.q0.loc)
            for new, before in zip(net.flow.layers, ref.flow.layers, strict=True):
                before_hidden = before.conditioner.hidden
                for a, b in zip(new.conditioner.hidden.parameters(), before_hidden.parameters()):
                    b.copy_(a)
        for k, t in ref.state_dict().items():
            self.assertTrue(torch.equal(t, net.state_dict()[k]), k)
        opt = engine.optimizer(net, cfg)
        baseline = torch.optim.Adam(ref.parameters(), **engine.ADAM)
        for step, forced in ((1, True), (2, False)):
            eps = models.noise(net, self.unit, step, 16)
            xi, logq = models.transform(net, eps)
            xi0, logq0 = old.transform(ref, eps)
            self.assertTrue(torch.equal(xi, xi0) and torch.equal(logq, logq0))
            for key, gate in net.decoder.events(xi).items():
                self.assertTrue(torch.equal(gate, ref.decoder.events(xi0)[key]))
            self.assertTrue(torch.equal(net.decoder(self.x, xi, force_all_on=forced),
                                        ref.decoder(self.x, xi0, force_all_on=forced)))
            losses = []
            for model, z, q in ((net, xi, logq), (ref, xi0, logq0)):
                losses.append((-model.log_likelihood(z, force_all_on=forced).mean(),
                               (q-model.log_prior(z)).mean()))
            for a, b in zip(*losses):
                ga = torch.autograd.grad(a, tuple(net.parameters()), retain_graph=True)
                gb = torch.autograd.grad(b, tuple(ref.parameters()), retain_graph=True)
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(ga, gb)))
            got = models.backward(net, eps, forced, 16)
            target = old.objective(ref, eps, forced)
            self.assertTrue(torch.equal(got, target))
            (-target).backward()
            if step == 1:
                for model, o in ((net, opt), (ref, baseline)):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
                    o.step()
                    o.zero_grad(set_to_none=True)
                self.assertEqual(models.digest(net.parameters()), models.digest(ref.parameters()))

    def test_all_layouts_masks_and_connections(self):
        dims = {200: [4703, 5163, 5143, 10003, 11683, 17419],
                1000: [21503, 21963, 21943, 42803, 44483]}
        for p, sizes in dims.items():
            for hidden, expected in zip(models.HIDDEN, sizes):
                with self.subTest(p=p, hidden=hidden):
                    self.check_network(p, hidden, expected)
        for hidden in d.NETWORKS:
            spec = models.layout(4000, hidden)
            self.assertEqual(spec.dim, d.latent_dim(d.config(d.SCALE, hidden)))
            self.assertEqual(len(models._template(spec)[0].unique()), spec.dim)

    def check_network(self, p, hidden, expected):
        cfg = d.config(d.OSC if p == 200 else d.HIGH, hidden)
        net = models.prepare(cfg, engine.streams(d.PILOT, p), torch.ones(4, p), self.y[:4])
        spec = net.layout
        self.assertEqual((spec.G, spec.dim, spec.R), (p+sum(hidden), expected, 2))
        self.assertEqual(net.decoder.thresholds.tolist(), [0]*p+[1]*sum(hidden))
        self.assertEqual(len(net.template_index.unique()), expected)
        self.assertEqual([len(m) for m in spec.members],
                         [b for a, b in zip(spec.widths, spec.widths[1:]) for _ in range(a)])
        audit = models.describe(net)
        self.assertEqual(audit["flow_parameters"] + 2*expected, audit["trainable_parameters"])
        self.assertEqual(len(audit["layers"]), 6)
        for i, info in enumerate(audit["layers"]):
            order = (("U", "V", "tau"), ("V", "tau", "U"), ("tau", "U", "V"))[i % 3]
            a, b, _ = [len(spec.roles()[k]) for k in order]
            self.assertEqual(info["boundaries"], [a, a+b])
            degrees, second = info["hidden_degrees"]
            self.assertEqual(degrees, second)
            self.assertEqual(len(set(degrees)), cfg["made"])
            self.assertTrue({1, a, a+b, expected-1}.issubset(degrees))
            # Input <= degree, hidden <= degree, both output heads strictly > degree.
            count = sum(degrees)+len(degrees)*(len(degrees)+1)//2+2*sum(expected-j for j in degrees)
            self.assertEqual(info["effective_connections"], count)
        if p == 1000:
            w = spec.blocks[0][0]
            self.assertTrue((net.q0.raw_log_scale[w] == -5.).all())
        with torch.no_grad():
            xi = models.noise(net, engine.streams(d.PILOT, p), "diagnostic", 4)
            gates = diag._gates({}, net, xi)
            for forced in (False, True):
                observed = diag._mlp({}, net, xi, net.X, net.y, gates, forced, False)
                expected_y = net.decoder(net.X, xi, force_all_on=forced)
                self.assertTrue(torch.equal(observed, expected_y))

    def test_pairing_jitter_and_replay_streams(self):
        seen = set()
        starts = {}
        for s in (*d.DEV, *d.CONFIRM, *d.SHORT, *d.TRANSFER, d.PILOT):
            ns = list(seed_map(s).values())
            self.assertTrue(seen.isdisjoint(ns) and len(ns) == len(set(ns)))
            seen.update(ns)
            widths = models.WIDTHS if s == d.PILOT else (4000,) if s in d.SHORT+d.TRANSFER else (200, 1000)
            for p in widths:
                for r in range(1 if s == d.PILOT else 5):
                    u = engine.streams(s+r, p)
                    starts[s+r, p] = u["mc_seed"]
                    tags = list(u.values()) + [u["flow_seed"] + 100003*(i+1) +
                           StackedIAF._stable_role_code(k)
                           for i in range(6) for k in ("U", "V", "tau")]
                    self.assertTrue(0 < min(tags) <= max(tags) < 2**32)
                    self.assertTrue(seen.isdisjoint(tags) and len(tags) == len(set(tags)))
                    seen.update(tags)
        for start in starts.values():
            self.assertTrue(seen.isdisjoint(range(start+1, start+8001)))
            self.assertLess(start+8000, 2**32)
        self.assertGreater(min(np.diff(sorted(starts.values()))), 8000)
        cfg = d.config(d.OSC, (20, 40))
        a, b = [models.prepare(c, self.unit, self.x, self.y) for c in
                (cfg, d.change(cfg, hidden=(20, 20, 20)))]
        for step in ("diagnostic", None, "jitter", 1, 2000, 2048, 2049, 4000, 8000):
            za, zb = [models.noise(model, self.unit, step, 8) for model in (a, b)]
            self.assertTrue(torch.equal(za[:, :4021], zb[:, :4021]))
            self.assertTrue(torch.equal(za[:, -2:], zb[:, -2:]))
            self.assertTrue(torch.equal(za[:, a.layout.J:a.layout.J+220],
                                        zb[:, b.layout.J:b.layout.J+220]))
        self.assertFalse(torch.equal(models.noise(a, self.unit, 2049, 16),
                                     models.noise(a, engine.streams(d.PILOT+1, 200), 1, 16)))
        u = engine.streams(d.PILOT, 1000)
        x = torch.ones(6, 1000)
        net, alt = [models.prepare(d.config(d.HIGH, jitter=j), u, x, self.y[:6])
                    for j in (.05, d.corrected_jitter(1000))]
        w = net.layout.blocks[0][0]
        torch.testing.assert_close(net.q0.loc[w]/math.sqrt(5), alt.q0.loc[w])
        for part in (slice(w.start), slice(w.stop, None)):
            self.assertTrue(torch.equal(net.q0.loc[part], alt.q0.loc[part]))
        self.assertTrue(torch.equal(net.q0.raw_log_scale, alt.q0.raw_log_scale))
        self.assertEqual(models.digest(net.flow.parameters()), models.digest(alt.flow.parameters()))
        with torch.no_grad():
            eps = models.noise(alt, u, "diagnostic", 64)
            xi, _ = models.transform(alt, eps)
            out = {}
            diag._base(out, alt, xi, eps, True)
            self.assertAlmostEqual(out["init_jitter_var"], 200*.05**2*2.5**2/3)

    def test_schedule_and_global_clip(self):
        for w in (25, 100, 225, 300):
            for policy in ("made", "window", "fixed"):
                cfg = d.config(d.OSC, warmup=w, policy=policy, lr=2e-5)
                for step in (1, w, w+1, w+275, w+276, 2000):
                    base = 3e-4 if policy == "made" or (policy == "window" and
                            not (w < step <= w+275)) else 2e-5
                    self.assertEqual(engine.rates(cfg, step, w),
                                     (base, 2e-5 if policy == "made" else base))
                cp = engine.checkpoints(cfg, 8000)
                self.assertEqual(cp, sorted(set(cp)))
                self.assertTrue({w, w+1, w+25, w+75, w+275, w+276,
                                 1750, 2000, 3000, 3500, 4000, 6000, 7000, 8000}.issubset(cp))
        cp = engine.checkpoints(d.config(d.SCALE, warmup=10), 300)
        self.assertTrue({1, 5, 15, 20, 35, 40, 285, 286}.issubset(cp))
        self.assertEqual(cp[-1], 300)
        cfg = d.config(d.OSC, policy="window", warmup=1, lr=1e-5)
        net = models.prepare(cfg, self.unit, self.x, self.y)
        opt = engine.optimizer(net, cfg)
        self.assertEqual(opt.param_groups[0]["params"], [net.q0.loc, net.q0.raw_log_scale])
        self.assertEqual(opt.param_groups[1]["params"], list(net.flow.parameters()))
        original = torch.nn.utils.clip_grad_norm_
        with patch("torch.nn.utils.clip_grad_norm_", wraps=original) as clip:
            for step in (1, 2):
                reason, *_ = engine._advance(net, opt, cfg, self.unit, step, 1, 64, True)
                self.assertFalse(reason)
                self.assertEqual(clip.call_count, step)
                self.assertTrue(all(int(opt.state[t]["step"]) == step for t in net.parameters()))
                self.assertEqual(tuple(g["lr"] for g in opt.param_groups), engine.rates(cfg, step, 1))

    def test_replay_cumulative_state_and_fixed_probes(self):
        cfg = d.config(d.OSC, (20, 20, 20), policy="window", warmup=1, lr=1e-5)
        net = models.prepare(cfg, self.unit, self.x, self.y)
        opt = engine.optimizer(net, cfg)
        audit = models.describe(net)
        for step in (1, 2):
            reason, _, _, _, stats = engine._advance(net, opt, cfg, self.unit, step, 1, 256, True)
            self.assertFalse(reason)
            before = engine._state(net, opt, cfg, self.unit, step, 1)
            sig = engine._fingerprint(before)
            grads = models.digest(p.grad for p in net.parameters())
            rng = torch.get_rng_state()
            row = diag.checkpoint(net, self.unit, audit, self.x, self.y, step, 1, stats)
            json.dumps(row, allow_nan=False)
            self.assertEqual(row["probe_forced"], step == 1)
            self.assertLess(row["grad_check_rel"], 1e-4)
            self.assertAlmostEqual(row["ell_per_n"]-row["kl_per_n"], row["elbo_per_n"], delta=.001)
            self.assertGreater(row["made_update_rms"], 0.)
            self.assertIn("relu3_rank", row)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(grads, models.digest(p.grad for p in net.parameters()))
            self.assertEqual(sig, engine._fingerprint(engine._state(net, opt, cfg, self.unit, step, 1)))
            if step == 1:
                archive = io.BytesIO()
                torch.save(before, archive)
                self.assertEqual(len(archive.getbuffer()), engine._archive_size(before))
                copy, other = engine._rebuild(cfg, self.unit, self.x, self.y, 1, 1, 256, sig)
                with self.assertRaisesRegex(RuntimeError, "Non-reproducible"):
                    engine._rebuild(cfg, self.unit, self.x, self.y, 1, 1, 256, "incorrect")
            if step == 2:
                engine._advance(copy, other, cfg, self.unit, step, 1, 256, False)
                self.assertEqual(sig, engine._fingerprint(engine._state(copy, other, cfg, self.unit, 2, 1)))
                xi, q = models.transform(net, models.noise(net, self.unit, "diagnostic", 64))
                result = {}
                diag._large_gradient(result, net, xi, q, False, 16)
                for k in ("grad_l_l2", "grad_k_l2", "grad_cos", "w1_loc_grad_l_l2", "grad_k_over_l"):
                    np.testing.assert_allclose(float(result[k]), row[k], rtol=1e-4, atol=1e-7)
        with torch.no_grad():
            failure, a = engine._readout(net, self.unit, self.x[:9], self.x)
            self.assertFalse(failure)
            b = engine._readout(copy, self.unit, self.x[:9], self.x)[1]
            for k in a:
                np.testing.assert_array_equal(a[k], b[k])
            xi, _ = models.transform(net, models.noise(net, self.unit, None, 500))
            np.testing.assert_array_equal(a["gates"], net.decoder.events(xi)["active"].numpy())
            np.testing.assert_allclose(a["pred_b"], net.decoder(self.x, xi).mean(0).numpy(),
                                       atol=1e-6, rtol=1e-5)

    def test_joint_events_and_thresholds(self):
        cfg = d.config(d.OSC, (20, 20, 20), scale_clip=1.5)
        net = models.prepare(cfg, self.unit, self.x, self.y)
        xi = torch.zeros(4, net.layout.dim)
        v = xi[:, net.layout.J:-2]
        v.fill_(1.)
        def observe():
            out = {}
            diag._gates(out, net, xi)
            return out
        self.assertEqual(observe()["hidden_paths"], 8000.)
        self.assertEqual(observe()["path_rate"], 1.)
        v[:, -20:] = 0.
        self.assertEqual(observe()["path_rate"], 0.)
        self.assertEqual(observe()["hidden_sparsity"], 100.)
        v.fill_(1.)
        v[:, :200] = 0.
        self.assertEqual(observe()["hidden_paths"], 8000.)
        self.assertEqual(observe()["path_rate"], 0.)
        v.fill_(1.)
        v[2:, -60:] = 0.
        obs = observe()
        self.assertEqual(obs["path_rate"], .5)
        self.assertEqual(obs["h3_pip_count"], 0)
        self.assertEqual(obs["hidden_paths"], 4000.)
        self.assertNotEqual(obs["hidden_paths"], 10**3)
        v[2:, -60:-40] = 1.
        v[:2, -60:-40] = 0.
        self.assertEqual(observe()["hidden_paths"], 0.)
        with torch.no_grad():
            for layer in net.flow.layers:
                layer.conditioner.output.bias[:net.layout.dim].fill_(3.)
        rec = diag.checkpoint(net, self.unit, models.describe(net), self.x, self.y, 0, 1)
        self.assertEqual(rec["made_saturation"], 1.)
        self.assertEqual(rec["made2_tau_saturation"], 1.)

    def test_blocked_monte_carlo(self):
        cfg = d.config(d.OSC, (20, 20, 20), policy="made", lr=1e-5)
        a, b = [models.prepare(cfg, self.unit, self.x, self.y) for _ in range(2)]
        oa, ob = [engine.optimizer(net, cfg) for net in (a, b)]
        for net, opt, block in ((a, oa, 256), (b, ob, 32)):
            failure, *_ = engine._advance(net, opt, cfg, self.unit, 1, 0, block, False)
            self.assertFalse(failure)
        error = diag._sumsq(x.grad-y.grad for x, y in zip(a.parameters(), b.parameters()))
        norm = diag._sumsq(x.grad for x in a.parameters())
        self.assertLess(float((error/norm).sqrt()), 1e-5)
        for x, y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x, y, atol=2e-6, rtol=1e-5)

    def test_cuda_only_and_truth_guards(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                engine.configure_cuda()
        with self.assertRaises(ValueError):
            engine.fit(d.config(d.OSC), 7200, dict(x=self.x, y=self.y, true_support=range(10)))


if __name__ == "__main__":
    unittest.main()
