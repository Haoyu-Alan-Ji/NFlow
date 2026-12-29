"""Numerical equivalence, normalized head steps and matched streams on small CPU datasets."""
import copy
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.bnn.depth_tuning import engine as depth
from experiments.bnn.u_init import diagnostics, design, engine, heads


class UEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.info = dict(seed=design.PILOT, marginal=[0.]*200, interaction=[.1]*200,
                        edges=[[i, i+1] for i in range(10)], weights=[.1]*10)
        g = torch.Generator().manual_seed(1369)
        cls.data = dict(x=torch.randn(32, 200, generator=g), y=torch.randn(32, generator=g),
                        xa=torch.randn(12, 200, generator=g), ya=torch.randn(12, generator=g),
                        xb=torch.randn(12, 200, generator=g))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_fixed_budget_and_schedule_boundaries(self):
        for name in ("L0", *design.LATE):
            cfg = design.osc("U0", name)
            for t in range(1, 576):
                self.assertEqual(heads.rates(name, t), (3e-4 if t <= 300 else 5e-5,)*4)
            points = engine.checkpoints(cfg)
            self.assertTrue({0, 50, 100, 200, 300, 301, 325, 375, 500, 575, 576, 750,
                             1000, 1500, 2000}.issubset(points))
            for t in range(576, 2001):
                x = t-575
                expected = {"L0": 3e-4, "L1": 5e-5,
                            "L2": 5e-5+2.5e-4*math.sin(.5*math.pi*min(1, x/425))**2,
                            "L3": 5e-5+2.5e-4*math.sin(math.pi*x/1425)**2,
                            "L4": 5e-5+2.5e-4*math.sin(2*math.pi*x/1425)**2}
                for eta in heads.rates(name, t):
                    self.assertAlmostEqual(eta, expected[name], places=15)
        for t in (1, 225, 226, 500, 575, 576, 2000):
            self.assertEqual(heads.rates("H0", t), (3e-4, 2e-5, 2e-5, 2e-5))
            self.assertEqual(heads.rates("H1", t), (3e-4, 2e-5, 1e-5, 2e-5))
            self.assertEqual(heads.rates("H2", t), (3e-4, 2e-5, 2e-5, 1e-5))
        self.assertTrue({0, 225, 226, 250, 300, 500, 2000}.issubset(engine.checkpoints(design.high())))

    def _high(self, hidden=(20, 40)):
        cfg = design.high(hidden)
        u = engine.streams(design.PILOT, 1000)
        x = torch.arange(5000, dtype=torch.float32).view(5, 1000).sin()
        return engine.prepare(cfg, u, x, self.data["y"][:5]), u

    def test_h0_adam_and_readout_match_previous_full(self):
        net, unit = self._high()
        ref, cfg = copy.deepcopy(net), design.high()
        old, opt = depth.optimizer(ref, cfg), heads.optimizer(net, cfg)
        depth._advance(ref, old, cfg, unit, 1, 225, 128, False)
        reason, _, _, _, q = heads.advance(net, opt, cfg, unit, 1, 128, True)
        self.assertFalse(reason)
        self.assertEqual(engine.digest(net.parameters()), engine.digest(ref.parameters()))
        for k in ("scale", "shift"):
            for part in ("bias", "weight"):
                self.assertGreater(float(q[f"w1_{k}_{part}_update_rms"]), 0.)
        _, now = engine._readout(net, unit, net.X, net.X)
        _, prior = depth._readout(ref, unit, ref.X, ref.X)
        for name in prior:
            np.testing.assert_array_equal(now[name], prior[name])

    def test_targeted_adam_preserves_moments_and_other_rows(self):
        # Use nonzero first and second moments, and identical gradients, including both head biases.
        for hidden, choice in zip(design.HIGH_NETS, ("H1", "H2"), strict=True):
            with self.subTest(hidden=hidden, schedule=choice):
                self.check_update(hidden, choice)

    def check_update(self, hidden, choice):
        cfg = design.high(hidden, choice)
        ref, unit = self._high(hidden)
        old = depth.optimizer(ref, cfg)
        for p in ref.parameters():
            p.grad = torch.full_like(p, .125)
        old.step()
        old.zero_grad(set_to_none=True)
        alt = copy.deepcopy(ref)
        opt = heads.optimizer(alt, cfg)
        opt.load_state_dict(copy.deepcopy(old.state_dict()))
        width = alt.layout.dim
        first = alt.layout.blocks[0][0]
        selected = {}
        for layer in alt.flow.layers:
            # Map original weight coordinates to output rows independently via the inverse ordering.
            rows = layer.inverse_permutation[first] + (width if choice == "H2" else 0)
            out = layer.conditioner.output
            for p in (out.weight, out.bias):
                selected[id(p)] = (rows, p.detach().clone())
        self.assertEqual(len(selected), 12)
        for a, b in zip(alt.parameters(), ref.parameters(), strict=True):
            a.grad = b.grad = torch.full_like(b, -.5)
        old.step()
        opt.step()
        for a, b in zip(alt.parameters(), ref.parameters(), strict=True):
            for moment in ("exp_avg", "exp_avg_sq", "step"):
                self.assertTrue(torch.equal(opt.state[a][moment], old.state[b][moment]))
            if id(a) not in selected:
                self.assertTrue(torch.equal(a, b))
                continue
            rows, original = selected[id(a)]
            keep = torch.ones(2*width, dtype=torch.bool)
            keep[rows] = False
            self.assertTrue(torch.equal(a[keep], b[keep]))
            proposal = b[rows] - original[rows]
            self.assertTrue((proposal != 0).all())
            torch.testing.assert_close(a[rows]-original[rows], .5*proposal, rtol=1e-6, atol=2e-12)

    def trial(self, cfg, data):
        return engine._run(cfg, design.PILOT, data, None, self.info, True, torch.device("cpu"))

    def test_paired_pilot_and_same_draw_arrays(self):
        l0, a = self.trial(design.osc(), self.data)
        l3, b = self.trial(design.osc("U0", "L3"), dict(self.data, xb=-self.data["xb"], ya=-self.data["ya"]))
        for result in (l0, l3):
            json.dumps(result, allow_nan=False)
            self.assertEqual((result["steps"], result["draws"], result["mc"]), (12, 500, 256))
            self.assertEqual(result["numeric_failure"], "")
            self.assertTrue(result["audit"]["identity"])
            self.assertTrue(all(q["grad_check_rel"] < 1.e-3 for q in result["diagnostics"]))
        self.assertEqual(l0["prefix_sha"], l0["audit"]["previous_prefix"])
        self.assertEqual(l0["prefix_sha"], l3["prefix_sha"])
        for k in diagnostics.ARCHIVE:
            np.testing.assert_array_equal(a[k][:4], b[k][:4])
        self.assertFalse(np.array_equal(a["probe_loc"][-1], b["probe_loc"][-1]))
        self.assertEqual(a["gates"].shape, (500, 260))
        self.assertEqual(a["amplitudes"].shape, (500, 200))
        self.assertEqual(a["probe_gates"].shape, (6, 64, 260))
        self.assertEqual(a["probe_amplitudes"].shape, (6, 64, 200))
        edges = np.asarray(self.info["edges"])
        for i, d in enumerate(l0["diagnostics"]):
            eb = a["probe_gates"][i][:, edges]
            ea = a["probe_amplitudes"][i][:, edges]
            self.assertAlmostEqual(eb.all(-1).mean(), d["candidate_joint"], places=6)
            self.assertAlmostEqual(ea.prod(-1).mean(), d["candidate_gate_product"], places=6)
            w = a["probe_loc"][i]
            self.assertAlmostEqual(abs(w[:, edges]).min(-1).max(0).mean(), d["loc_load"], places=6)
            self.assertAlmostEqual(d["xw1_var"], d["w1_sampling_var_mc"], places=6)
            self.assertAlmostEqual(d["w1_flow_draw_sd"], d["flow6_w1_out_sd"], places=6)
            self.assertAlmostEqual(a["probe_flow_sd"][i].mean(), d["w1_flow_draw_sd"], places=6)
            for j in range(1, 6):
                self.assertEqual(d[f"flow{j}_w1_out_sd"], d[f"flow{j+1}_w1_in_sd"])

    def test_conditional_variance_keeps_cross_weight_covariances(self):
        class Inputs:
            X = torch.tensor([[1., -1.], [1., 1.]])
        draws = torch.tensor([[[1., 1.]], [[-1., -1.]]])
        out = {}
        diagnostics._conditional_variance(out, Inputs, draws, torch.tensor([[1.], [-1.]]),
                                         torch.tensor([[1., 0.], [1., 0.]]))
        self.assertEqual(float(out["xw1_var_1"]), 2.)
        self.assertEqual(float(out["natural_pre1_var_1"]), 4.)

    def test_numeric_failure_preserves_observed_probes(self):
        with patch.object(heads, "advance", return_value=("nonfinite_gradient", .2, .1, False, {})):
            result, a = self.trial(design.osc("U4d"), self.data)
        self.assertEqual((result["steps"], result["draws"], result["failure_step"]), (0, 0, 1))
        self.assertEqual(result["prefix_sha"], "")
        self.assertEqual(set(a), set(diagnostics.ARCHIVE))
        self.assertAlmostEqual(result["diagnostics"][0]["loc_energy"], .2, places=6)
        self.assertEqual(result["numeric_failure"], "nonfinite_gradient")

    def test_no_extra_inputs_or_cpu_fallback(self):
        with self.assertRaises(ValueError):
            engine.fit(design.osc(), design.PILOT, dict(self.data, b=self.data["ya"]), None, self.info, True)
        with self.assertRaises(ValueError):
            engine._run(design.osc(), 8100, self.data, None, self.info, False, torch.device("cpu"))
