"""Numerical controls for the original and factored Full training paths."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Python.bnn.model import Decoder, Layout
from experiments.bnn.rwf_gating import design as d, diagnostics, engine, gates, rwf_model
from experiments.bnn.u_init import heads


class RWFEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(3)
        rng = np.random.default_rng(d.PILOT)
        cls.data = {k: rng.normal(size=shape).astype("float32") for k, shape in
                    dict(x=(20,200), y=(20,), xa=(12,200), ya=(12,), xb=(16,200)).items()}
        cls.x, cls.y = [torch.tensor(cls.data[k]) for k in ("x", "y")]
        cls.unit = engine.streams(d.PILOT, 200)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def trial(self, cfg, **changes):
        return engine._run(cfg, d.PILOT, dict(self.data, **changes), None, True, torch.device("cpu"))

    def test_switches_use_actual_update_numbers(self):
        for c in d.configs():
            w = 300 if c["p"] == 200 else 225
            tx = w + 150 * (c["gate"] in ("GH", "GL"))
            th = w + 150 * (c["gate"] in ("GX", "GL"))
            for t in (0, w, w+1, w+150, w+151, w+274, w+275, w+276, 575, 576, 2000):
                policy = gates.schedule(c, t)
                self.assertEqual((policy.force_x, policy.force_h), (t <= tx, t <= th))
                beta = .5 ** (1. - max(0., min(1., (t-w)/275)))
                self.assertEqual(policy.beta_x, beta if c["gate"] in ("TX", "TB") else 1.)
                self.assertEqual(policy.beta_h, beta if c["gate"] in ("TH", "TB") else 1.)
                if t:
                    expected = ((5.e-5 if 300 < t <= 575 else 3.e-4,)*4 if c["p"] == 200
                                else (3.e-4, 2.e-5, 2.e-5, 1.e-5))
                    self.assertEqual(heads.rates(c["schedule"], t), expected)
            self.assertEqual(gates.schedule(c, 2000), gates.NATURAL)
            self.assertEqual(gates.schedule(c, 12, True), gates.NATURAL)

    def test_margin_boundaries_and_layerwise_likelihood(self):
        spec = Layout((2, 2, 1), R=2, r=(1,1,2,2))
        dec = gates.LayerDecoder(spec, 3.)
        xi = torch.ones(1, spec.dim)
        xi[:, spec.J:] = torch.tensor([-.5, 1.5, .75, 4., 0., 0.])
        reference = Decoder(spec, 3., gate_type="smooth_step")
        x = torch.tensor([[1., 2.]])
        for forced in (False, True):
            self.assertTrue(torch.equal(dec(x, xi, force_all_on=forced), reference(x, xi, forced)))
        event = dec.events(xi)
        self.assertEqual(event["active"].tolist(), [[False, True, True, True]])
        for policy in (gates.Policy(True), gates.Policy(False, True), gates.Policy(beta_h=.5)):
            amp = dec.amplitudes(event, policy)[0]
            actual = dec(x, xi, policy=policy)
            expected = (amp[0]+2*amp[1]+1) * (amp[2]+amp[3])+1
            torch.testing.assert_close(actual[0, 0], expected)
        for dtype in (torch.float32, torch.float64):
            for delta in (2.25,3.):
                m = torch.tensor([-1.,0.,1.e-13,delta*.25,delta*.5,delta*.75,
                                  delta-1.e-13,delta,delta+1], dtype=dtype, requires_grad=True)
                a, b = [gates.smooth(m, delta, beta) for beta in (1., .5)]
                self.assertTrue((a[:2] == 0).all() and (b[:2] == 0).all())
                self.assertTrue((a[-2:] == 1).all() and (b[-2:] == 1).all())
                self.assertTrue(a[4] == b[4] == .5)
                self.assertTrue(b[3] > a[3] and b[5] < a[5])
                (a+b).sum().backward()
                self.assertTrue(m.grad.isfinite().all())

    def test_rwf_initial_derivatives_and_partition(self):
        initial = []
        for r in ("R1","R2","R3"):
            c = d.config(d.osc(), r, "G0")
            net, audit, _ = rwf_model.initialize(c, d.PILOT, self.unit, self.x, self.y)
            q = net.q0
            initial.append(audit["s0"])
            opt = rwf_model.optimizer(net, c)
            self.assertEqual({id(p) for p in q.parameters()}, {id(p) for p in opt.param_groups[0]["params"]})
            self.assertEqual(sum(p.numel() for p in q.parameters()), 2*net.layout.dim+(r!="R2")*20)
            self.assertEqual(isinstance(q.s, torch.nn.Parameter), r!="R2")
            self.assertEqual("s" in dict(q.named_buffers()), r=="R2")
            m, _, _ = rwf_model.coordinates(net)
            grad = torch.arange(m.numel()).view_as(m).float().cos()
            (m*grad).sum().backward()
            torch.testing.assert_close(q.vector.grad, q.s.exp()[:,None]*grad)
            if r != "R2":
                torch.testing.assert_close(q.s.grad, (m*grad).sum(1), atol=1.e-6, rtol=1.e-6)
            else:
                self.assertIsNone(q.s.grad)
        self.assertEqual(initial[1], initial[2])
        self.assertEqual(initial[0], [0.]*20)

    def test_g0_pilot_reference_prefix_and_corner_replay(self):
        cfg = d.config(d.osc(), "R0", "G0")
        meta, a = self.trial(cfg)
        json.dumps(meta, allow_nan=False)
        self.assertTrue(meta["audit"]["final_reference"])
        self.assertEqual(meta["audit"]["verified_steps"], [3,4,6,7,12])
        self.assertEqual((meta["mc"],meta["draws"]), (256,500))
        self.assertEqual(a["gates"].shape, (500,260))
        self.assertEqual(a["probe_rows"].shape, (13,20,len(diagnostics.ROW_FIELDS)))
        self.assertEqual(a["probe_variance"].shape, (13,20,3,3))
        np.testing.assert_array_equal(a["probe_b"][:4,1], a["probe_b"][:4,0])
        np.testing.assert_array_equal(a["probe_b"][4:,1], a["probe_b"][4:,2])
        np.testing.assert_array_equal(a["final_b"][2], a["pred_b"])
        np.testing.assert_array_equal(a["final_b"][1], a["final_b"][2])
        np.testing.assert_allclose(a["probe_variance"][..., :2].sum(-1), a["probe_variance"][..., 2])
        np.testing.assert_allclose(a["final_variance"][:, :2].sum(-1), a["final_variance"][:, 2])
        corners = engine.interactions(cfg, a, self.data["xb"], self.data["xb"][:,4:10], True, "cpu")
        self.assertEqual(tuple(corners), d.PILOT_DIFF)
        for v in corners.values():
            self.assertEqual(v.shape, (3,3,4,len(self.data["xb"])))
            np.testing.assert_array_equal(v[:,:,1:], np.repeat(v[:,:,:1], 3, axis=2))
        other, b = self.trial(d.config(d.osc(), "R0", "GH"), xb=-self.data["xb"], ya=-self.data["ya"])
        self.assertEqual(meta["prefix_sha"], other["prefix_sha"])
        np.testing.assert_array_equal(a["probe_loc"][:4], b["probe_loc"][:4])
        np.testing.assert_array_equal(b["probe_training"][4:6,:,:200], 1.)
        np.testing.assert_array_equal(b["probe_training"][4:6,:,200:], b["probe_amplitudes"][4:6,:,200:])
        self.assertFalse(np.array_equal(a["probe_loc"][-1], b["probe_loc"][-1]))

    def test_factored_reload_and_exact_increment(self):
        cfg = d.config(d.osc(), "R3", "GH")
        meta, raw = self.trial(cfg)
        self.assertTrue(meta["audit"]["verified_reload"])
        self.assertFalse(np.array_equal(raw["probe_rows"][0,:,0], raw["probe_rows"][-1,:,0]))
        steplen = np.linalg.norm(np.diff(raw["probe_loc"], axis=0), axis=-1)
        np.testing.assert_allclose(steplen, raw["probe_rows"][1:,:,2], rtol=1.e-5)

    def test_h2_head_mapping_both_depths(self):
        for shape in d.HIGH_NETS:
            cfg = d.config(d.high(shape, "H2"), "R0", "G0")
            net = engine.prepare(cfg, engine.streams(d.PILOT, 1000), torch.ones(3, 1000), torch.arange(3.))
            selected = list(heads.targets(net, "H2"))
            self.assertEqual(len(selected), 12)
            for i, (param, mask) in enumerate(selected):
                layer = net.flow.layers[i//2]
                rows = layer.inverse_permutation[net.layout.blocks[0][0]] + net.layout.dim
                self.assertEqual(len(rows), 20_000)
                self.assertIs(param, getattr(layer.conditioner.output, ("weight","bias")[i%2]))
                self.assertTrue(torch.equal(mask.flatten().nonzero().flatten(), rows.sort().values))

    def test_variance_includes_conditional_mean_and_bias(self):
        z = torch.tensor([[[0.],[2.]],[[2.],[4.]]])
        torch.testing.assert_close(diagnostics.variance(z), torch.tensor([[1.,1.,2.]], dtype=torch.float64))

    def test_failure_preserves_observed_probes_and_rejects_labels(self):
        cfg = d.configs()[0]
        with self.assertRaises(ValueError):
            self.trial(cfg, truth=self.data["y"])
        with patch.object(engine, "advance", return_value=("nonfinite_gradient", .2, None, {})):
            meta, a = self.trial(cfg)
        self.assertEqual((meta["steps"], meta["failure_step"], meta["draws"]), (0,1,0))
        self.assertEqual(meta["numeric_failure"], "nonfinite_gradient")
        self.assertEqual(len(a["probe_b"]), 1)
        self.assertNotIn("pred_a", a)
