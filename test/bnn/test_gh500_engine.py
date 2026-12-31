"""Isolated GH controls with the original MC counts and shortened training data."""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from Python.bnn.model import Decoder, Layout
from experiments.bnn.activation600 import design as previous, engine as old
from experiments.bnn.depth_tuning import engine as depth
from experiments.bnn.gh500 import design as d, diagnostics, engine, gates, model
from experiments.bnn.rwf_gating.analysis import replacements


def direct(spec, activation, x, xi, policy):
    """Construct a reference from raw blocks, without the training decoder."""
    reference = Decoder(spec, 2.25, gate_type="smooth_step")
    event = reference.events(xi)
    h = x[None].expand(len(xi), -1, -1)
    for i, ((w, b), amp) in enumerate(zip(spec.blocks, reference.by_layer(event["gate"]), strict=True)):
        if not (policy.force_x if i == 0 else policy.force_h):
            h = h * amp[:, None, :]
        src, dst = spec.widths[i:i+2]
        h = torch.bmm(h, xi[:, w].reshape(len(xi), dst, src).transpose(1, 2)) + xi[:, None, b]
        if i < len(spec.blocks)-1:
            h = F.silu(h) if activation == "S" else F.gelu(h, approximate="none")
    return h[..., 0]


class Gates(unittest.TestCase):
    def test_real_boundaries_and_shapes(self):
        cases = {"C-GH": 4901, "W1": 8881, "W2": 9721, "D1": 4881, "D2": 11361}
        for recipe in d.ALL:
            cfg = d.config("S", recipe)
            spec = model.layout(200, cfg["hidden"])
            self.assertEqual(tuple(spec.r), (1,)*200+(2,)*sum(cfg["hidden"]))
            if recipe in cases:
                self.assertEqual(spec.J, cases[recipe])
            if recipe in ("D1", "D2"):
                self.assertEqual(math.prod(cfg["hidden"]), 8000 if recipe == "D1" else 64000)
            end = {"H1": 300, "H2": 525}.get(recipe, 375)
            self.assertEqual(set(engine.checkpoints(cfg)), set(previous.STEPS) | {end, end+1, end+25})
            self.assertEqual(d.diff(cfg), tuple(sorted({225, 375, end, 2000})))
            for step in (0, 1, 225, 226, 300, 301, 375, 376, 525, 526, 2000):
                self.assertEqual(gates.schedule(cfg, step), gates.Policy(step <= end, step <= 225))
            lr = cfg["made_lr"]
            self.assertEqual(model.rates(cfg), (3.e-4, lr, lr, lr*.5))

    def test_both_depths_forward_gradient_and_restore(self):
        gen = torch.Generator().manual_seed(101)
        for hidden in ((3, 2), (3, 2, 4)):
            spec = Layout((4, *hidden, 1), R=2, r=(1,)*4+(2,)*sum(hidden))
            x = torch.randn(9, 4, generator=gen, dtype=torch.double, requires_grad=True)
            xi = torch.randn(6, spec.dim, generator=gen, dtype=torch.double)
            xi[:, spec.J:-2] = torch.rand(6, spec.G, generator=gen)*1.6+.5
            xi[:, -2:] = 0.
            xi.requires_grad_()
            for name in d.ACTIVATIONS:
                net = gates.LayerDecoder(spec, 2.25, name)
                clone = gates.LayerDecoder(spec, 2.25, name)
                clone.load_state_dict(net.state_dict(), strict=True)
                for policy in (gates.FULL, gates.HIDDEN_NATURAL, gates.NATURAL):
                    prediction = net(x, xi, force_all_on=policy)
                    expected = direct(spec, name, x, xi, policy)
                    torch.testing.assert_close(prediction, expected, atol=0, rtol=0)
                    self.assertTrue(torch.equal(prediction, clone(x, xi, policy=policy)))
                    grad = torch.autograd.grad(prediction.square().mean(), (x, xi))
                    ref = torch.autograd.grad(expected.square().mean(), (x, xi))
                    for a, b in zip(grad, ref, strict=True):
                        torch.testing.assert_close(a, b, atol=1.e-13, rtol=1.e-12)
                other = gates.LayerDecoder(spec, 2.25, "G" if name == "S" else "S")
                with self.assertRaisesRegex(ValueError, "activation"):
                    clone.load_state_dict(other.state_dict())


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(3)
        rng = np.random.default_rng(d.PILOT)
        shapes = dict(x=(23, 200), y=(23,), xa=(14, 200), ya=(14,), xb=(17, 200))
        cls.data = {k: rng.normal(size=shape).astype("float32") for k, shape in shapes.items()}
        cls.x, cls.y, *cls.eval_args = [torch.from_numpy(cls.data[k]) for k in shapes]
        cls.unit = engine.streams(d.PILOT, 200)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_old_c_forward_elbo_gradient_adam_and_final(self):
        # Same template, all three likelihood phases and a fresh 500-draw readout.
        for name in d.ACTIVATIONS:
            products = []
            for mod, cfg in ((old, previous.config(name, "C", "GH")), (engine, d.config(name, "C-GH"))):
                net, audit = mod.initialize(cfg, self.unit, self.x, self.y)
                opt = mod.optimizer(net, cfg)
                stamps = []
                for step in range(1, 7):
                    error, _, _, norm, update = mod.advance(net, opt, cfg, self.unit, step, True, True)
                    self.assertFalse(error)
                    stamps.append((norm, old._stamp(net, opt, update["pre_elbo_per_n"])))
                error, arrays, _ = mod._readout(net.eval(), self.unit, *self.eval_args, 6)
                self.assertFalse(error)
                products.append((audit, stamps, arrays))
            self.assertEqual(products[0][:2], products[1][:2])
            for key, ref in products[0][2].items():
                np.testing.assert_array_equal(ref, products[1][2][key], err_msg=key)

    def test_adam_midpoint_all_layouts_and_rates(self):
        for recipe in d.RECIPES:
            cfg = d.config("S", recipe)
            net, _ = model.initialize(cfg, self.unit, self.x, self.y)
            baseline = model.prepare(cfg, self.unit, self.x, self.y)
            opt = model.optimizer(net, cfg)
            standard = depth.optimizer(baseline, cfg)
            self.assertEqual(len(net.flow.layers), 6)
            shifted = {}
            w, bias = net.layout.blocks[0]
            for layer in net.flow.layers:
                mask = torch.zeros(2*net.layout.dim, dtype=torch.bool)
                mask[net.layout.dim + layer.inverse_permutation[w]] = True
                self.assertEqual(int(mask.sum()), 200*cfg["hidden"][0])
                self.assertFalse(mask[net.layout.dim + layer.inverse_permutation[bias]].any())
                shifted[id(layer.conditioner.output.weight)] = mask[:, None]
                shifted[id(layer.conditioner.output.bias)] = mask
            for step in (1, 2):
                before = []
                with torch.no_grad():
                    for a, b in zip(net.parameters(), baseline.parameters(), strict=True):
                        before.append(a.clone())
                        b.copy_(a)
                        a.grad = torch.full_like(a, .1 if step == 1 else -.02)
                        b.grad = a.grad.clone()
                opt.step()
                standard.step()
                for a, b, prior in zip(net.parameters(), baseline.parameters(), before, strict=True):
                    mask = shifted.get(id(a))
                    expected = b if mask is None else torch.where(mask, torch.lerp(prior, b, .5), b)
                    self.assertTrue(torch.equal(a, expected), recipe)
                    for key in ("step", "exp_avg", "exp_avg_sq"):
                        self.assertTrue(torch.equal(opt.state[a][key], standard.state[b][key]), recipe)

    def test_window_only_changes_at_release(self):
        # Exercise the real step indices with shared MC, extra probes and no intervening updates.
        traces = {}
        for recipe in ("H1", "C-GH", "H2"):
            cfg = d.config("G", recipe)
            net, _ = model.initialize(cfg, self.unit, self.x, self.y)
            opt = model.optimizer(net, cfg)
            traces[recipe] = {}
            for step in (1, 225, 226, 300, 301, 375, 376):
                error, *_ = engine.advance(net, opt, cfg, self.unit, step)
                self.assertFalse(error)
                if step == 300 and recipe == "H1":
                    diagnostics.checkpoint(net, self.unit, cfg, *self.eval_args, step, False, {}, True)
                traces[recipe][step] = engine._fingerprint(net, opt, cfg, self.unit, step)
        for step in traces["C-GH"]:
            self.assertEqual(traces["H1"][step] == traces["C-GH"][step], step <= 300)
            self.assertEqual(traces["H2"][step] == traces["C-GH"][step], step <= 375)

    def test_previews_replay_and_storage(self):
        paired = []
        for name, recipe in (("G", "H1"), ("G", "H2"), ("S", "D1"), ("G", "D2")):
            cfg = d.config(name, recipe)
            result, arrays = engine._run(cfg, d.PILOT, self.data, None, True)
            json.dumps(result, allow_nan=False)
            self.assertFalse(result["numeric_failure"])
            self.assertTrue(result["audit"]["verified_reload"])
            self.assertEqual((result["mc"], result["draws"]), (256, 500))
            self.assertEqual(result["probe_steps"], list(range(13)))
            self.assertEqual(result["replay_steps"], list(d.diff(cfg, True)))
            if recipe in ("H1", "H2"):
                paired.append(result["prefix_hashes"])
            for record in result["diagnostics"] + [result["final_check"]]:
                for prefix in ("forced_", "training_", ""):
                    for i in range(1, len(cfg["hidden"])+1):
                        for field in diagnostics.LAYER_FIELDS:
                            self.assertIn(f"{prefix}h{i}_{field}", record)
            np.testing.assert_array_equal(arrays["gates"], arrays["gate_margin"] > 0)
            np.testing.assert_array_equal(arrays["probe_b"][:4, 0], arrays["probe_b"][:4, 1])
            end = d.boundaries(cfg, True)[1]
            np.testing.assert_array_equal(arrays["probe_b"][end+1:, 1], arrays["probe_b"][end+1:, 2])
            np.testing.assert_array_equal(arrays["pred_b"], arrays["final_b"][2])
            xb, xp = self.data["xb"], replacements(d.PILOT, len(self.data["xb"]))
            corners = engine.interactions(cfg, arrays, xb, xp, True, "cpu")
            self.assertEqual(tuple(corners), d.diff(cfg, True))
            spec = model.layout(200, cfg["hidden"])
            for step, pred in corners.items():
                xi = torch.from_numpy(arrays[f"xi_{step}"])
                self.assertEqual(len(xi), 500 if step == 12 else 64)
                for j in range(3):
                    x = torch.from_numpy(xb.copy())
                    x[:, 4+2*j:6+2*j] = torch.from_numpy(xp[:, 2*j:2*j+2])
                    policy = gates.schedule(cfg, step, True)
                    parts = xi.split(50) if step == 12 else (xi,)
                    expected = torch.cat([direct(spec, name, x, p, policy) for p in parts]).mean(0)
                    np.testing.assert_array_equal(pred[1, j, 3], expected.numpy())
            with self.assertRaisesRegex(ValueError, "configuration"):
                engine.interactions(cfg, dict(arrays, config_id="wrong"), xb, xp, True, "cpu")
        self.assertEqual(paired[0]["4"], paired[1]["4"])
        self.assertNotEqual(paired[0]["5"], paired[1]["5"])

    def test_reject_old_work_and_preserve_failure(self):
        with self.assertRaisesRegex(ValueError, "Unregistered"):
            engine._run(d.config("G", "C-GH"), d.PILOT, self.data, None, True)
        cfg = d.config("S", "L2")
        with self.assertRaises(ValueError):
            engine._run(cfg, d.PILOT, dict(self.data, b=self.y), None, True)
        with patch.object(engine, "advance", return_value=("nonfinite_gradient", .1, 0., None, {})):
            result, arrays = engine._run(cfg, d.PILOT, self.data, None, True)
        self.assertEqual(result["numeric_failure"], "nonfinite_gradient")
        self.assertEqual(result["probe_steps"], [0])
        self.assertEqual(result["replay_steps"], [])
        self.assertNotIn("pred_a", arrays)
