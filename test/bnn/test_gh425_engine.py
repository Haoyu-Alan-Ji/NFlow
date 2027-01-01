"""Numerical comparisons to original L1 and 2B, including optimizer state."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Python.bnn.model import Layout
from experiments.bnn.ablation4.engine import ADAM
from experiments.bnn.depth_tuning.models import digest, noise, streams, transform
from experiments.bnn.gh103 import engine as previous, gates as prior_gates, latent
from experiments.bnn.gh500 import engine as original
from experiments.bnn.gh425 import design as d, engine, gates, model


class GH425Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        rng = np.random.default_rng(d.PILOT)
        shapes = dict(x=(23, 200), y=(23,), xa=(14, 200), ya=(14,), xb=(17, 200))
        cls.data = {k: rng.normal(size=s).astype("float32") for k, s in shapes.items()}
        cls.x, cls.y = (torch.from_numpy(cls.data[k]) for k in ("x", "y"))
        cls.unit = streams(d.PILOT, 200)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_initialization_only_one_mean(self):
        # Include both signs of the old location. The draw itself remains unconstrained.
        for seed in (9301, 9305):
            unit = streams(seed, 200)
            baseline, old = original.initialize(d.gh500.config("S", "L1"), unit, self.x, self.y)
            m = baseline.q0.loc.detach()[-2]
            self.assertEqual(float(m), d.original_m(seed))
            for name, value in zip(("L1", "A1", "A2", "A3", "A4", "A5"),
                                   (m, m.abs(), m+.05, m+.10, m+.15, m.abs()+.05), strict=True):
                net, audit = model.initialize(d.config(name), unit, self.x, self.y)
                self.assertEqual(audit["template_sha256"], old["template_sha256"])
                self.assertEqual(audit["tau0_original"], float(m))
                self.assertEqual(audit["tau0"], float(value))
                self.assertEqual(audit["tau_index"], net.layout.dim-2)
                self.assertEqual(digest(net.buffers()), digest(baseline.buffers()))
                for (k, ref), p in zip(baseline.named_parameters(), net.parameters(), strict=True):
                    expected = ref.detach()
                    if k == "q0.loc":
                        expected = expected.clone()
                        expected[-2] = value
                    self.assertTrue(torch.equal(p, expected), (name, k))
                eps = noise(net, unit, "diagnostic", 64)
                self.assertTrue(torch.equal(eps, noise(baseline, unit, "diagnostic", 64)))
                xi, _ = transform(net, eps)
                self.assertTrue((xi[:, -2] < 0).any() and (xi[:, -2] > 0).any())
        m = torch.tensor([d.original_m(s+r) for s in d.CONFIRM for r in d.starts(s)])
        self.assertEqual([int((a > 0).sum()) for a in (m, m.abs(), m+.05, m+.10, m+.15, m.abs()+.05)],
                         [11, 25, 23, 24, 25, 25])

    def test_actual_adam_groups_steps_and_unmodified_moments(self):
        # Compare full parameter tensors to a hook-free Adam proposal on the
        # very same clipped gradients. Locate targeted rows by inverse permutation.
        for i, (base, made) in enumerate(((1.2e-4, 2e-5), (2e-4, 2e-5), (2.4e-4, 2e-5),
                                          (4e-4, 2e-5), (6e-4, 2e-5), (1.5e-4, 1e-5),
                                          (3e-4, 1e-5)), 1):
            cfg = d.config(f"B{i}")
            net, _ = model.initialize(cfg, self.unit, self.x, self.y)
            opt = model.optimizer(net, cfg)
            groups = [[net.q0.loc, net.q0.raw_log_scale], list(net.flow.parameters())]
            expected = [[id(p) for p in group] for group in groups]
            self.assertEqual([[id(p) for p in g["params"]] for g in opt.param_groups], expected)
            self.assertCountEqual([id(p) for p in net.parameters()], expected[0]+expected[1])
            self.assertEqual(tuple(g["lr"] for g in opt.param_groups), (base, made))
            before = {p: p.detach().clone() for p in net.parameters()}
            proposal = {p: u.clone() for p, u in before.items()}
            plain = torch.optim.Adam([dict(params=[proposal[p] for p in group], lr=lr)
                                      for group, lr in zip(groups, (base, made), strict=True)], **ADAM)
            reason, _, _, norm, record = engine.advance(net, opt, cfg, self.unit, 1, probe=True)
            self.assertFalse(reason)
            self.assertLess(norm, cfg["clip"])
            self.assertEqual([record["lr_"+k] for k in ("base", "made", "w1_scale", "w1_shift")],
                             [base, made, made, made/2])
            for p, v in proposal.items():
                v.grad = p.grad
            plain.step()
            for layer in net.flow.layers:
                head = layer.conditioner.output
                rows = net.layout.dim+layer.inverse_permutation[net.layout.blocks[0][0]]
                for p in (head.weight, head.bias):
                    v = proposal[p]
                    self.assertTrue(torch.any(v[rows] != before[p][rows]))
                    v[rows] = torch.lerp(before[p][rows], v[rows], .5)
            for p, v in proposal.items():
                self.assertTrue(torch.equal(p, v), i)
                self.assertEqual(int(opt.state[p]["step"]), 1)
                for field in ("exp_avg", "exp_avg_sq"):
                    self.assertTrue(torch.equal(opt.state[p][field], plain.state[v][field]))
            for k, group in zip(("base", "made"), groups, strict=True):
                update = torch.cat([(p.detach()-before[p]).flatten() for p in group])
                grad = torch.cat([p.grad.flatten() for p in group])
                self.assertAlmostEqual(float(record[k+"_update_rms"]), float(update.double().square().mean().sqrt()))
                self.assertAlmostEqual(float(record[k+"_grad_rms"]), float(grad.double().square().mean().sqrt()))
            opt.param_groups[0]["lr"] = 0.
            with self.assertRaises(ValueError):
                engine.advance(net, opt, cfg, self.unit, 2)

    def test_signed_gates_and_exact_transition_steps(self):
        spec = Layout((2, 1, 1, 1), R=2, r=(1, 1, 2, 2))
        for b in (-.05, -.02, 0., .01, .02, .05, .10, .20):
            dec = gates.LayerDecoder(spec, 2.25, "S", b)
            xi = torch.zeros(6, spec.dim, dtype=torch.double)
            z = torch.tensor([-.2, 0., 1e-6, .75, 2.25, 3.], dtype=xi.dtype)
            xi[:, spec.J] = z+b
            xi[:, spec.J+1] = torch.tensor([-1., -1., -1., 3., 3., 3.])+b
            xi[:, spec.J+2:-2] = torch.tensor([.01, .75], dtype=xi.dtype)
            xi.requires_grad_()
            event = dec.events(xi)
            self.assertEqual(event["active"][:, 0].tolist(), [False, False, True, True, True, True])
            self.assertEqual(int((event["active"][:, :2].double().mean(0) > .5).sum()), 1)
            self.assertEqual(event["gate"][:2, 0].tolist(), [0., 0.])
            self.assertEqual(event["gate"][-2:, 0].tolist(), [1., 1.])
            self.assertTrue(event["active"][:, 2:].all())
            self.assertEqual(dec.paths(xi).tolist(), [0., 0., .5, 1., 1., 1.])
            u = z[3]
            expected = torch.sigmoid(2.25/(2.25-u)-2.25/u)
            self.assertAlmostEqual(float(event["gate"][3, 0]), float(expected), places=13)
            self.assertTrue(torch.allclose(event["gate"][:, 3], expected))
            event["gate"][:, 0].sum().backward()
            grad = xi.grad[:, spec.J]
            self.assertTrue(xi.grad.isfinite().all())
            self.assertTrue(torch.equal(grad, -xi.grad[:, -2]))
            self.assertEqual(grad[[0, 1, 4, 5]].tolist(), [0.]*4)
            self.assertAlmostEqual(float(grad[3]), float(expected*(1-expected)*2.25*((2.25-u)**-2+u**-2)))
        with self.assertRaises(ValueError):
            gates.LayerDecoder(spec, 2.25, "S", .03)
        for name in d.NEW:
            cfg = d.config(name)
            for step, policy in ((1, gates.FULL), (225, gates.FULL), (226, gates.HIDDEN_NATURAL),
                                 (375, gates.HIDDEN_NATURAL), (376, gates.NATURAL), (2000, gates.NATURAL)):
                self.assertEqual(gates.schedule(cfg, step), policy)
                self.assertIn(step, d.checkpoints(cfg))

    def test_original_prefix_compatibility_and_independent_branches(self):
        task = d.make("C1", d.PILOT, 0, pilot=True)
        source = d.prefix_for(task)
        with TemporaryDirectory() as tmp, patch.object(latent, "HIGH", 320):
            path = Path(tmp)/"prefix.pt"
            meta, raw = previous._run(source, self.data, pilot=True, checkpoint=path)
            saved = path.read_bytes()
            verified = engine.verify_prefix(path, source, self.data, True)
            self.assertEqual(verified["prefix_hashes"], meta["prefix_hashes"])
            self.assertEqual(verified["next_mc_seed"], self.unit["mc_seed"]+6)
            with self.assertRaises(ValueError):
                engine.verify_prefix(path, source, dict(self.data, x=self.data["x"]+1), True)
            for name, b in (("L1", 0.), ("C5", .05)):
                cfg = d.config(name)
                net, _ = model.initialize(cfg, self.unit, self.x, self.y)
                opt = model.optimizer(net, cfg)
                model.load_prefix(path, source, net, opt, self.unit, True)
                gates.install(net, b)
                ref, adam, unit, _ = previous.restore(source, self.data, path, True)
                if b:
                    prior_gates.install(ref)
                xi = torch.from_numpy(raw["xi_5"])
                for policy in (gates.HIDDEN_NATURAL, gates.NATURAL):
                    self.assertTrue(torch.equal(net.decoder(self.x, xi, policy=policy),
                                                ref.decoder(self.x, xi, policy=policy)))
                self.assertFalse(original.advance(ref, adam, source["config"], unit, 6, True)[0])
                self.assertFalse(engine.advance(net, opt, cfg, unit, 6, True, True)[0])
                self.assertEqual(original._fingerprint(ref, adam, source["config"], unit, 6, True),
                                 original._fingerprint(net, opt, cfg, unit, 6, True))
            branch = Path(tmp)/"branch.pt"
            result, a = engine._run(task, self.data, pilot=True, checkpoint=path, branch_path=branch)
            self.assertEqual(result["updates"], 7)
            self.assertEqual(result["probe_steps"], list(range(5, 13)))
            self.assertEqual(result["prefix_hashes"], meta["prefix_hashes"])
            self.assertTrue(result["audit"]["verified_reload"])
            np.testing.assert_array_equal(a["xi_5"], raw["xi_5"])
            np.testing.assert_array_equal(a["original_gates"], raw["probe_gates"][-1])
            np.testing.assert_array_equal(a["original_amplitudes"], raw["probe_amplitudes"][-1])
            np.testing.assert_array_equal(a["original_b"], raw["probe_b"][-1, 2])
            np.testing.assert_array_equal(a["probe_b"][0, :2], raw["probe_b"][-1, :2])
            self.assertTrue(np.logical_or(a["probe_gates"][0], ~a["original_gates"]).all())
            self.assertTrue((a["probe_gates"][0] != a["original_gates"]).any())
            loaded, adam, unit, state = engine.restore(task, self.data, branch, True)
            self.assertEqual(state["next_mc_seed"], unit["mc_seed"]+6)
            self.assertFalse(engine.advance(loaded, adam, task["config"], unit, 6, True)[0])
            np.testing.assert_array_equal(loaded.q0.loc[loaded.layout.blocks[0][0]].detach().numpy(),
                                          a["probe_loc"][1])
            with self.assertRaises(ValueError):
                engine.verify_prefix(branch, source, self.data, True)
            with self.assertRaises(ValueError):
                engine._run(task, self.data, pilot=True, checkpoint=path, branch_path=path)
            self.assertEqual(path.read_bytes(), saved)
            engine.replay(task, a, self.data, pilot=True, device="cpu")
            with self.assertRaises(ValueError):
                engine.replay(task, dict(a, cutoff=0.), self.data, pilot=True, device="cpu")
            xb = self.data["xb"]
            corners = engine.interactions(task, a, xb, xb[:, 4:10], pilot=True, device="cpu")
            self.assertEqual(set(corners), {5, 12})
            for values in corners.values():
                np.testing.assert_array_equal(values[:, :, 0], values[:, :, 3])


if __name__ == "__main__":
    unittest.main()
