"""Check the crossed implementation against independent Adam and GH425 trajectories."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Python.bnn.model import Layout
from experiments.bnn.ablation4.engine import ADAM
from experiments.bnn.depth_tuning.models import digest, noise, streams, transform
from experiments.bnn.gh103 import latent
from experiments.bnn.gh500 import engine as original
from experiments.bnn.gh425 import design as historical, engine as previous, gates
from experiments.bnn.gh175 import design as d, engine, model


class GH175Engine(unittest.TestCase):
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

    def test_failed_prefix_uses_no_new_updates(self):
        with TemporaryDirectory() as tmp, patch.object(engine, 'advance', side_effect=AssertionError):
            for name in ('X1', 'X6'):
                t=d.make(name,d.PILOT,0,True)
                prev=dict(task=d.prefix_for(t),numeric_failure='nonfinite_gradient',
                          steps=2,failure_step=3,prefix_hashes={})
                f,a=engine._run(t,self.data,pilot=True,checkpoint=Path(tmp)/'prefix.pt',
                                branch_path=Path(tmp)/'branch.pt',failed_prefix=prev)
                self.assertEqual((f['updates'],f['steps'],f['failure_step']),(0,2,3))
                self.assertEqual(f['numeric_failure'],'prefix:nonfinite_gradient')
                self.assertNotIn('pred_a',a)
                self.assertFalse(list(Path(tmp).iterdir()))

    def test_initialization_only_one_mean(self):
        # Include both signs of the old location. The draw itself remains unconstrained.
        for seed in (9301, 9305):
            unit = streams(seed, 200)
            baseline, old = original.initialize(historical.gh500.config("S", "L1"), unit, self.x, self.y)
            m = baseline.q0.loc.detach()[-2]
            self.assertEqual(float(m), d.original_m(seed))
            for name in (*d.PREFIXES, *d.NEW):
                value = m if name in ("P4", "P5", "X4", "X5") else m.abs()+.05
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

    def test_actual_adam_groups_steps_and_unmodified_moments(self):
        # Compare full parameter tensors to a hook-free Adam proposal on the
        # very same clipped gradients. Locate targeted rows by inverse permutation.
        for i, base in enumerate((2e-4, 2.4e-4, 3e-4, 2e-4, 2.4e-4, 2e-4, 2.4e-4), 1):
            made = 2.e-5
            cfg = d.config(f"X{i}")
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
        for b in (0., .05):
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

    def test_historical_reconstruction_through_hidden_release(self):
        with TemporaryDirectory() as tmp, patch.object(latent, "HIGH", 320):
            for prefix, old in (("P3", "A5"), ("P4", "B2"), ("P5", "B3")):
                parent = d.make(prefix, d.PILOT, 0, pilot=True)
                source = historical.make(old, d.PILOT, 0, pilot=True)
                ref, full = previous._run(source, self.data, pilot=True)
                meta, raw = engine._run(parent, self.data, pilot=True, checkpoint=Path(tmp)/prefix)
                self.assertEqual(meta["prefix_hashes"], ref["prefix_hashes"])
                self.assertEqual(meta["probe_steps"], list(range(6)))
                self.assertEqual((meta["draws"], meta["updates"]), (0, 5))
                self.assertTrue(meta["audit"]["verified_reload"])
                for key in raw:
                    if key.startswith("probe_") or key in ("xi_3", "xi_4", "xi_5", "grad_norm"):
                        np.testing.assert_array_equal(raw[key], full[key][:len(raw[key])], err_msg=key)

    def test_readonly_shared_prefix_and_independent_natural_branches(self):
        source = d.make("P1", d.PILOT, 0, pilot=True)
        with TemporaryDirectory() as tmp, patch.object(latent, "HIGH", 320):
            path = Path(tmp)/"prefix.pt"
            meta, raw = engine._run(source, self.data, pilot=True, checkpoint=path)
            saved = path.read_bytes()
            verified = engine.verify_prefix(path, source, self.data, True)
            self.assertEqual(verified["prefix_hashes"], meta["prefix_hashes"])
            self.assertEqual(verified["next_mc_seed"], self.unit["mc_seed"]+6)
            with self.assertRaises(ValueError):
                engine.verify_prefix(path, source, dict(self.data, x=self.data["x"]+1), True)
            with self.assertRaises(ValueError):
                engine._run(source, self.data, pilot=True, checkpoint=path)
            with self.assertRaises(ValueError):
                engine._run(d.make("X7", d.PILOT, 0, True), self.data, pilot=True,
                            checkpoint=path, branch_path=Path(tmp)/"wrong.pt")
            for name, cutoff in (("X1", 0.), ("X6", .05)):
                task = d.make(name, d.PILOT, 0, True)
                branch = Path(tmp)/f"{name}.pt"
                result, a = engine._run(task, self.data, pilot=True, checkpoint=path, branch_path=branch)
                self.assertEqual(result["updates"], 7)
                self.assertEqual(result["probe_steps"], list(range(5, 13)))
                self.assertEqual(result["prefix_hashes"], meta["prefix_hashes"])
                self.assertEqual(result["continuity_updates"], 6)
                self.assertTrue(result["audit"]["verified_continuation"])
                self.assertTrue(result["audit"]["verified_reload"])
                np.testing.assert_array_equal(a["xi_5"], raw["xi_5"])
                np.testing.assert_array_equal(a["original_gates"], raw["probe_gates"][-1])
                np.testing.assert_array_equal(a["original_amplitudes"], raw["probe_amplitudes"][-1])
                np.testing.assert_array_equal(a["original_b"], raw["probe_b"][-1, 2])
                np.testing.assert_array_equal(a["probe_b"][0, :2], raw["probe_b"][-1, :2])
                self.assertTrue(np.logical_or(~a["probe_gates"][0], a["original_gates"]).all())
                self.assertEqual((a["probe_gates"][0] != a["original_gates"]).any(), bool(cutoff))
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
                    engine.replay(task, dict(a, cutoff=.05-cutoff), self.data, pilot=True, device="cpu")
                xb = self.data["xb"]
                corners = engine.interactions(task, a, xb, xb[:, 4:10], pilot=True, device="cpu")
                self.assertEqual(set(corners), {5, 12})
                for values in corners.values():
                    np.testing.assert_array_equal(values[:, :, 0], values[:, :, 3])
            with self.assertRaises(ValueError):
                engine.restore(task, self.data, Path(tmp)/"X1.pt", True)


if __name__ == "__main__":
    unittest.main()
