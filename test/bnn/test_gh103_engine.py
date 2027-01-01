"""Paired training and archival invariants under the GH103 interventions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Python.bnn.model import Layout
from experiments.bnn.depth_tuning.models import digest, noise, objective, streams, transform
from experiments.bnn.gh500 import engine as old
from experiments.bnn.gh103 import design as d, engine, gates, latent, model, shift, templates
from experiments.bnn.gh500.protocol import data_dir, folder, sha, write


class Interventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        rng = np.random.default_rng(d.PILOT)
        shapes = dict(x=(23, 200), y=(23,), xa=(14, 200), ya=(14,), xb=(17, 200))
        cls.data = {k: rng.normal(size=shape).astype("float32") for k, shape in shapes.items()}
        cls.x, cls.y, *cls.eval_args = [torch.from_numpy(cls.data[k]) for k in shapes]
        cls.cfg, cls.unit = d.config("1"), streams(d.PILOT, 200)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def fresh(self):
        return old.initialize(self.cfg, self.unit, self.x, self.y)

    def test_bounds_and_draw_first(self):
        for group, release in (("1", 375), ("2A", 375), ("2B", 375), ("3A", 525), ("3B", 525)):
            cfg = d.config(group)
            self.assertEqual(gates.schedule(cfg, 225), gates.FULL)
            self.assertEqual(gates.schedule(cfg, 226), gates.HIDDEN_NATURAL)
            self.assertEqual(gates.schedule(cfg, release), gates.HIDDEN_NATURAL)
            self.assertEqual(gates.schedule(cfg, release+1), gates.NATURAL)
        spec = Layout((2, 1, 1, 1), R=2, r=(1, 1, 2, 2))
        dec = gates.LayerDecoder(spec, 2.25, "S", .05)
        xi = torch.zeros(6, spec.dim, dtype=torch.double)
        xi[:, spec.J:-2] = torch.tensor([[.04, 0., .02, 1.], [.05, 0., 1., 0.],
                                        [.050001, 0., 1., 0.], [.75, 0., 0., 1.],
                                        [2.3, 0., 1., 1.], [3., 8., 0., 0.]], dtype=xi.dtype)
        xi.requires_grad_()
        e = dec.events(xi)
        self.assertEqual(e["active"][:, 0].tolist(), [False, False, True, True, True, True])
        self.assertEqual(int((e["active"][:, :2].double().mean(0) > .5).sum()), 1)
        self.assertEqual(int((e["raw_margin"][:, :2].mean(0) > .05).sum()), 2)
        self.assertEqual(e["gate"][:2, 0].tolist(), [0., 0.])
        self.assertEqual(e["gate"][-2:, 0].tolist(), [1., 1.])
        self.assertTrue(e["active"][0, 2])
        self.assertEqual(dec.paths(xi).tolist(), [0., 0., 0., 0., .5, 0.])
        u = torch.tensor(.75-.05, dtype=xi.dtype)
        self.assertEqual(float(e["gate"][3, 0]), float(torch.sigmoid(2.25/(2.25-u)-2.25/u)))
        e["gate"].sum().backward()
        self.assertTrue(xi.grad.isfinite().all())

    def test_one_scalar_and_frozen_template(self):
        net, audit = self.fresh()
        original, _ = self.fresh()
        model.flip(net, audit)
        self.assertEqual(audit["flipped_coordinate"], net.layout.dim-2)
        for (name, a), (_, b) in zip(net.named_parameters(), original.named_parameters(), strict=True):
            if name == "q0.loc":
                b = b.detach().clone()
                b[-2].neg_()
            self.assertTrue(torch.equal(a, b), name)
        self.assertEqual(digest(net.buffers()), digest(original.buffers()))
        for stream in ("jitter", "diagnostic", 1, 375, 2000, None):
            self.assertTrue(torch.equal(noise(net, self.unit, stream, 64), noise(original, self.unit, stream, 64)))

    def test_reconstruct_and_transfer(self):
        task = d.make("3A", 9300, 1, 9320)
        source = d.original(task)
        unit = streams(source["run_seed"], 200)
        cfg = task["config"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, dst = data_dir(root, source), folder(root, source)
            src.mkdir(parents=True)
            dst.mkdir(parents=True)
            np.savez(src/"fit.npz", **self.data)
            write(src/"data.json", dict(data_hash="paired", files={"fit.npz":sha(src/"fit.npz")}))
            _, audit = old.initialize(cfg, unit, self.x, self.y)
            audit["activation_probe_indices"] = old.diagnostics.indices(len(self.x))
            write(dst/"audit.json", audit)
            write(dst/"done.json", dict(task=source, streams=unit, data_hash="paired",
                                       files={"audit.json":sha(dst/"audit.json")}))
            expected = templates.reconstruct(root, source)
            transferred, now = old.initialize(cfg, streams(task["run_seed"], 200), self.x+1, self.y+1)
            now.update(templates.describe(transferred, unit))
            for key, value in expected.items():
                self.assertEqual(now[key] == value, key != "buffers_sha256", key)
            write(dst/"audit.json", dict(audit, template_sha256="wrong"))
            with self.assertRaises(ValueError):
                templates.reconstruct(root, source)

    def test_zero_translation_cutoff_forced_gradients_and_archive(self):
        expected = {}
        for kind in ("old", "zeroA", "zeroB", "2B"):
            net, _ = self.fresh()
            if kind == "zeroA":
                shift.install(net, 0.)
                with self.assertRaises(ValueError):
                    shift.install(net, .5)
                with self.assertRaises(ValueError):
                    gates.install(net)
            elif kind == "zeroB":
                net.decoder = gates.LayerDecoder(net.layout, 2.25, "S", 0.)
            elif kind == "2B":
                gates.install(net)
                with self.assertRaises(ValueError):
                    shift.install(net, .5)
            eps = noise(net, self.unit, 375, 8)
            for policy in (gates.FULL, gates.HIDDEN_NATURAL, gates.NATURAL):
                if kind == "2B" and policy == gates.NATURAL:
                    continue
                net.zero_grad(set_to_none=True)
                loss = objective(net, eps, policy)
                loss.backward()
                xi, q = transform(net, eps)
                tensors = [loss.reshape(1), xi, q, net.decoder(self.x, xi, policy=policy)]
                tensors.extend(a.grad for a in net.parameters())
                stamp = digest(tensors)
                self.assertEqual(stamp, expected.setdefault(policy, stamp))
            if kind != "2B":
                err, a, _ = old._readout(net.eval(), self.unit, *self.eval_args, 12)
                self.assertFalse(err)
                for k, v in a.items():
                    np.testing.assert_array_equal(v, expected.setdefault(k, v))

    def test_shared_prefix_reload_and_replay(self):
        prefix, = d.prefixes(True)
        a, b = d.pilots()[1:3]
        cfg = prefix["config"]
        net, _ = self.fresh()
        opt = old.optimizer(net, cfg)
        stamps = {}
        for step in range(1, 7):
            self.assertFalse(old.advance(net, opt, cfg, self.unit, step, True)[0])
            stamps[step] = old._fingerprint(net, opt, cfg, self.unit, step, True)
        self.assertEqual((latent.HIGH, latent.ESTIMATE, latent.CHECK), (4096, 16384, 4096))
        # Test multiple blocks cheaply. The MSI pilot runs the full diagnostic sample sizes.
        with TemporaryDirectory() as tmp, patch.multiple(latent, HIGH=320, ESTIMATE=544, CHECK=321):
            path = Path(tmp)/"prefix.pt"
            meta, raw = engine._run(prefix, self.data, pilot=True, checkpoint=path)
            self.assertEqual(meta["prefix_hashes"], {str(j):stamps[j] for j in (3,4,5)})
            self.assertEqual(meta["updates"], 5)
            self.assertEqual(meta["tau0"], meta["diagnostics"][0]["high"]["x"]["base_tau"])
            saved = path.read_bytes()
            for task in (a, b):
                target = Path(tmp)/(task["group"]+".pt")
                f, arrays = engine._run(task, self.data, pilot=True, checkpoint=path, branch_path=target)
                self.assertFalse(f["numeric_failure"])
                self.assertEqual(f["updates"], 7)
                self.assertEqual(f["probe_steps"], list(range(5,13)))
                self.assertEqual(f["prefix_hashes"], meta["prefix_hashes"])
                self.assertEqual(saved, path.read_bytes())
                loaded, adam, unit, state = engine.restore(task, self.data, target, True)
                self.assertEqual(state["next_mc_seed"], unit["mc_seed"]+6)
                self.assertEqual(float(adam.state[loaded.q0.loc]["step"]), 5.)
                xi = transform(loaded, noise(loaded, unit, "diagnostic", 64))[0]
                np.testing.assert_array_equal(xi.detach().numpy(), raw["xi_5"]+arrays["shift_vector"])
                np.testing.assert_array_equal(arrays["probe_b"][0, :2], raw["probe_b"][-1, :2])
                np.testing.assert_array_equal(arrays["probe_gates"][0, :, 200:], raw["probe_gates"][-1, :, 200:])
                if task == a:
                    self.assertEqual(f["shift"]["forced_error"], 0.)
                    self.assertLess(f["shift"]["centered_error"], 1.e-6)
                    self.assertFalse(loaded.flow.translation.requires_grad)
                    self.assertNotEqual(f["shift"]["seed"], f["shift"]["check_seed"])
                else:
                    np.testing.assert_array_equal(arrays["probe_gates"][0, :, :200],
                                                  raw["probe_raw_margin"][-1, :, :200] > .05)
                result = engine.replay(task, arrays, self.data, True, "cpu")
                np.testing.assert_array_equal(result["pred_b"], arrays["pred_b"])
                repl = np.zeros((len(self.data["xb"]), 6), np.float32)
                corners = engine.interactions(task, arrays, self.data["xb"], repl, True, "cpu")
                self.assertEqual(set(corners), {5, 12})
                bad = dict(arrays, flow_tail=arrays["flow_tail"]+1.)
                with self.assertRaises(AssertionError):
                    engine.replay(task, bad, self.data, True, "cpu")
            net, opt, unit, _ = engine.restore(prefix, self.data, path, True)
            self.assertFalse(old.advance(net, opt, cfg, unit, 6, True)[0])
            self.assertEqual(old._fingerprint(net, opt, cfg, unit, 6, True), stamps[6])
            with self.assertRaises(ValueError):
                engine.restore(prefix, dict(self.data, x=self.data["x"]+1), path, True)
