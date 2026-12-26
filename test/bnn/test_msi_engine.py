"""Structural checks use deliberately nonzero affine heads. No CPU research fits."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from Python.bnn.flow import StackedIAF
from Python.bnn.model import BNN, Layout
from Python.bnn.train import initialize
from experiments.bnn.fit import LAYOUT
from experiments.bnn.msi_bnn import conditioners as cond, engine


def nonzero(net):
    with torch.no_grad():
        for layer in net.layers:
            h = layer.conditioner
            if isinstance(h, cond.PrefixNADE):
                h.C.normal_(std=.04)
                h.bias.fill_(.5)
                h.d.normal_(std=.05)
            else:
                for projection in h.hidden:
                    projection.bias.fill_(.5)
                h.output.weight.normal_(std=.04)
                h.output.bias.normal_(std=.05)


UNIT = dict(seed=907881, rep=1, init_seed=8723, flow_seed=90788, mc_seed=587124, final_seed=62188)
BASE = dict(network="uniform", gate_type="normalized_requ", gate_scale=1.,
            mc=32, warmup=2, c=2., G=5., reset=False)


class Conditioners(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_nade_excludes_current_across_block_boundaries(self):
        torch.manual_seed(177)
        from Python.bnn.flow import MADE
        net = cond.PrefixNADE(MADE(147, 8)).double()
        x = torch.randn(3, 147, dtype=torch.float64)
        expected = (x[:, :, None]*net.W).cumsum(1)
        expected = torch.cat([torch.zeros_like(expected[:, :1]), expected[:, :-1]], dim=1)
        torch.testing.assert_close(net.prefix(x), expected)
        yp = net.prefix(x)
        x[:, 64:] += 8.
        self.assertTrue(torch.equal(yp[:, :65], net.prefix(x)[:, :65]))

    def test_nonzero_head_strict_prefix_jacobian_and_inverse(self):
        torch.manual_seed(15)
        d = 23
        roles = dict(U=range(13), V=range(13, 20), tau=range(20, 23))
        xx = .15*torch.randn(2, d, dtype=torch.float64)
        for name in cond.NETWORKS:
            with self.subTest(name=name):
                flow = StackedIAF(d, roles, K=3, hidden_units=20, seed=18).double()
                cond.configure(flow, name)
                y, ld = flow(xx, True)
                self.assertTrue(torch.equal(y, xx) and not torch.count_nonzero(ld))
                nonzero(flow)
                for layer in flow.layers:
                    def head(vec):
                        return torch.stack(layer._params(vec[None]), dim=0)[:, 0, :]
                    jac = torch.autograd.functional.jacobian(head, xx[0])
                    self.assertGreater(jac.abs().max().item(), 0)
                    self.assertEqual(int(jac.triu().count_nonzero()), 0)
                    p, inv = layer.permutation, layer.inverse_permutation
                    self.assertTrue(torch.equal(p[inv], torch.arange(d)))
                y, ld = flow(xx, True)
                restored, ild = flow.inverse(y, True)
                torch.testing.assert_close(restored, xx, atol=2e-12, rtol=1e-12)
                torch.testing.assert_close(ild, -ld, atol=2e-12, rtol=1e-12)
                # Independent central differences for the complete three-layer map.
                eye = torch.eye(d, dtype=xx.dtype)*1e-6
                diff = (flow(xx[0]+eye)-flow(xx[0]-eye))/(2e-6)
                sign, logdet = torch.linalg.slogdet(diff)
                self.assertEqual(float(sign), 1.)
                torch.testing.assert_close(logdet, ld[0], atol=1e-7, rtol=1e-7)
                (y.square().sum()+ld.sum()).backward()
                for p in flow.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                other = StackedIAF(d, roles, K=3, hidden_units=20, seed=18).double()
                cond.configure(other, name)
                other.load_state_dict(flow.state_dict())
                self.assertTrue(torch.equal(other(xx), y))

    def test_real_dimensions_reachability_and_common_initialization(self):
        x, y = torch.zeros(3, 200), torch.zeros(3)
        base = None
        for name in cond.NETWORKS:
            net, layers = engine.prepare(dict(BASE, network=name), UNIT, x, y)
            init = engine._digest(list(net.q0.parameters()) + [net.flow.orderings])
            base = base or init
            self.assertEqual(base, init)
            self.assertEqual([r["boundaries"] for r in layers], [[4461, 4701], [240, 242], [2, 4463]]*2)
            counts = cond.counts(net, layers)
            self.assertLess(counts["effective_parameters"], counts["trainable_parameters"])
            self.assertEqual(counts["trainable_parameters"], 10902322 if name=="nade" else 11001394)
            if name == "nade":
                continue
            for details, layer in zip(layers, net.flow.layers):
                degrees = details["degrees"]
                self.assertEqual(len(degrees), 128)
                self.assertEqual((min(degrees), max(degrees)), (1, 4702))
                if name != "uniform":
                    for cut in details["boundaries"]:
                        self.assertEqual(degrees.count(cut), 8 if name == "multi" else 1)
                made = layer.conditioner
                # Read reachability from the actual masks. Only paths through BOTH layers count.
                for index in (240, 241):
                    hidden = made.output.mask[index]
                    self.assertTrue(torch.equal(hidden, made.output.mask[index+4703]))
                    reachable = (hidden @ made.hidden[1].mask @ made.hidden[0].mask)>0
                    if details["role_order"][0] == "V":
                        if name == "uniform":
                            self.assertEqual(int(hidden.sum()), 7)
                            self.assertEqual(int(reachable[:240].sum()), 223)
                        else:
                            self.assertEqual(int(reachable[:240].sum()), 240)
                    self.assertFalse(reachable[index:].any())

    def test_accidental_boundaries_protected_and_tie_break(self):
        # Exactly even spacing, cuts midway between two disposable grid points.
        self.assertEqual(cond.degrees(18, 9, (6, 12), "boundary"), [1, 3, 6, 7, 9, 12, 13, 15, 17])
        g = cond.degrees(18, 25, (5, 11), "multi")
        self.assertEqual((g.count(5), g.count(11), len(g), min(g), max(g)), (8, 8, 25, 1, 17))

    def test_original_flow_and_base_density_exact(self):
        x, y = torch.zeros(7, 200), torch.ones(7)
        ref = initialize(x, y, LAYOUT, UNIT["init_seed"], flow_seed=UNIT["flow_seed"])
        torch.manual_seed(705)
        eps = torch.randn(32, LAYOUT.dim)
        torch.manual_seed(705)
        xi, logq = ref.sample_posterior(32)
        net, _ = engine.prepare(BASE, UNIT, x, y)
        drawn, log, _ = engine.transform(net, eps)
        self.assertTrue(torch.equal(drawn, xi) and torch.equal(log, logq))
        self.assertTrue(torch.equal(ref.decoder(x, xi), net.decoder(x, drawn)))
        self.assertEqual(engine._digest(ref.parameters()), engine._digest(net.parameters()))

    def test_uneven_mc_chunk_gradients(self):
        torch.manual_seed(3321)
        x = torch.randn(12, 4, dtype=torch.float64)
        y = torch.randn(12, dtype=torch.float64)
        layout = Layout((4, 4, 3, 1), 2, (1,)*4+(2,)*7)
        eps = torch.randn(11, layout.dim, dtype=x.dtype)
        for name in cond.NETWORKS:
            net = BNN(x, y, layout, flow_hidden_units=20, K_flow=3, gate_type="smooth_step",
                      gate_scale=2.78642)
            cond.configure(net.flow, name)
            nonzero(net.flow)
            for forced in [True, False]:
                z0 = net.q0.loc + net.q0.raw_log_scale.clamp(-5., 2.).exp() * eps
                xi, logdet = net.flow(z0, True)
                total = (net.log_likelihood(xi, force_all_on=forced) + net.log_prior(xi)
                         - net.q0.log_prob(z0) + logdet).mean()
                expected = torch.autograd.grad(-total, tuple(net.parameters()))
                result, _ = engine.gradients(net, eps, 4, forced)
                torch.testing.assert_close(total, result, rtol=1e-12, atol=1e-12)
                for p, ref in zip(net.parameters(), expected):
                    torch.testing.assert_close(p.grad, ref, rtol=1e-11, atol=1e-11)


@unittest.skipUnless(torch.cuda.is_available(), "Hardware-only continuation checks")
class CUDAContinuations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(430200)
        cls.x = rng.normal(size=(32, 200)).astype("f4")
        cls.y = rng.normal(size=32).astype("f4")
        cls.mode = torch.are_deterministic_algorithms_enabled()
        cls.tf32 = torch.backends.cuda.matmul.allow_tf32
        cls.dnn = torch.backends.cudnn.allow_tf32
        engine.configure_cuda()

    @classmethod
    def tearDownClass(cls):
        torch.use_deterministic_algorithms(cls.mode)
        torch.backends.cuda.matmul.allow_tf32 = cls.tf32
        torch.backends.cudnn.allow_tf32 = cls.dnn

    def test_exact_stop_restore_and_adam_fork(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def run(cfg, directory, **kw):
                return engine.train(cfg, UNIT, self.x, self.y, root/directory, steps=4,
                                    checkpoint_every=2, **kw)
            def interrupt(step):
                if step == 2:
                    raise InterruptedError("simulated preemption")
            shared = root/"prefix"
            _, full, ref = run(BASE, "whole", prefix_dir=shared)
            with self.assertRaises(InterruptedError):
                run(BASE, "partial", progress=interrupt)
            _, repeat, again = run(BASE, "partial")
            self.assertEqual(again["resumed_step"], 2)
            self.assertTrue(torch.equal(full, repeat))
            for key in ("warm_param_hash", "warm_rng_hash", "warm_adam_hash",
                        "final_adam_hash", "final_param_hash", "final_noise_hash", "final_draw_hash"):
                self.assertEqual(ref[key], again[key])
            net, switched, reset = run(dict(BASE, reset=True), "reset", prefix_dir=shared)
            self.assertTrue(reset["prefix_reused"])
            self.assertEqual((ref["adam_steps"], reset["adam_steps"]), (4, 2))
            for key in ("warm_param_hash", "warm_rng_hash", "warm_adam_hash", "final_noise_hash"):
                self.assertEqual(reset[key], ref[key])
            self.assertFalse(torch.equal(switched, full))
            self.assertEqual(net.decoder.gate_type, "normalized_requ")
            with self.assertRaises(ValueError):
                run(dict(BASE, gate_scale=2., gate_type="smooth_step"), "whole")
            with self.assertRaises(InterruptedError):
                run(BASE, "oom", progress=interrupt)
            _, _, changed = run(BASE, "oom", chunk=16)
            self.assertEqual(changed["resumed_step"], 2)
            with np.load(root/"oom"/"trace.npz") as z:
                np.testing.assert_array_equal(z["chunk"], [32, 32, 16, 16])

    def test_mc_prefix_and_model_failure_serialization(self):
        a = engine.noise(UNIT, 5, "cuda")
        b = engine.noise(dict(UNIT, init_seed=2, final_seed=3, flow_seed=4), 5, "cuda")
        self.assertTrue(torch.equal(a[:32], b[:128][:32]))
        self.assertFalse(torch.equal(a, engine.noise(UNIT, 6, "cuda")))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(engine.NumericalFailure) as caught:
                engine.train(BASE, UNIT, self.x, self.y*1.e28, tmp, steps=3)
            self.assertEqual(caught.exception.step, 1)
            json.dumps(caught.exception.stats, allow_nan=False)
            with np.load(Path(tmp)/"trace.npz") as d:
                self.assertFalse(d["grad_norm"].size)
            with self.assertRaises(ValueError):
                engine.train(BASE, UNIT, self.x, np.full_like(self.y, np.nan), tmp, steps=3)

    def test_original_cuda_training_against_generic_model(self):
        """Standard generic ELBO and IAF with this experiment's per-step paired noise."""
        x, y = [torch.as_tensor(v, device="cuda") for v in (self.x, self.y)]
        original = initialize(x, y, LAYOUT, UNIT["init_seed"], flow_seed=UNIT["flow_seed"])
        opt = torch.optim.Adam(original.parameters(), lr=3.e-4)
        for step in range(1, 5):
            opt.zero_grad(set_to_none=True)
            rng = torch.Generator(device="cuda").manual_seed(UNIT["mc_seed"]+step)
            eps = torch.randn(256, LAYOUT.dim, device="cuda", generator=rng)[:32]
            z0 = original.q0.loc + original.q0.raw_log_scale.clamp(-5., 2.).exp()*eps
            xi, det = original.flow(z0, True)
            q = original.q0.log_prob(z0)-det
            loss = -(original.log_likelihood(xi, force_all_on=step<=2)+original.log_prior(xi)-q).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(original.parameters(), 5.)
            opt.step()
        with tempfile.TemporaryDirectory() as tmp:
            fitted, _, _ = engine.train(BASE, UNIT, self.x, self.y, tmp, steps=4)
            for a, b in zip(original.parameters(), fitted.parameters(), strict=True):
                self.assertTrue(torch.equal(a, b))
            path = Path(tmp)/"checkpoint.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            state["model"]["q0.loc"][0] += 1.
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "integrity"):
                engine.train(BASE, UNIT, self.x, self.y, tmp, steps=4)
