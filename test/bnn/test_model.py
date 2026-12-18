"""Checks of node and scalar gates, and CPU regression against the fixed MLP."""
import importlib.util
import io
import math
import unittest

import torch
from torch.testing import assert_close

from Python.bnn.model import BNN, Decoder, Layout
from test.bnn.reference import fixed_source


class GateTest(unittest.TestCase):
    def test_empty_product(self):
        layout = Layout(widths=(2, 1, 1), nodes=(), R=1, r=())
        dec = Decoder(layout)
        xi = torch.tensor([[3., 1., 2., 1., -2., 100.]])
        assert_close(dec.effective(xi), xi[:, :5])
        assert_close(dec(torch.eye(2), xi), torch.tensor([[-1., -3.]]))
        assert_close(dec.paths(xi), torch.ones(1))

    def test_overlap_and_partial_node_selection(self):
        # U = (intercept, W1 by row, b1, W2). Index 1 belongs to two groups,
        # including the repeated entry in the last group, so its gate is 1/4.
        layout = Layout(widths=(2, 2, 1), nodes=((0, 0), (1, 1)),
                        groups=((1, 1, 2, 7),), R=2, r=(1, 2, 2))
        dec = Decoder(layout)
        self.assertEqual((layout.J, layout.G, layout.dim), (9, 3, 14))
        xi = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 1, 0, 1, -1]],
                          dtype=torch.float64)
        x = xi.new_tensor([[2., 1.]])
        assert_close(dec.events(xi)["gate"], xi.new_tensor([[.5, .8, .5]]))
        assert_close(dec.effective(xi), xi.new_tensor([[1, .5, 1.5, 2, 5, 6, 7, 4, 7.2]]))
        # Each outgoing gate acts once. Both biases and the intercept survive.
        assert_close(dec(x, xi), xi.new_tensor([[1 + 4 * 8.5 + 7.2 * 16]]))
        self.assertTrue(torch.autograd.gradcheck(lambda a: dec(x, a), xi.requires_grad_()))
        # The slab map sees the entire U, with no activation or threshold entries.
        joint = Decoder(layout, slab=lambda u: u + u.sum(dim=1, keepdim=True))
        assert_close(joint.effective(xi)[:, :2], xi.new_tensor([[46., 47 / 4]]))

    def test_edges_and_paths_by_draw(self):
        dec = Decoder(Layout(widths=(2, 2, 1), nodes=((0, 0), (1, 1)),
                             groups=((1,),), R=1, r=(1, 1, 1)))
        xi = torch.ones(3, dec.dim)
        xi[:, 9:] = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 0], [-1, 1, -1, 0]])
        # Zero margins are closed. A closed destination removes an induced
        # edge even when the incoming parameter is numerically nonzero.
        assert_close(dec.events(xi)["active"], xi[:, 9:12] > 0)
        self.assertEqual(dec.effective(xi)[1, 4].item(), 1)
        first, last = dec.edges(xi)
        assert_close(first, torch.tensor([[[0, 1], [1, 1]], [[0, 1], [0, 0]],
                                          [[0, 1], [0, 1]]], dtype=torch.bool))
        assert_close(last[:, 0], torch.tensor([[1, 1], [1, 0], [1, 1]], dtype=torch.bool))
        assert_close(dec.paths(xi), torch.tensor([.75, .25, .5]))

    def test_threshold_indexing_and_iaf_roles(self):
        for R, r in [(1, (1,) * 6), (6, tuple(range(1, 7))),
                     (3, (1, 1, 1, 2, 3, 3)), (2, (2, 1, 2, 1, 1, 2))]:
            with self.subTest(R=R):
                layout = Layout(widths=(2, 2, 2, 1), R=R, r=r)
                V = torch.tensor([[1., 0., -2., 3., 5., .5]])
                tau = torch.arange(R).float()[None, :]
                xi = torch.cat((torch.ones(1, layout.J), V, tau), dim=1)
                m = V - tau[:, [k - 1 for k in r]]
                events = Decoder(layout).events(xi)
                assert_close(events["margin"], m)
                assert_close(events["active"], m > 0)
                model = BNN(torch.eye(2), torch.zeros(2), layout, K_flow=3,
                            flow_hidden_units=8)
                roles = [set(range(layout.J)), set(range(layout.J, layout.J + 6)),
                         set(range(layout.J + 6, layout.dim))]
                for i, order in enumerate(model.flow.orderings.tolist()):
                    for role in roles[i:] + roles[:i]:
                        self.assertEqual(set(order[:len(role)]), role)
                        order = order[len(role):]
                    self.assertEqual(order, [])
                expected = -.5 * (xi.square().sum(dim=1) + layout.dim * math.log(2 * math.pi))
                assert_close(model.log_prior(xi), expected)

    def test_invalid_thresholds(self):
        for R, r in [(0, (1, 1)), (1., (1, 1)), (True, (1, 1)), (1, (1,)),
                     (2, (0, 1)), (2, (1, 3)), (2, (1, 1.)), (1, (True, 1))]:
            with self.subTest(R=R, r=r), self.assertRaises((TypeError, ValueError)):
                Layout(widths=(1, 1, 1), R=R, r=r)

    def test_prior_joint_probability(self):
        n = 500_000
        rng = torch.Generator().manual_seed(832)
        for R, truth in [(1, 1/3), (2, 1/4)]:
            layout = Layout(widths=(1, 1, 1), R=R, r=(1, R))
            xi = torch.randn(n, layout.dim, generator=rng)
            both = Decoder(layout).events(xi)["active"].all(dim=1)
            p = both.double().mean().item()
            se = math.sqrt(p * (1 - p) / n)
            print(f"Prior R={R}, n={n}, both={p:.6f}, MCSE={se:.6f}, target={truth:.6f}")
            self.assertLess(abs(p - truth), 4 * se)

    def test_save_load(self):
        layout = Layout(widths=(2, 2, 2, 1), R=3, r=(3, 2, 1, 3, 1, 2),
                        nodes=((2, 1), (1, 0), (0, 1)), groups=((2, 9), (9, 11), (2, 11)))
        for slab in (None, torch.nn.Tanh()):
            model = BNN(torch.eye(2, dtype=torch.float64), torch.zeros(2).double(),
                        layout, K_flow=3, flow_hidden_units=8, gate_scale=.7, slab=slab)
            with torch.no_grad():
                model.flow.layers[-1].conditioner.output.weight.normal_(std=.05)
            buffer = io.BytesIO()
            model.save(buffer)
            if slab is not None:
                buffer.seek(0)
                with self.assertRaises(ValueError):
                    BNN.load(buffer)
            buffer.seek(0)
            restored = BNN.load(buffer, slab=slab)
            self.assertEqual(restored.layout, layout)
            self.assertEqual(restored.options, model.options)
            assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
            torch.manual_seed(25)
            before = model.elbo_draws(20)
            torch.manual_seed(25)
            assert_close(restored.elbo_draws(20), before, atol=0, rtol=0)


class NumericalRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with fixed_source() as source:
            spec = importlib.util.spec_from_file_location("pinned_model", source / "model2.py")
            cls.old = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.old)

    def test_node_subsets(self):
        rng = torch.Generator().manual_seed(25)
        x = torch.randn(12, 2, generator=rng, dtype=torch.float64)
        for mode, nodes in [("feature_group", ((0, 0), (0, 1))),
                            ("unit_group", ((1, 0), (1, 1), (2, 0), (2, 1)))]:
            layout = Layout(widths=(2, 2, 2, 1), R=1, r=(1,) * len(nodes), nodes=nodes)
            xi = torch.randn(24, layout.dim, generator=rng, dtype=x.dtype)
            old = self.old.GroupedMLPDecoder(2, (2, 2), selection_mode=mode)
            assert_close(Decoder(layout)(x, xi), old(x, xi), rtol=1e-13, atol=1e-13)

    def test_shallow_initialization(self):
        x, y = torch.eye(2), torch.zeros(2)
        layout = Layout(widths=(2, 3, 1), R=1, r=(1, 1), nodes=((0, 0), (0, 1)))
        cfg = dict(K_flow=3, flow_hidden_units=8, init_sd=.35)
        old = self.old.GroupedBNNVI(x, y, hidden_dims=(3,), selection_mode="feature_group", **cfg)
        new = BNN(x, y, layout, **cfg)
        assert_close(old.q0.state_dict(), new.q0.state_dict(), atol=0, rtol=0)

    def test_combined_mlp(self):
        for dtype in (torch.float64, torch.float32):
            with self.subTest(dtype=dtype), torch.random.fork_rng(devices=[]):
                self.compare_mlp(dtype)

    def compare_mlp(self, dtype):
        errors = {}

        def check(label, a, b):
            tol = 128 * torch.finfo(dtype).eps
            assert_close(a, b, atol=tol, rtol=tol)
            error = (a.detach() - b.detach()).abs().max().item()
            errors[label] = max(error, errors.get(label, 0.))

        layout = Layout(widths=(3, 3, 2, 1), R=2, r=(1,) * 3 + (2,) * 5)
        torch.manual_seed(700)
        x, y = torch.randn(12, 3, dtype=dtype), torch.randn(12, dtype=dtype)
        cfg = dict(K_flow=6, flow_hidden_units=16, flow_hidden_layers=2, flow_seed=417)
        torch.manual_seed(701)
        old = self.old.GroupedBNNVI(x, y, hidden_dims=(3, 2),
                                    selection_mode="feature_unit_induced_edge", **cfg).to(dtype)
        torch.manual_seed(701)
        new = BNN(x, y, layout, **cfg).to(dtype)
        assert_close(old.flow.orderings, new.flow.orderings)
        self.assertEqual(list(dict(old.named_parameters())), list(dict(new.named_parameters())))
        for a, b in zip(old.parameters(), new.parameters()):
            check("init", a, b)
        # Default MADE outputs are zero. Perturb them to exercise the actual
        # Jacobian, inverse and nonzero gradients through hidden conditioners.
        with torch.no_grad():
            for model in (old, new):
                torch.manual_seed(702)
                model.q0.loc.normal_(std=.05)
                for layer in model.flow.layers:
                    layer.conditioner.output.weight.normal_(std=.03)
                    layer.conditioner.output.bias.normal_(std=.03)
            z = torch.randn(16, layout.dim, dtype=dtype)
            xi, ld = new.flow(z, return_logdet=True)
            self.assertGreater(ld.abs().max().item(), .01)
            back, ild = new.flow.inverse(xi, return_logdet=True)
            check("inverse", z, back)
            check("logdet", ld, -ild)
            check("decode", old.decoder(x, xi), new.decoder(x, xi))
            mask = torch.tensor([1., 0., 1.], dtype=dtype)
            check("mask", old.decoder(x, xi, structural_mask={"feature": mask}),
                  new.decoder(x, xi, input_mask=mask))
            check("likelihood", old.log_likelihood(xi), new.log_likelihood(xi))
            assert_close(old.decoder.group_semantics(xi)["active"], new.decoder.events(xi)["active"])
            for prev, now in zip(old.decoder.edge_semantics(xi).values(), new.decoder.edges(xi)):
                assert_close(prev["active"], now)
            active = old.decoder.group_semantics(xi)["active"]
            counts = [s.sum(dim=1) for s in active.split((3, 3, 2), dim=1)]
            check("paths", (counts[0] * counts[1] * counts[2] / 18).to(dtype),
                  new.decoder.paths(xi).to(dtype))
        jac = torch.autograd.functional.jacobian(lambda a: new.flow(a[None, :])[0], z[0])
        check("Jacobian", torch.linalg.slogdet(jac).logabsdet, ld[0])

        opts = [torch.optim.Adam(m.parameters(), lr=.0003) for m in (old, new)]
        for warm in (True, False):
            losses = []
            for model, opt in zip((old, new), opts):
                opt.zero_grad(set_to_none=True)
                torch.manual_seed(703 + warm)
                if warm:
                    draw, logq = model.sample_posterior(32)
                    ll = model.log_likelihood(draw, force_all_on=True)
                    elbo = ll + model.log_prior(draw) - logq
                else:
                    elbo = model.elbo_draws(32)["elbo"]
                losses.append(elbo)
                (-elbo.mean()).backward()
            check("warmup" if warm else "elbo", *losses)
            for a, b in zip(old.parameters(), new.parameters()):
                check("gradient", a.grad, b.grad)
            for model, opt in zip((old, new), opts):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step()
            for a, b in zip(old.parameters(), new.parameters()):
                check("Adam", a, b)
        print(f"CPU {dtype} max |error|", " ".join(f"{k}={v:.3g}" for k, v in errors.items()))
