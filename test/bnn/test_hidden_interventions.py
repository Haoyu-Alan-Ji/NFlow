"""Paired synthetic tests for the hidden-layer interventions, without formal fits."""
import unittest
from unittest.mock import patch

import torch
from torch.testing import assert_close

from Python.bnn.model import Layout
from Python.bnn.train import initialize
from experiments.bnn.hidden_layers import interventions as iv


def sample(model, eps):
    q = model.q0
    z = q.loc + q.raw_log_scale.clamp(-5., 2.).exp() * eps
    xi, ld = model.flow(z, return_logdet=True)
    return xi, q.log_prob(z)-ld


class HiddenInterventions(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(126)
        x, y = torch.randn(7, 3, dtype=torch.double), torch.randn(7, dtype=torch.double)
        layout = Layout((3, 4, 2, 1), R=2, r=(1,)*3+(2,)*6)
        m = initialize(x, y, layout, 123, gate_type="smooth_step", flow_hidden_units=8)
        with torch.no_grad():
            # Nonidentity IAF and nonzero biases exercise both reference paths.
            for layer in m.flow.layers:
                layer.conditioner.output.weight.normal_(0, .05)
                layer.conditioner.output.bias.normal_(0, .04)
        self.m = m
        self.eps = torch.randn(32, layout.dim, dtype=x.dtype)

    def test_open_only_prescribed_hidden_groups(self):
        m = self.m
        xi, q = sample(m, self.eps)
        natural = m.decoder.events(xi)
        pred = iv.forward(m, m.X, xi, natural["gate"])
        assert_close(pred, m.decoder(m.X, xi), rtol=0, atol=0)
        for name, forced in [("Open1", slice(3, 7)), ("Open2", slice(7, 9)), ("Open12", slice(3, 9))]:
            with self.subTest(name=name):
                x, logq, g, a, c = iv.Intervention(m, name, 456).apply(m, self.eps, xi, q)
                self.assertIs(x, xi)
                self.assertIs(logq, q)
                assert_close(c, torch.ones_like(c))
                for key, actual in [("gate", g), ("active", a)]:
                    target = natural[key].clone()
                    target[:, forced] = 1
                    assert_close(actual, target, rtol=0, atol=0)
                # Exercise both the input contribution and its derivative.
                grad = torch.autograd.grad(g.sum(), xi, retain_graph=True)[0]
                dv = grad[:, m.layout.J:m.layout.J+m.layout.G]
                self.assertGreater(dv[:, :3].abs().sum(), 0)
                self.assertEqual(dv[:, forced].abs().sum(), 0)
                masked = xi.detach().clone()
                masked[:, m.layout.J+forced.start:m.layout.J+forced.stop] = 100
                assert_close(iv.forward(m, m.X, x, g), m.decoder(m.X, masked), rtol=0, atol=0)

    def test_hold_uses_fresh_paired_draws_and_frozen_full_flow(self):
        m = self.m
        hold = iv.Intervention(m, "Hold40", 456)
        old = hold.reference_model
        self.assertTrue(all(not p.requires_grad for p in old.parameters()))
        first = sample(m, self.eps)
        g0 = hold.apply(m, self.eps, *first)[2]
        assert_close(g0, m.decoder.events(first[0])["gate"], rtol=0, atol=0)
        eps2 = torch.randn_like(self.eps)
        expected = m.decoder.events(sample(m, eps2)[0].detach())
        with torch.no_grad():
            m.q0.loc[m.layout.J:m.layout.J+m.layout.G].add_(1.4)
            m.flow.layers[-1].conditioner.output.bias.add_(.25)
        xi, q = sample(m, eps2)
        x, logq, gate, active, _ = hold.apply(m, eps2, xi, q)
        self.assertIs(x, xi)
        self.assertIs(logq, q)
        natural = m.decoder.events(xi)
        self.assertFalse(torch.equal(g0[:, 3:], gate[:, 3:]))
        self.assertFalse(torch.equal(gate[:, 3:], natural["gate"][:, 3:]))
        for key, actual in [("gate", gate), ("active", active)]:
            assert_close(actual[:, :3], natural[key][:, :3])
            assert_close(actual[:, 3:], expected[key][:, 3:])
        grad = torch.autograd.grad(gate.sum(), xi, retain_graph=True)[0]
        self.assertEqual(grad[:, m.layout.J+3:-2].abs().sum(), 0)
        self.assertGreater(grad[:, m.layout.J:m.layout.J+3].abs().sum(), 0)
        iv.forward(m, m.X, x, gate).sum().backward()
        self.assertTrue(all(p.grad is None for p in old.parameters()))

    def test_cap_identity_then_inverse_and_density(self):
        m = self.m
        rng = torch.get_rng_state()
        cap = iv.Intervention(m, "Cap40", 456)
        assert_close(torch.get_rng_state(), rng)
        self.assertFalse(cap.anchor.requires_grad)
        self.assertEqual(cap.reference.shape, (128, m.layout.dim))
        xi, q = sample(m, self.eps)
        x0, q0, _, _, c0 = cap.apply(m, self.eps, xi, q)
        for actual, target in [(c0, torch.ones_like(c0)), (x0, xi), (q0, q)]:
            assert_close(actual, target, rtol=0, atol=0)
        a = torch.autograd.grad(x0.sum()+q0.sum(), m.q0.raw_log_scale, retain_graph=True)[0]
        b = torch.autograd.grad(xi.sum()+q.sum(), m.q0.raw_log_scale)[0]
        assert_close(a, b)
        with torch.no_grad():
            for w in cap.weights:
                m.q0.raw_log_scale[w].add_(.7)
        xi, q = sample(m, self.eps)
        x, qt, gate, active, c = cap.apply(m, self.eps, xi, q)
        self.assertTrue(((c > 0) & (c < 1)).all())
        natural = m.decoder.events(xi)
        assert_close(gate, natural["gate"])
        assert_close(active, natural["active"])
        ref = iv.latent(m, cap.reference)
        restored = x.clone()
        expected_ld = 0
        for l, w in enumerate(cap.weights):
            sd = ref[:, w].var(0, correction=0).mean().sqrt()
            assert_close(c[l]*sd, cap.anchor[l])
            center = ref[:, w].mean(0)
            restored[:, w] = center + (x[:, w]-center)/c[l]
            expected_ld += (w.stop-w.start)*c[l].log()
        assert_close(restored, xi)
        assert_close(qt, q-expected_ld)
        # The reference stats are external to each draw, so d x' / d x is diagonal.
        def transform(v):
            return cap.apply(m, None, v[None], v.new_zeros(1))[0][0]
        jac = torch.autograd.functional.jacobian(transform, xi[0].detach())
        assert_close(jac, jac.diag().diag())
        assert_close(torch.logdet(jac), expected_ld)

    def test_cap_gradient_through_reference_means_and_scales(self):
        m = self.m
        cap = iv.Intervention(m, "Cap40", 456)
        with torch.no_grad():
            for w in cap.weights:
                m.q0.raw_log_scale[w].add_(.9)

        def objective():
            x, logq, g, _, _ = cap.apply(m, self.eps, *sample(m, self.eps))
            p = iv.forward(m, m.X, x, g)
            return (-.5*(p-m.y).square().sum(1)+m.log_prior(x)-logq).mean()

        params = (m.q0.loc, m.q0.raw_log_scale, m.flow.layers[-1].conditioner.output.bias)
        gradients = torch.autograd.grad(objective(), params)
        with torch.no_grad():
            for param, gradient in zip(params, gradients):
                original = param.clone()
                direction = torch.randn_like(param)
                h = 1.e-6
                param.copy_(original+h*direction)
                plus = objective()
                param.copy_(original-h*direction)
                minus = objective()
                param.copy_(original)
                assert_close(gradient @ direction, (plus-minus)/(2*h), rtol=2e-6, atol=2e-7)

    def test_cap_invalid_reference_is_reported(self):
        for v in (0., float("nan")):
            bad = self.m.X.new_full((128, self.m.layout.dim), v)
            with patch.object(iv, "latent", return_value=bad), self.assertRaises(FloatingPointError):
                iv.Intervention(self.m, "Cap40", 456)
