"""Actual output slices, changes of variables, and conditional Gaussian checks."""
from copy import deepcopy
import unittest

import torch

from Python.bnn.model import BNN, Layout
from experiments.bnn.hidden_layers import engine
from experiments.bnn.recovery import conditional as cp
from experiments.bnn.small_n import design, engine as small


def fixture():
    gen = torch.Generator().manual_seed(152)
    x = torch.randn(7, 2, generator=gen, dtype=torch.float64)
    y = torch.randn(7, generator=gen, dtype=x.dtype)
    layout = Layout((2, 3, 2, 1), 2, (1,)*2 + (2,)*5)
    model = BNN(x, y, layout, sigma2=1.3, gate_type="smooth_step", flow_hidden_units=12)
    xi = torch.randn(4, layout.dim, generator=gen, dtype=x.dtype)
    # Vary the gates inside the transition region and exercise nonzero hidden
    # responses. A binary mask or a second gate application would change H.
    xi[:, layout.J:-2] = .4 + .2*torch.rand(4, 7, generator=gen, dtype=x.dtype)
    xi[:, -2:] = 0.
    for _, bias in layout.blocks[:-1]:
        xi[:, bias] += 1.5
    return model, xi


def output(model, xi):
    return torch.cat([xi[:, sl] for sl in model.layout.blocks[-1]], dim=1)


def normal(x):
    return -.5*(x.square() + x.new_tensor(2*torch.pi).log()).sum(-1)


def marginal(model, xi):
    h = cp.design(model, xi)
    eye = torch.eye(len(model.y), dtype=xi.dtype)
    cov = model.sigma2*eye + h @ h.mT
    dist = torch.distributions.MultivariateNormal(torch.zeros_like(model.y), covariance_matrix=cov)
    return dist.log_prob(model.y)


class ConditionalOutput(unittest.TestCase):
    def test_unit_only_output_and_independence(self):
        data = design.generate("A2", "linear", 812)
        cfg = small.settings("A2", "linear", 812, dict(device="cpu"))
        x, y = [data[key][data["train"]] for key in ("X", "y")]
        base = small.start_model(x, y, cfg)
        unit = cp.unit_(deepcopy(base))
        guided = cp.unit_(deepcopy(base))
        out = torch.zeros(base.layout.dim, dtype=torch.bool)
        for sl in base.layout.blocks[-1]:
            out[sl] = True
        self.assertEqual(int(out.sum()), 21)
        self.assertTrue(out[0] and not out[-1])
        for a, b in zip(unit.state_dict().values(), guided.state_dict().values()):
            self.assertTrue(torch.equal(a, b))
        for v, initial in zip(unit.q0.parameters(), base.q0.parameters()):
            self.assertTrue(torch.equal(v[~out], initial[~out]))
            self.assertTrue(torch.equal(v[out], torch.zeros_like(v[out])))
        eps = torch.randn(5, unit.layout.dim, generator=torch.Generator().manual_seed(18))
        z = unit.q0.loc + unit.q0.raw_log_scale.exp()*eps
        xi, logq = engine.sample(unit, eps)
        self.assertTrue(torch.equal(xi, z))
        self.assertTrue(torch.equal(logq, unit.q0.log_prob(z)))
        # In the initial identity flow, each output equals its own independent
        # base normal even when every non-output coordinate is perturbed.
        eps[:, ~out] += 2.
        self.assertTrue(torch.equal(engine.sample(unit, eps)[0][:, out], xi[:, out]))
        self.assertTrue(torch.equal(xi[:, out], eps[:, out]))

    def test_clock_design_inverse_and_exit(self):
        self.assertEqual([cp.progress(s) for s in (0, 1, 40, 41, 80, 119, 120, 121, 1000)],
                         [0., 0., 0., 1/80, .5, 79/80, 1., 1., 1.])
        model, xi = fixture()
        h = cp.design(model, xi)
        self.assertEqual(h.shape, (4, 7, 3))
        self.assertTrue(torch.equal(h[:, :, -1], torch.ones_like(h[:, :, -1])))
        q = normal(xi) + .254
        hidden = torch.ones(model.layout.dim, dtype=torch.bool)
        for sl in model.layout.blocks[-1]:
            hidden[sl] = False
        for t in (0., .7, 1.):
            z, qz = cp.transform(model, xi, q, t)
            f = model.decoder(model.X, z)
            torch.testing.assert_close(f, (h @ output(model, z).unsqueeze(-1)).squeeze(-1))
            self.assertTrue(torch.equal(z[:, hidden], xi[:, hidden]))
            self.assertTrue(torch.equal(cp.design(model, z), h))
            orig, q0 = cp.inverse(model, z, qz, t)
            torch.testing.assert_close(orig, xi, atol=2e-14, rtol=2e-14)
            torch.testing.assert_close(q0, q, atol=2e-14, rtol=2e-14)
            dynamic = cp.transform(model, xi, q, torch.tensor(t, dtype=xi.dtype))
            for actual, ref in zip(dynamic, (z, qz)):
                torch.testing.assert_close(actual, ref, atol=0., rtol=0.)
        def read(a, density):
            prior = model.log_prior(a)
            return (a, model.decoder(model.X, a), prior, density,
                    model.log_likelihood(a) + prior - density)
        for x, y in zip(read(z, qz), read(xi, q)):
            self.assertTrue(torch.equal(x, y))

    def test_density_jacobian_and_gradient(self):
        model, xi = fixture()
        a = xi[:1].clone().requires_grad_(True)
        q = a.new_tensor([3.])
        for t in (0., .43):
            def direct(v):
                return cp.transform(model, v, q, t)[0]
            jac = torch.autograd.functional.jacobian(direct, a).reshape(a.numel(), a.numel())
            sign, ld = torch.linalg.slogdet(jac)
            self.assertEqual(float(sign), 1.)
            _, actual = cp.transform(model, a, q, t)
            torch.testing.assert_close(q-actual, ld[None], atol=1e-12, rtol=1e-12)
            self.assertTrue(torch.autograd.gradcheck(
                lambda v: cp.transform(model, v, q, t), (a,)))

    def test_collapsed_loglikelihood_and_backprop(self):
        model, xi = fixture()
        xi.requires_grad_()
        q = normal(xi)
        w, qw = cp.transform(model, xi, q, 0.)
        left = model.log_likelihood(w) + normal(output(model, w)) + (q-qw)
        right = marginal(model, xi) + normal(output(model, xi))
        torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-12)
        g = torch.autograd.grad(left.sum(), xi)[0]
        ref = torch.autograd.grad(right.sum(), xi)[0]
        self.assertGreater(float(ref[:, model.layout.J:].abs().max()), .01)
        torch.testing.assert_close(g, ref, atol=5e-12, rtol=5e-12)

    def test_fixed_representation_conditional_moments(self):
        model, xi = fixture()
        h = cp.design(model, xi[:1])[0]
        # Independent observation-space reference.
        a = h @ h.T + torch.eye(len(h), dtype=h.dtype)*model.sigma2
        mean = h.T @ torch.linalg.solve(a, model.y)
        cov = torch.eye(h.size(1), dtype=h.dtype) - h.T @ torch.linalg.solve(a, h)
        samples = 65536
        batch = xi[:1].expand(samples, -1).clone()
        u = torch.randn(samples, 3, generator=torch.Generator().manual_seed(9921), dtype=h.dtype)
        w, b = model.layout.blocks[-1]
        batch[:, w], batch[:, b] = u[:, :-1], u[:, -1:]
        z, _ = cp.transform(model, batch, u.new_zeros(samples), 0.)
        draws = output(model, z)
        sd = cov.diagonal().sqrt()
        cov_se = ((cov.diagonal().outer(cov.diagonal()) + cov.square()) / (samples-1)).sqrt()
        self.assertTrue(((draws.mean(0)-mean).abs() < 5*sd/samples**.5).all())
        self.assertTrue(((draws.T.cov()-cov).abs() < 5*cov_se).all())

    def test_training_only_and_full_row_count(self):
        data = design.generate("A2", "sin_product", 812)
        cfg = small.settings("A2", "sin_product", 812, dict(device="cpu"))
        extended = engine.starts.extend(data, 812)
        def train(d):
            rows = d["train"]
            model = cp.unit_(small.start_model(d["X"][rows], d["y"][rows], cfg))
            optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
            draws = torch.Generator().manual_seed(1234)
            history = []
            for step in (1, 2, 3):
                eps = torch.randn(4, model.layout.dim, generator=draws)
                xi, q = engine.sample(model, eps)
                w, qw = cp.transform(model, xi, q, cp.progress(step))
                self.assertEqual(w.dtype, model.X.dtype)
                objective = (model.log_likelihood(w)+model.log_prior(w)-qw).mean()
                optimizer.zero_grad(set_to_none=True)
                (-objective).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                history.append((w.detach(), objective.item()))
            return history
        first = train(extended)
        other = deepcopy(extended)
        other["y"][other["test"]] = 1.e6
        other["signal"][:] = -1.e6
        for (w, elbo), (alt, other_elbo) in zip(first, train(other)):
            self.assertTrue(torch.equal(w, alt))
            self.assertEqual(elbo, other_elbo)
        other["y"][other["train"][100:]] += 2.
        self.assertFalse(torch.equal(first[0][0], train(other)[0][0]))
