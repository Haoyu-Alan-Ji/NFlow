import copy
import math
import unittest

import numpy as np
import torch

from Python.bnn.flow import StackedIAF
from experiments.bnn.hidden_layers import engine as h
from experiments.bnn.poly_input import model, training, packed
from experiments.bnn.poly_transfer import basis
from experiments.bnn.component_transfer import network


def inputs():
    rng = np.random.default_rng(8003)
    x = rng.uniform(-2.5, 2.5, (31, 20)).astype(np.float32)
    y = rng.normal(0, 1, len(x)).astype(np.float32)
    terms = np.array([[0, 2, -1, 0], [1, 2, 4, 1], [1, 1, 4, 2], [5, 2, -1, 0]])
    teacher = basis.Teacher(terms, .75, np.array([1., -.45, .03, 0.]))
    return x, y, teacher


class PolynomialInput(unittest.TestCase):
    def test_columns_and_constant(self):
        x, y, t = inputs()
        g = model.features(t, x)
        self.assertEqual(g.shape, (len(x), 2))
        np.testing.assert_allclose(g.sum(1)+t.intercept, t(x), atol=1e-13)
        np.testing.assert_allclose(model.features(t, torch.tensor(x)), g, atol=1e-13)
        for u in [basis.Teacher(t.terms, 8., np.zeros(4)),
                  basis.Teacher(t.terms[:0], -1., np.zeros(0))]:
            blank = model.features(u, x)
            self.assertEqual(blank.shape, (len(x), 0))
            net = model.initialize(x, y, 11, 20, blank, device="cpu")
            plain = network.m50(x, y, 11, 20, "cpu")
            for p, q in zip(net.parameters(), plain.parameters()):
                self.assertTrue(torch.equal(p, q))

    def test_m50_shared_draws_and_forward(self):
        x, y, t = inputs()
        for width in (20, 64):
            orig = network.m50(x, y, 7, width, "cpu")
            net = model.initialize(x, y, 7, width, model.features(t, x), t.beta@t.beta, "cpu")
            strip = lambda a: torch.cat((a[..., :orig.layout.J], a[..., net.layout.J:]), dim=-1)
            for a, b in zip(net.q0.parameters(), orig.q0.parameters()):
                self.assertTrue(torch.equal(strip(a), b))
            for mode in (True, False):
                torch.manual_seed(19)
                e = training.base_noise(net, 7, mode)[0](9)
                torch.manual_seed(19)
                self.assertTrue(torch.equal(strip(e), training.base_noise(orig, 7, mode)[0](9)))
            xi, _ = h.sample(net, e)
            old = strip(xi)
            for k, v in orig.decoder.events(old).items():
                self.assertTrue(torch.equal(net.decoder.events(xi)[k], v))
            full, hidden = net.decoder(net.X, xi, net.g, both=True)
            direct = xi[:, net.layout.J-2:net.layout.J] @ net.g.T
            torch.testing.assert_close(full-hidden, direct)
            pred = net.decoder(net.X, xi, torch.zeros_like(net.g))
            torch.testing.assert_close(pred, orig.decoder(orig.X, old), rtol=0, atol=0)
            # All random coordinates are Gaussian slabs or the existing V and tau.
            self.assertEqual(net.layout.dim-orig.layout.dim, (2*width+1)*2)
            self.assertEqual(net.flow.role_indices["U"], tuple(range(net.layout.J)))

    def test_single_objective_and_updates(self):
        x, y, t = inputs()
        g = model.features(t, x)
        run = training.Run(x, y, 811, 20, g, t.beta@t.beta, "cpu")
        n = run.net
        self.assertFalse(n.g.requires_grad)
        self.assertTrue(all(p.requires_grad for p in n.parameters()))
        noise = run.draw(32)
        xi, q = h.sample(n, noise)
        sd = n.q0.raw_log_scale.exp()
        lp = -.5*(xi**2+math.log(2*math.pi)).sum(1)
        qref = -.5*(noise**2+2*sd.log()+math.log(2*math.pi)).sum(1)
        ll = -.5*((n.decoder(n.X, xi, n.g)-n.y)**2 + math.log(2*math.pi)).sum(1)
        torch.testing.assert_close(n.log_prior(xi), lp)
        torch.testing.assert_close(q, qref)
        torch.testing.assert_close(n.log_likelihood(xi), ll)
        idx = n.layout.auxiliary
        chunks = (40, 40, 2)
        # Isolate the data term before checking the complete clipped ELBO update.
        for grad in torch.autograd.grad(ll.mean(), tuple(n.q0.parameters())):
            for part in grad[idx].split(chunks):
                self.assertGreater(float(part.abs().max()), 0.)
        start = n.q0.loc.detach().clone()
        line = run.gradient(noise)
        torch.testing.assert_close(line[0], (ll+lp-qref).mean())
        run.opt.step()
        for part in (n.q0.loc-start)[idx].split(chunks):
            self.assertGreater(float(part.abs().max()), 0.)
        self.assertEqual(len(run.opt.state), len(list(n.parameters())))
        np.testing.assert_allclose(n.g, g, atol=1e-6)

    def test_packed_iaf_matches_dense(self):
        # Random nonzero output maps test the masks and determinants beyond identity.
        torch.manual_seed(34)
        spec = model.layout(20, 3)
        old = StackedIAF(spec.dim, spec.roles()).double()
        for layer in old.layers:
            with torch.no_grad():
                layer.conditioner.output.weight.normal_(0, .015)
        new = packed.pack(copy.deepcopy(old))
        z = torch.randn(4, spec.dim, dtype=torch.double, requires_grad=True)
        a, b = old(z, True)
        c, d = new(z, True)
        torch.testing.assert_close(c, a, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(d, b, rtol=1e-11, atol=1e-11)
        (a.square().mean()+b.sum()).backward()
        grad = z.grad.clone()
        z.grad = None
        (c.square().mean()+d.sum()).backward()
        torch.testing.assert_close(grad, z.grad, rtol=1e-10, atol=1e-11)
        for x, y in zip(old.layers, new.layers):
            for u, v in [(x.conditioner.hidden[0], y.conditioner.hidden[0]),
                         (x.conditioner.output, y.conditioner.output)]:
                torch.testing.assert_close(u.bias.grad, v.bias.grad)
                start = 0
                for tile, length in zip(v.tiles, v.spans):
                    p, q = tile.weight.shape
                    if v.output:
                        grad = torch.stack(u.weight.grad.chunk(2), 1)[start:start+length, :, :q]
                    else:
                        grad = u.weight.grad[-p:, start:start+length]
                    torch.testing.assert_close(grad.reshape(p, q), tile.weight.grad,
                                               rtol=1e-10, atol=1e-11)
                    start += length
