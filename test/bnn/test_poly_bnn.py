"""Full-layout BNN transfer checks and small independent conditional calculations."""
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch

from experiments.bnn.hidden_layers import engine as h
from experiments.bnn.poly_transfer import guided, starts, training
from experiments.bnn.poly_transfer.basis import Teacher
from experiments.bnn.recovery import conditional
from experiments.bnn.small_n import design
from test.bnn.test_recovery_conditional import fixture, output


def rows(data):
    return tuple(data[k][data["train"]] for k in ("X", "y"))


def teacher():
    return Teacher(np.array([[0, 1, -1, 0], [2, 1, 4, 1], [3, 2, -1, 0]]),
                   .17, np.array([.41, -.52, .23]))


class Initialization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = design.generate("A2", "product", 812)
        cls.start = starts.prepare(*rows(cls.data), 812, teacher(), ablate=True, device="cpu")

    def test_greedy_gain_and_route(self):
        s = self.start
        model = starts.m50(*rows(self.data), 812, "cpu")
        loc, k = s["B1"], s["nodes"]
        self.assertTrue(0 < k <= 16)
        (w1, b1), (w2, b2), (w3, b3) = model.layout.blocks
        self.assertEqual(b3.start, 0)
        self.assertEqual(w3.stop, model.layout.J)
        np.testing.assert_allclose(loc[w1].reshape(20, 20)[:k], 1.5*s["direction"], atol=2e-7)
        np.testing.assert_allclose(loc[b1][:k], -1.125*s["knot"], atol=3e-7)
        np.testing.assert_array_equal(loc[w2].reshape(20, 20)[:k], 2.*np.eye(20)[:k])
        np.testing.assert_array_equal(loc[b2][:k], 0.)
        for w,b in ((w1,b1), (w2,b2)):
            np.testing.assert_array_equal(loc[w][20*k:], s["B0"][w][20*k:])
            np.testing.assert_array_equal(loc[b][k:], s["B0"][b][k:])
        xx, yy = starts.auxiliary(teacher(), starts.OMP_ROWS, starts.streams(812)["structure"])
        cols = np.maximum(xx@s["direction"].T-s["knot"], 0.)
        a = np.column_stack([np.ones(len(xx)), cols])
        sol, _, rank, _ = np.linalg.lstsq(a, yy, rcond=None)
        self.assertEqual(rank, k+1)
        self.assertAlmostEqual(yy.var()-np.mean((yy-a@sol)**2), s["gain"].sum(), places=10)
        self.assertTrue((s["gain"] > 0).all())
        self.assertTrue(np.isfinite(loc).all())
        self.assertLess(s["B1_mse"], s["B0_mse"])

    def test_only_slab_means_and_function_objective(self):
        s = self.start
        ref = starts.m50(*rows(self.data), 812, "cpu")
        q = ref.q0
        j = ref.layout.J
        self.assertEqual(len(set(starts.streams(812).values())), 8)
        for method, source in (("B2", "B0"), ("B3", "B1")):
            loc = s[method]
            x, y = starts.auxiliary(teacher(), starts.BATCH, starts.streams(812)["batches"])
            noise = starts._fixed_bases(ref, starts.streams(812)["bases"])
            draws = ref.decoder(torch.tensor(x), noise+torch.tensor(s[source])).detach()
            loss = (draws.mean(0)-torch.tensor(y, dtype=draws.dtype)).square().mean()
            self.assertAlmostEqual(loss.item(), s[method+"_loss"][0], places=6)
            self.assertEqual(len(s[method+"_loss"]), 100)
            self.assertGreater(s[method+"_draw_mse"], s[method+"_mse"])
            self.assertAlmostEqual(s[method+"_mse"],
                                   np.mean((s[method+"_pred"]-s["check_y"])**2))
            fitted, opt = training.initialize(*rows(self.data), 812, loc, "natural", "cpu")
            self.assertFalse(opt.state)
            self.assertFalse(np.array_equal(loc[:j], s[source][:j]))
            np.testing.assert_array_equal(loc[j:], h.as_array(q.loc)[j:])
            np.testing.assert_array_equal(loc, h.as_array(fitted.q0.loc))
            for name, initial in ref.state_dict().items():
                if name != "q0.loc":
                    self.assertTrue(torch.equal(initial, fitted.state_dict()[name]), name)
        with self.assertRaises(ValueError):
            illegal = s["B3"].copy()
            illegal[-1] += .5
            training.initialize(*rows(self.data), 812, illegal, "natural", "cpu")

    def test_removed_teacher_and_modified_truth(self):
        # Exercise the actual fit boundary through the first natural updates.
        # A device-independent short run reuses initialize, _Capture and _measure.
        s = self.start

        def advance(d, loc):
            m, opt = training.initialize(*rows(d), 812, loc, "natural", "cpu")
            task = training._Capture(m, "natural")
            torch.manual_seed(300812)
            stats = []
            for i in range(1, 4):
                stats.append(task(i))
                opt.step()
            eps = h.source_noise(m, 500, m.layout.dim, h.generator(m, 400812))
            values = h.sample(m, eps)[0]
            return torch.stack(stats), m.decoder(m.X, values).mean(0), values

        other = deepcopy(self.data)
        other["y"][other["test"]] = 1.e6
        other["signal"][:] *= -10.
        other["groups"][:] = 0
        other["active"][:] = 0
        expected = advance(self.data, s["B3"])
        with patch.object(Teacher, "__call__", side_effect=AssertionError("Teacher leakage")):
            changed = advance(other, s["B3"].copy())
        for a, b in zip(expected, changed):
            self.assertTrue(torch.equal(a, b))

    def test_constant_and_shared_cp_hidden_state(self):
        x, y = rows(self.data)
        null = Teacher(np.empty((0, 4), int), -.12, np.empty(0))
        s = starts.prepare(x, y, 812, null, ablate=True, device="cpu")
        self.assertTrue(s["fallback"])
        for k in ("B1", "B2", "B3"):
            np.testing.assert_array_equal(s[k], s["B0"])
        loc = self.start["B3"]
        cp, _ = training.initialize(x, y, 812, loc, "cp", "cpu")
        for mode in ("train", "function"):
            paired, opt = training.initialize(x, y, 812, loc, mode, "cpu")
            self.assertFalse(opt.state)
            for name, state in cp.state_dict().items():
                self.assertTrue(torch.equal(state, paired.state_dict()[name]))
        output_idx = np.zeros(len(loc), bool)
        for sl in cp.layout.blocks[-1]:
            output_idx[sl] = True
        self.assertEqual(output_idx.sum(), 21)
        self.assertTrue(output_idx[0])
        np.testing.assert_array_equal(h.as_array(cp.q0.loc)[~output_idx], loc[~output_idx])
        for p in cp.q0.parameters():
            np.testing.assert_array_equal(h.as_array(p)[output_idx], 0.)


class Guidance(unittest.TestCase):
    def test_both_clocks_and_distinct_streams(self):
        steps = (0, 1, 20, 21, 39, 40, 41, 80, 119, 120, 1000)
        for mode in ("train", "function"):
            t, lam = zip(*(guided.schedule(mode, s) for s in steps))
            self.assertEqual(t, (0.,)*6+(1/80, .5, 79/80, 1., 1.))
            self.assertEqual(lam, (1., 1., 1., .95, .05)+(0.,)*6)
        for step in steps:
            self.assertEqual(guided.schedule("natural", step), (1., 0.))
            self.assertEqual(guided.schedule("cp", step), (conditional.progress(step), 0.))
        x, y = rows(design.generate("A2", "square", 811))
        m = starts.m50(x, y, 811, "cpu")
        state = torch.get_rng_state()
        batches, check = guided.labels(m, teacher(), "function", 811)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(len(batches), 39)
        xs = torch.cat([batch[0] for batch in batches+[check]])
        self.assertEqual(xs.shape, (40*256, 20))
        self.assertEqual(len(np.unique(xs.numpy(), axis=0)), len(xs))
        np.testing.assert_allclose(teacher()(check[0].numpy()), check[1].numpy(), rtol=1.e-6)

    def test_weighted_solve_gate_count_density_and_gradients(self):
        model, xi = fixture()
        z = xi[:1].clone().requires_grad_(True)
        q = torch.tensor([.23], dtype=z.dtype)
        xx = model.X[:4].flip(0)*.6
        for x in (None, xx):
            g = .31 + 1.2*(model.X if x is None else x)[:, 0]
            t, lam = .32, .58
            with patch.object(model.decoder, "events", wraps=model.decoder.events) as f:
                value, density, ll = guided.terms(model, z, q, t, lam, (x,g))
                self.assertEqual(f.call_count, 1)
            # Reference via independent natural forward evaluations of each
            # output basis coordinate, accounting for the intercept at index 0.
            def design_at(data):
                k = model.layout.widths[-2]+1
                zz = z.expand(k, -1).clone()
                w,b = model.layout.blocks[-1]
                zz[:,w], zz[:,b] = torch.eye(k)[:,:-1], torch.eye(k)[:,-1:]
                return model.decoder(data, zz).T
            a = design_at(model.X)
            pred = model.decoder(model.X, value)
            if x is None:
                y = (1-lam)*model.y + lam*g
                gram, rhs = a.T@a, a.T@y
                loss = (pred-y).square().sum(1)
                diff = ((1-lam)*(pred-model.y)**2 + lam*(pred-g)**2).sum(1)-loss
                torch.testing.assert_close(diff, (lam*(1-lam)*(model.y-g).square().sum())[None])
            else:
                b = design_at(x)
                r = lam*len(model.y)/len(x)
                gram = (1-lam)*a.T@a + r*b.T@b
                rhs = (1-lam)*a.T@model.y + r*b.T@g
                loss = ((1-lam)*(pred-model.y).square().sum(1) +
                        r*(model.decoder(x,value)-g).square().sum(1))
            eye = torch.eye(a.shape[1], dtype=z.dtype)
            prec = eye + gram/model.sigma2
            center = torch.linalg.solve(prec, rhs/model.sigma2)
            upper = torch.linalg.cholesky(prec, upper=True)
            mat = (1-t)*torch.linalg.solve_triangular(upper,eye,upper=True)+t*eye
            ref = (1-t)*center + output(model,z)@mat.T
            torch.testing.assert_close(output(model,value), ref, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(density, q-torch.linalg.slogdet(mat)[1])
            torch.testing.assert_close(ll, -.5*loss/model.sigma2)
            def objective(v):
                u, logq, score = guided.terms(model, v, q, t, lam, (x,g))
                return score+model.log_prior(u)-logq
            self.assertTrue(torch.autograd.gradcheck(objective, (z,)))

    def test_original_cp_and_natural_limit(self):
        model, xi = fixture()
        xi.requires_grad_()
        q = -.5*xi.square().sum(1)
        for t in (0., .5, 1.):
            v, density, ll = guided.terms(model, xi, q, t, 0., (None, 1.e7*model.y))
            original, logq = conditional.transform(model, xi, q, t)
            self.assertTrue(torch.equal(original, v))
            self.assertTrue(torch.equal(logq, density))
            score = ll + model.log_prior(v) - density
            expected = model.log_likelihood(original)+model.log_prior(original)-logq
            self.assertTrue(torch.equal(score, expected))
            grad = torch.autograd.grad(score.sum(), xi, retain_graph=True)[0]
            ref = torch.autograd.grad(expected.sum(), xi, retain_graph=True)[0]
            self.assertTrue(torch.equal(grad, ref))
            if t == 1.:
                self.assertTrue(torch.equal(xi, v))
                self.assertTrue(torch.equal(model.decoder(model.X, xi), model.decoder(model.X, v)))


if __name__ == "__main__":
    unittest.main()
