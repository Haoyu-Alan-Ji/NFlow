"""Small independent normal calculation and the actual 200-input CUDA path."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from Python.bnn.model import Layout, BNN
from experiments.bnn import design
from experiments.bnn.persistent_cp import base as b, training as t
from experiments.bnn.recovery import conditional as cp


def tiny():
    torch.manual_seed(2557)
    x = torch.randn(11, 3, dtype=torch.double)
    y = torch.randn(11, dtype=x.dtype)
    layout = Layout((3, 4, 2, 1), 2, (1,)*3+(2,)*6)
    model = BNN(x, y, layout, gate_type="smooth_step", flow_hidden_units=12)
    z = torch.randn(1, layout.dim, dtype=x.dtype)*.4
    z[:, layout.J:-2] = torch.linspace(.38, .82, layout.G)
    z[:, -2:] = 0
    for _, bias in layout.blocks[:-1]:
        z[:, bias] += .95
    return model, z


def direct(net, z, progress):
    # Probe the original decoder with basis outputs. Derive b without triangular substitution.
    w, bias = net.layout.blocks[-1]
    p = w.stop-w.start+1
    eye = torch.eye(p, dtype=z.dtype)
    basis = z.expand(p, -1).clone()
    basis[:, w], basis[:, bias] = eye[:, :-1], eye[:, -1:]
    h = net.decoder(net.X, basis).T
    a = eye+h.T@h
    b0 = torch.linalg.solve(a, h.T@net.y)
    r = torch.linalg.cholesky(a).T
    u = torch.cat([z[0, w], z[0, bias]])
    trans = (1-progress)*torch.linalg.solve(r, eye)+progress*eye
    val = (1-progress)*b0+trans@u
    mapped = z.clone()
    mapped[0, w], mapped[0, bias] = val[:-1], val[-1:]
    return h, a, b0, mapped, torch.linalg.slogdet(trans).logabsdet


class Transform(unittest.TestCase):
    def test_normal(self):
        net, z = tiny()
        h, a, b0, _, _ = direct(net, z, 0.)
        torch.testing.assert_close(cp.design(net, z)[0], h)
        w, bias = net.layout.blocks[-1]
        draws = z.repeat(20000, 1)
        u = torch.randn(len(draws), len(b0), dtype=z.dtype)
        draws[:, w], draws[:, bias] = u[:, :-1], u[:, -1:]
        mapped, _ = cp.transform(net, draws, z.new_zeros(len(u)), 0.)
        coef = torch.cat([mapped[:, w], mapped[:, bias]], 1)
        cov = torch.linalg.solve(a, torch.eye(len(b0), dtype=z.dtype))
        torch.testing.assert_close(coef.mean(0), b0, rtol=0, atol=.023)
        torch.testing.assert_close(coef.T.cov(), cov, rtol=0, atol=.028)

    def test_objective(self):
        net, z = tiny()
        z.requires_grad_()
        q = -(z*z).sum(1)*.2
        for progress in (0., .38, 1.):
            h, a, b0, target, det = direct(net, z, progress)
            mapped, density = cp.transform(net, z, q, progress)
            torch.testing.assert_close(mapped, target)
            torch.testing.assert_close(density, q-det)
            old, q0 = cp.inverse(net, mapped, density, progress)
            torch.testing.assert_close(old, z)
            torch.testing.assert_close(q0, q)
            jac = torch.autograd.functional.jacobian(lambda v: cp.transform(net, v, q, progress)[0], z)
            torch.testing.assert_close(torch.linalg.slogdet(jac.squeeze()).logabsdet, det)
            ll = net.log_likelihood(mapped)+net.log_prior(mapped)-density
            sq = ((net.y-net.decoder(net.X, target))**2).sum()+target.square().sum()
            ref = -.5*(sq+(net.y.numel()+z.numel())*math.log(2*math.pi))-q+det
            torch.testing.assert_close(ll, ref)
            grad = lambda a: torch.autograd.grad(a, z, retain_graph=True)[0]
            torch.testing.assert_close(grad(ll), grad(ref), atol=1e-11, rtol=1e-10)
            if progress == 1.:
                self.assertIs(mapped, z)
                self.assertIs(density, q)

    def test_layout_and_calibration(self):
        l = b.LAYOUT
        self.assertEqual((l.J, l.G, l.R, l.dim), (4461, 240, 2, 4703))
        self.assertEqual(l.blocks[-1][1], slice(0, 1))
        net, z = tiny()
        mu, sd = net.q0.loc, net.q0.raw_log_scale
        with torch.no_grad():
            mu.normal_(0., .05)
        l = net.layout
        old, scale = mu.clone(), sd.clone()
        t.calibrate(net, dict(ax=-.3, a1=.5, a2=.7, mode="ordinary"))
        torch.testing.assert_close(old[:l.J], mu[:l.J])
        torch.testing.assert_close(old[-2:], mu[-2:])
        torch.testing.assert_close(sd, scale)
        parts = lambda x: net.decoder.by_layer(net.decoder.events(x[None])["margin"])
        for u, v, loc in zip(parts(old), parts(mu), (-.3, .5, .7)):
            torch.testing.assert_close(u-u.mean(), v-v.mean())
            self.assertAlmostEqual(float(v.mean()), loc)
        cp.unit_(net)
        for sl in l.blocks[-1]:
            self.assertTrue((mu[sl] == 0).all() and (sd[sl] == 0).all())
        for mode in b.MODES:
            expected = ([0, 0, .0125, .9875, 1, 1, 1] if mode == "short" else
                        [0]*7 if mode == "full" else [1]*7)
            self.assertEqual([t.clock(mode, s) for s in b.CLOCKS], expected)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b.setup()
        cls.data = design.generate(40881, "sine")

    def make(self, mode, replace=False, fast=True):
        d = self.data
        train = d["train_idx"]
        y = d["y"].copy()
        if replace:
            y[d["test_idx"]] = np.nan
        cfg = b.config(40881, "sine", dict(ax=0., a1=.3, a2=.5, mode=mode), {})
        net, pair, _ = t.build(d["X"][train], y[train], cfg, fast)
        return net, pair, cfg

    def test_replay_vs_reference(self):
        net, p, cfg = self.make("short")
        ref, p2, _ = self.make("short", True, False)
        self.assertEqual(p, p2)
        eps = t.noise(net, 9457, 32)
        state = t.rng(net)
        engines = {cp: t.Gradient(net, cp) for cp in (True, False)}
        for mode in b.MODES:
            for step in b.CLOCKS:
                progress = t.clock(mode, step)
                out = engines[progress < 1.](progress, eps)
                ref.zero_grad(set_to_none=True)
                check = t.gradient(ref, eps, progress)
                torch.testing.assert_close(out, check, rtol=2e-5, atol=2e-4)
                for u, v in zip(net.parameters(), ref.parameters(), strict=True):
                    torch.testing.assert_close(u.grad, v.grad, rtol=3e-4, atol=3e-6)
        self.assertTrue(torch.equal(t.rng(net), state))
        xi, _ = t.sample(net, eps)
        w, bias = net.layout.blocks[-1]
        predicted = (cp.design(net, xi) @ torch.cat([xi[:, w], xi[:, bias]], 1)[:, :, None]).squeeze(-1)
        torch.testing.assert_close(predicted, ref.decoder(ref.X, xi), atol=2e-6, rtol=1e-5)
        for k, v in ref.decoder.events(xi).items():
            torch.testing.assert_close(net.decoder.events(xi)[k], v)

    def test_training_and_reload(self):
        b.DATA.mkdir(parents=True, exist_ok=True)
        common, reset = set(), set()
        with TemporaryDirectory(dir=b.DATA) as tmp:
            for mode in b.MODES:
                net, pair, cfg = self.make(mode)
                common.add((pair["raw_hash"], pair["order_hash"], pair["rng_hash"]))
                if mode != "ordinary":
                    reset.add(pair["init_hash"])
                if mode not in ("short", "full"):
                    continue
                path = Path(tmp)/(mode+".pt")
                trace, checks, _ = t.train(net, cfg, path)
                t.validate(trace, checks, mode)
                final = t.readout(net, cfg, 1000)
                fresh, pair2, _ = self.make(mode, True)
                self.assertEqual(pair, pair2)
                step, _, _, _ = t.restore(path, fresh, cfg)
                self.assertEqual(step, 1000)
                again = t.readout(fresh, cfg, step)
                for name, value in final.items():
                    np.testing.assert_array_equal(value, again[name])
                self.assertEqual(final["xi"].shape, (500, 4703))
                self.assertTrue(((final["correction"] > 0) == (mode == "full")).all())
                pred = lambda n, a: n.decoder(n.X[:32], torch.as_tensor(a["xi"], device=n.X.device))
                self.assertTrue(torch.equal(pred(net, final), pred(fresh, again)))
                if mode == "short":
                    path2 = Path(tmp)/"resume.pt"
                    fresh, _, _ = self.make(mode, True)
                    t.train(fresh, cfg, path2, interrupt_at=119)
                    fresh, _, _ = self.make(mode, True)
                    resumed, checks2, _ = t.train(fresh, cfg, path2)
                    np.testing.assert_array_equal(trace, resumed)
                    np.testing.assert_array_equal(checks, checks2)
                    np.testing.assert_array_equal(final["xi"], t.readout(fresh, cfg, 1000)["xi"])
        self.assertEqual(len(common), 1)
        self.assertEqual(len(reset), 1)
