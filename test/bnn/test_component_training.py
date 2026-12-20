"""Run CPU unit tests normally. --historical checks full, local CUDA archives."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.bnn.component_transfer import network as n, training as t
from experiments.bnn.hidden_layers import engine as h
from experiments.bnn.poly_transfer import basis, common, design, formal, starts


def xy(data):
    return tuple(data[k][data["train"]] for k in ("X", "y"))


class Network(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.data = design.generate("square", 811, 100)
        cls.x, cls.y = xy(cls.data)

    def test_original_start_and_wider_layout(self):
        original = starts.m50(self.x, self.y, 811, "cpu")
        for width, dim in ((20, 923), (64, 5719)):
            m = n.m50(self.x, self.y, 811, width, "cpu")
            if width == 20:
                for name, value in original.state_dict().items():
                    self.assertTrue(torch.equal(value, m.state_dict()[name]), name)
            a = m.layout
            self.assertEqual(a.dim, dim)
            self.assertEqual(a.r, (1,)*20 + (2,)*(2*width))
            self.assertEqual(m.flow.orderings.shape, (6, dim))
            margin = m.q0.loc[a.J+20:a.J+a.G] - m.q0.loc[-1]
            self.assertAlmostEqual(margin.mean().item(), .5, places=6)
            for i, (w, _) in enumerate(a.blocks):
                expected = .1 * ((2 if i < 2 else 1)/a.widths[i])**.5
                self.assertAlmostEqual(m.q0.raw_log_scale[w].exp().mean().item(), expected)
            eps = h.source_noise(m, 12, a.dim, h.generator(m, 400811))
            with torch.no_grad():
                xi = h.sample(m, eps)[0]
            dec = n.decoder(width, "cpu")
            active = dec.events(xi)["active"]
            self.assertEqual(active.shape, (12, 20+2*width))
            f_p, f_r = n.contributions(dec, m.X, xi)
            torch.testing.assert_close(f_p+f_r, m.decoder(m.X, xi), atol=1e-6, rtol=1.e-6)
            self.assertEqual(n.features(dec, m.X, xi).shape, (12, 100, width))
            wide = t._Wide(a, gate_type="smooth_step")
            self.assertTrue(torch.equal(wide(m.X, xi), dec(m.X, xi)))
            xi = xi.double().requires_grad_(True)
            def grad(d):
                return torch.autograd.grad(d(m.X.double(), xi).sum(), xi)[0]
            torch.testing.assert_close(grad(wide), grad(dec), atol=1e-10, rtol=1e-10)

    def test_block_adam_against_independent_parameters(self):
        # Independent release labels from a row-major W2, b2, W3 and b3.
        m, policy = t.initialize(self.x, self.y, 811, protect=True, device="cpu")
        (_, _), (w, b), (out, c) = m.layout.blocks
        when = torch.full((m.layout.dim,), 2)
        when[c] = 1
        for ix in (w, b, out):
            when[ix].view(20, -1)[:15] = 1
            when[ix].view(20, -1)[15:] = 0
        self.assertEqual(int((when == 0).sum()), 5*(20+2))
        ref = {(p, j): torch.nn.Parameter(p[when == j].detach().clone())
               for p in m.q0.parameters() for j in range(3)}
        adam = torch.optim.Adam(list(ref.values()), lr=.0003)
        for s in range(1, 204):
            phase = 0 if s <= 100 else 1 if s <= 200 else 2
            for p in m.q0.parameters():
                p.grad = torch.randn_like(p)
                # Such large inactive gradients must not enter clipping.
                p.grad[when > phase] = 1.e7
                for j in range(phase+1):
                    ref[p, j].grad = p.grad[when == j]
            policy.bind(phase)
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters, 5.)
            other = torch.nn.utils.clip_grad_norm_(list(ref.values()), 5.)
            torch.testing.assert_close(norm, other)
            policy.opt.step()
            adam.step()
            if s in (1, 100, 101, 200, 201, 203):
                for (p, j), expected in ref.items():
                    torch.testing.assert_close(p[when == j], expected, atol=1e-6, rtol=1e-6)
                for start, view, _, _ in policy.parts:
                    elapsed = max(0, s-t.STEPS[start])
                    if elapsed:
                        self.assertEqual(policy.opt.state[view]["step"].item(), elapsed)
                    else:
                        self.assertNotIn(view, policy.opt.state)

    def test_actual_protection_and_gradients(self):
        model, policy = t.initialize(self.x, self.y, 811, protect=True, device="cpu")
        self.assertFalse(policy.opt.state)
        anchor = {k: p.clone() for k, p in model.named_parameters()}
        eps = h.source_noise(model, 32, model.layout.dim, h.generator(model, 400811))
        def parts():
            with torch.no_grad():
                return n.contributions(model.decoder, model.X, h.sample(model, eps)[0])
        initial = parts()
        for phase in range(3):
            engine = t._Gradient(model, policy, phase)
            engine.noise.copy_(eps)
            trace = engine.gradient()
            xi, q = h.sample(model, eps)
            expected = (model.log_likelihood(xi)+model.log_prior(xi)-q).mean()
            torch.testing.assert_close(trace[0], expected)
            policy.opt.step()
            if phase == 0:
                after = parts()
                self.assertTrue(torch.equal(after[0], initial[0]))
                self.assertFalse(torch.equal(after[1], initial[1]))
            for start, v, p, index in policy.parts:
                original = "q0.loc" if p is model.q0.loc else "q0.raw_log_scale"
                self.assertEqual(v.grad is None, start > phase)
                self.assertEqual(torch.equal(v, anchor[original][index]), start > phase)
            self.assertTrue(all((p.grad is None) == (phase < 2) for p in model.flow.parameters()))
            self.assertEqual(any(not torch.equal(p, anchor["flow."+k])
                                 for k, p in model.flow.named_parameters()), phase == 2)


def independent_replay(data, loc, seed, width=20):
    """Replay a merged start, adversarially replacing metadata and blocking the teacher."""
    changed = deepcopy(data)
    changed["X"][changed["test"]] = 1.e5
    changed["y"][changed["test"]] = -1.e6
    changed["signal"][:] *= -10.
    changed["shape"] = "unavailable"
    for key in ("groups", "active", "parts"):
        changed[key][:] = 0
    args = dict(seed=seed, loc=loc, width=width, protect=True)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "resume.pt"
        a = t.fit(*xy(data), checkpoint=path, **args)
        with patch.object(basis.Teacher, "__call__", side_effect=AssertionError("Teacher leakage")):
            for checkpoint in (None, path):
                other = t.fit(*xy(changed), checkpoint=checkpoint, **args)
                for key in ("trace", "early_xi", "xi", "objective", "init_hash", "end_rng"):
                    np.testing.assert_array_equal(a[key], other[key])
            restored = n.restore(*xy(data), seed, a, width)
            eps = h.source_noise(restored, 500, restored.layout.dim, h.generator(restored, 400000+seed))
            with torch.no_grad():
                np.testing.assert_array_equal(h.as_array(h.sample(restored, eps)[0]), a["xi"])
    print("protected replay, checkpoint 200 and restored predictions exact", width,
          "max branch changes", a["protected_diff"], a["free_diff"], "release", a["release_delta"])


def historical():
    common.setup()
    seed = 31001
    root = common.folder("formal", "square", seed, 2000)
    data = common.read(root/"data.npz")
    x, y = xy(data)
    teacher = basis.Teacher.load(common.read(root/"poly/P2.npz"))
    start = formal.prepare(x, y, seed, teacher)
    with np.load(root/"starts/P2.npz") as ref:
        for key in ("B0", "B2", "B2_loss", "B2_pred"):
            np.testing.assert_array_equal(start[key], ref[key])
    for method in ("N0", "N2", "N4"):
        if method == "N4":
            fit = t.fit_cp(x, y, seed, teacher)
        else:
            fit = t.fit(x, y, seed, loc=start["B2"] if method == "N2" else None)
        with np.load(root/"bnn"/(method+".npz")) as ref:
            for key in ("init_hash", "order_hash", "eps_hash", "start_rng", "end_rng", "trace", "xi"):
                np.testing.assert_array_equal(fit[key], ref[key])
            np.testing.assert_array_equal(fit["early_xi"][0], ref["early_xi"][0])
        print(method, "historical 1,000 updates and 500 draws exact", fit["phase_s"], flush=True)
    independent_replay(data, start["B2"], seed)


if __name__ == "__main__":
    if sys.argv[1:] == ["--historical"]:
        historical()
    else:
        unittest.main()
