"""Checks for the P3 estimator and the fold-local growing flow."""
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.special import expit, logit, ndtr
import torch

from experiments.bnn.poly_transfer import dss


def _inputs(n, p):
    rng = np.random.default_rng(811)
    x = rng.normal(size=(n, p))
    x = (x-x.mean(0))/x.std(0)
    y = rng.normal(size=n)
    terms = np.column_stack([np.arange(p), np.ones(p), -np.ones(p), np.zeros(p)]).astype(int)
    donor = dict(pip=np.linspace(.001, .9, p), mean_active=rng.normal(size=p),
                 sd_active=rng.uniform(.1, .6, size=p))
    return x, y-y.mean(), terms, donor


class ScalarFlow(unittest.TestCase):
    def setUp(self):
        stream = torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else [])
        stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)
        torch.random.default_generator.manual_seed(811)

    def test_fixed_readout_protocol_and_donor(self):
        file = Path(__file__).resolve().parents[1]/"AAAI/unified_formal/protocol.json"
        protocol = json.loads(file.read_text(encoding="utf-8-sig"))
        rat = protocol["settings"]["baseline"]["rat"]
        c = dss.SETTINGS
        self.assertEqual(c["steps"], rat["posterior_selection"]["epoch"])
        self.assertEqual(c["draws"], protocol["evaluation"]["draws"])
        self.assertEqual(c["cycles"], rat["K"])
        self.assertEqual(c["lr"], rat["learning_rate"])
        self.assertEqual(c["grad_clip"], protocol["training"]["grad_clip"])
        for key in ("temperature", "elbo_samples", "gate_logit_slope", "gate_logit_offset",
                    "slab_mean_factor", "slab_sd_factor"):
            self.assertEqual(c[key], rat[key])
        p = 8
        donor = _inputs(40, p)[-1]
        donor["pip"][[0, -1]] = [0, 1]
        model = dss._model(40, p, "cpu")
        dss._initialize(model, donor, None)
        self.assertEqual([layer.mode for layer in model.posterior_flow.layers],
                         ["s", "u", "t"]*rat["K"])
        loc = model.q0.loc.detach().numpy()
        sd = model.q0.log_scale().exp().detach().numpy()
        np.testing.assert_allclose(loc[:p], donor["mean_active"]*.995, rtol=2e-7)
        np.testing.assert_allclose(sd[:p], donor["sd_active"]*1.18, rtol=2e-7)
        np.testing.assert_allclose(sd[p:], np.r_[np.ones(p), .25])
        target = expit(1.25*logit(donor["pip"].clip(1.e-6, 1.-1.e-6))+1.8)
        actual = ndtr((loc[p:2*p]-loc[-1])/np.hypot(sd[p:2*p], sd[-1]))
        np.testing.assert_allclose(actual, target.clip(1.e-6, 1.-1.e-6), atol=1e-7)
        z = torch.randn(12, 2*p+1)
        self.assertTrue(torch.equal(z, model.posterior_flow(z)))

    @torch.no_grad()
    def test_readout_uses_joint_event(self):
        model = dss._model(40, 2, "cpu")
        # Force s_0 = s0_base + max(u_0, 0), making the two factors dependent.
        for par in model.posterior_flow.parameters():
            par.zero_()
        first, _, middle, _, last = model.posterior_flow.layers[0].net.net
        first.weight[0, 0] = middle.weight[0, 0] = last.weight[2, 0] = 1.
        model.q0.raw_log_scale.zero_()
        torch.random.default_generator.manual_seed(912)
        hard, active = dss._draw(model, 5000)
        torch.random.default_generator.manual_seed(912)
        z, _ = model.sample_posterior(5000)
        ref = model.generative_model.decode(z)
        self.assertTrue(torch.equal(hard, ref["beta_hard"]))
        self.assertTrue(torch.equal(active, ref["active"].bool()))
        marginal_product = ref["s"].mean(0) * ref["active"].mean(0)
        self.assertGreater(float(hard[:, 0].mean()-marginal_product[0]), .1)
        self.assertGreater(float((hard-ref["beta"]).abs().max()), .1)

    def test_nontrivial_couplings_embed_in_larger_flow(self):
        q, p = 3, 7
        old, new = dss._model(20, q, "cpu"), dss._model(20, p, "cpu")
        _, _, terms, donor = _inputs(20, p)
        dss._initialize(old, _inputs(20, q)[-1], None)
        with torch.no_grad():
            for layer in old.posterior_flow.layers:
                layer.net.net[-1].weight.normal_(std=.03)
                layer.net.net[-1].bias.normal_(std=.04)
            old.q0.raw_log_scale[-1] = -.84
        saved = dss._save(old, terms[:q], "test")
        dss._initialize(new, donor, dict(saved=saved))
        idx = np.r_[:q, p:p+q, 2*p]
        extra = np.r_[q:p, p+q:2*p]
        for key in ("loc", "raw_log_scale"):
            self.assertTrue(torch.equal(getattr(old.q0, key), getattr(new.q0, key)[idx]))
        z0 = torch.randn(30, 2*p+1)
        z, logdet = new.posterior_flow(z0, return_logdet=True)
        a, old_det = old.posterior_flow(z0[:, idx], return_logdet=True)
        torch.testing.assert_close(z[:, idx], a)
        torch.testing.assert_close(logdet, old_det)
        self.assertTrue(torch.equal(z[:, extra], z0[:, extra]))
        # New coordinates have identity starts, not frozen weights.
        z[:, q:p].sum().backward()
        grad = new.posterior_flow.layers[0].net.net[-1].weight.grad
        self.assertGreater(float(grad[p+q:].abs().max()), 0.)

    def test_fold_boundaries_rng_and_no_state_carryover(self):
        x, y, terms, donor = _inputs(25, 4)
        state = torch.random.get_rng_state()
        def fit(tr, seed):
            return dss.fit(tr, y, terms, seed, donor=donor, device="cpu")
        first = fit(x, 123)
        fit(-x, 321)
        replay = fit(x, 123)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        np.testing.assert_array_equal(first["beta"], replay["beta"])
        np.testing.assert_array_equal(first["pip"], first["events"].mean(0))
        self.assertEqual(len(first["meta"]["neg_elbo"]), dss.SETTINGS["steps"])
        json.dumps(first["meta"], allow_nan=False)
        for tr, target, ids in ((-x, y, terms), (x, -y, terms), (x, y, terms[::-1])):
            with self.assertRaisesRegex(ValueError, "training fold"):
                dss.fit(tr, target, ids, 123, previous=first, donor=donor, device="cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA Graph requires CUDA")
    def test_cuda_graph_vs_uncaptured_scalar_optimizer(self):
        x, y, terms, donor = _inputs(80, 20)
        state = torch.cuda.get_rng_state()
        run = dss.fit(x, y, terms, 123, donor=donor)
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(), state))
        fresh = dss._model(*x.shape, "cuda")
        fresh.generative_model.X.copy_(torch.tensor(x, dtype=torch.float32))
        fresh.generative_model.y.copy_(torch.tensor(y, dtype=torch.float32))
        torch.cuda.manual_seed(123)
        dss._initialize(fresh, donor, None)
        opt = torch.optim.Adam(fresh.parameters(), lr=5e-6)
        trace = []
        for _ in range(25):
            opt.zero_grad(set_to_none=True)
            loss = fresh.neg_elbo(num_samples=64)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(fresh.parameters(), 3.)
            opt.step()
            trace.append([loss.item(), norm.item()])
        np.testing.assert_allclose(trace, np.c_[run["meta"]["neg_elbo"],
                                                run["meta"]["grad_norm"]], rtol=1e-5)
        torch.cuda.manual_seed(130123)
        beta, pip, events = dss._summary(fresh, True)
        np.testing.assert_allclose(run["beta"], beta, atol=2e-6)
        np.testing.assert_array_equal(run["pip"], pip)
        np.testing.assert_array_equal(run["events"], events)
        second = dss.fit(x, y, terms, 123, donor=donor, return_events=False)
        self.assertIsNone(second["events"])
        np.testing.assert_array_equal(run["beta"], second["beta"])


if __name__ == "__main__":
    unittest.main()
