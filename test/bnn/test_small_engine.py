"""Checks on unrelated synthetic rows, outside the formal series."""
import unittest
from unittest.mock import patch

import torch
import numpy as np

from experiments.bnn.small_n import design, engine as e


class Pairing(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)
        self.data = design.generate("A1", "cosine", 91)
        self.cfg = e.settings("A1", "cosine", 91, {"device": "cpu"})
        tr = self.data["train"]
        self.base = e.start_model(self.data["X"][tr], self.data["y"][tr], self.cfg)

    def test_transfer_and_analytic_opening(self):
        p, _, _ = e.opening(self.base)
        score = np.array([0, .1, .2, .4, .8, 1.])
        model, init = e.clone_start(self.base, score, self.cfg)
        np.testing.assert_allclose(init["target"], np.clip(p+.8*(score-score.mean()), .1, .9))
        self.assertGreater(init["changed"], 0)
        # Check the exact marginal against independent q0 draws with a shared threshold.
        v, t = e.coordinates(model)
        with torch.no_grad(), torch.random.fork_rng():
            torch.manual_seed(76901)
            counts = torch.zeros(len(p))
            for _ in range(50):
                z = model.q0.sample(2000)
                counts += (z[:, v] > z[:, t, None]).sum(0)
            np.testing.assert_allclose(counts.numpy()/100000, init["target"], atol=.006)
        for s in (None, np.full(len(p), .2)):
            identical, initial = e.clone_start(self.base, s, self.cfg)
            self.assertTrue(torch.equal(self.base.q0.loc, identical.q0.loc))
            self.assertEqual(initial["changed"], 0)

    def test_diagnostics_leave_training_unchanged(self):
        self.cfg["train"]["epochs"] = 4
        previous = None
        for steps in ((0, 2, 4), (0, 4)):
            self.cfg["checkpoints"] = steps
            model, _ = e.clone_start(self.base, None, self.cfg)
            with patch.object(model.decoder, "forward", wraps=model.decoder.forward) as dec:
                result, _ = e.train(model, self.data, self.cfg)
                for args, kw in dec.call_args_list:
                    self.assertEqual(len(args), 2)
                    self.assertFalse(kw.get("force_all_on", False))
                    self.assertIsNone(kw.get("input_mask"))
            if previous:
                for k in ("start_rng", "end_rng", "trace", "xi"):
                    np.testing.assert_array_equal(previous[k], result[k])
            previous = result
        self.assertFalse(result["no_path"][-1] == 1)
        self.assertEqual(model.flow.K, 6)
        constant = dict(self.data, signal=np.zeros(125))
        row = e.assess(constant, dict(pred=np.zeros(25), group_pip=np.full(46, .5)))
        self.assertTrue(np.isnan(row["r2"]) and row["empty"] and row["fdp"] == 0)
