"""No test-based choice, no pool contamination, matched MC error and support distances."""
import unittest

import numpy as np
import torch

from experiments.bnn.nonlinear import multistart as ms
from Python.bnn.model import Decoder, Layout


class MultistartTest(unittest.TestCase):
    def test_common_random_numbers_and_ties(self):
        base = np.arange(512, dtype=float)
        rank = ms.rank_elbo(np.stack((base, base+1, base+2, base-1)))
        self.assertEqual(rank["index"], 2)
        self.assertEqual(rank["runner_up"], 1)
        self.assertEqual(rank["gap_mcse"], 0.)
        self.assertEqual(rank["mc_top_frequency"], 1.)
        tied = ms.rank_elbo(np.tile(base, (4, 1)))
        self.assertEqual(tied["index"], 0)
        self.assertTrue(tied["close"])
        with self.assertRaises(ValueError):
            ms.rank_elbo(np.ones((5, 512)))
        with self.assertRaises(ValueError):
            ms.rank_elbo(np.full((4, 512), np.nan))

    def test_choice_uses_only_independent_training_scores(self):
        y = np.array([-1., 1.])
        def row(k, score):
            return dict(test_r2=1-(1-k)**2, pred_full=k*y, elbo_samples=np.full(8, score),
                        train_elbo=-score, selection_seconds=2., total_s=10.,
                        tpr=1., fdp=0., diag_empty=np.array([0.]))
        data = dict(signal=y, test_idx=np.arange(2))
        fits = dict(replay=row(0, 0), jitter1=row(1, 1), jitter2=row(-1, 2),
                    jitter3=row(2, 1), mc1=row(1, 99), restart1=row(1, 99), long=row(1, 99))
        summary, pred = ms._pool(561, "jitter", fits, data)
        # The highest training ELBO deliberately belongs to the worst test predictor.
        self.assertEqual(summary["winner"], "jitter2")
        self.assertEqual(summary["selected"], -3)
        self.assertEqual(summary["random_mean"], -.5)
        self.assertEqual(summary["ensemble"], .75)
        np.testing.assert_array_equal(pred, y/2)
        self.assertEqual(summary["total_s"], 40)
        self.assertEqual(summary["rescore_s"], 8)
        data["signal"] = -y
        self.assertEqual(ms._pool(561, "jitter", fits, data)[0]["winner"], "jitter2")

    def test_same_draw_prefix_and_empty_support(self):
        decoder = Decoder(Layout((2, 1), 1, (1, 1)))
        xi = np.zeros((65, decoder.dim), dtype=np.float32)
        xi[:64, 0] = np.arange(64)
        xi[-1, 0] = 99999
        pred = ms.probe_mean(decoder, torch.ones(133, 2), xi)
        np.testing.assert_array_equal(pred, np.full(133, 31.5))
        a = dict(pip=np.array([.5, .2]), probe=pred, projected_coef=np.ones((3, 2)))
        self.assertEqual(ms.distances(a, a)["jaccard"], 1.)
        d = ms.distances(a, dict(a, pip=np.array([.5, .6]), probe=pred+2))
        self.assertEqual(d["union"], 1)
        self.assertEqual(d["jaccard"], 0.)
        self.assertEqual(d["probe_rmse"], 2.)
