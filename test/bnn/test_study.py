"""Check joint events, masked posterior means, cache identity and paired inference."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Python.bnn.metrics import posterior, selection
from Python.bnn.model import Decoder, Layout
from experiments.bnn.fit import config, key
from experiments.bnn.summarize import _paired
from experiments.bnn.run import check_pair, destination, one, save, saved_records


class StudyTest(unittest.TestCase):
    def test_joint_and_interventions(self):
        # Reorder the inputs to ensure masks and PIP use node, not group, order.
        dec = Decoder(Layout((2, 1), R=1, r=(1, 1), nodes=((0, 1), (0, 0))))
        x = torch.tensor([[1., 2.]])
        # y = 3 + 2 x1 A1 + 5 x2 A2. X2 only opens with X1.
        xi = torch.tensor([[3, 2, 5, 1, 1, 0], [3, 2, 5, 0, 2, 0],
                           [3, 2, 5, 0, 0, 0]], dtype=torch.float32)
        stats, pred = posterior(dec, xi, x, {"selected": lambda p: p > .5}, [(0, 1)])
        np.testing.assert_allclose(stats["pip"], [2/3, 1/3])
        np.testing.assert_allclose(stats["joint"], [1/3])
        np.testing.assert_allclose(pred["full"], [(9 + 4.6 + 3) / 3])
        np.testing.assert_allclose(pred["selected"], [(4 + 4.6 + 3) / 3])
        self.assertAlmostEqual(stats["empty_fraction"], 1/3)
        s = selection(np.array([.5, .9, .7, 0.]), [True, True, False, False])
        np.testing.assert_equal(s["selected"], [2, 3])
        for m in ("tpr", "fpr", "fdp"):
            self.assertEqual(s[m], .5)
        self.assertEqual(selection(np.zeros(4), [1, 1, 0, 0])["fdp"], 0.)

    def test_cache_and_pairing(self):
        def make(seed=561, t=0.):
            return config(seed, t, {"device": "cpu"}, False)
        settings = [make(), make(562), make(t=.25), make(t="swap"), make(), make()]
        settings[-2]["train"]["epochs"] += 1
        settings[-1]["layout"]["R"] += 1
        self.assertEqual(len({key(c) for c in settings}), len(settings))
        with patch("experiments.bnn.run.PAIRED", ("init_hash",)):
            with self.assertRaises(RuntimeError):
                check_pair({(561, 0): dict(status="ok", init_hash="A"),
                            (561, 1): dict(status="ok", init_hash="B")}, 561)

    def test_bootstrap_preserves_seed(self):
        rows = {(s, t): {"value": 100*s + 3*t} for s in (1, 2, 3) for t in (0, .5, 1)}
        del rows[1, .5]
        seeds, out = _paired(rows, [1, 2, 3], (0, .5, 1))
        self.assertEqual(seeds, [2, 3])
        # Cross-seed variance is large but paired differences are constant.
        np.testing.assert_array_equal(out["value"][-1], [3., 3., 3.])

    def test_load_completed_fit_without_training(self):
        cfg = config(561, 1., {"device": "cpu"}, False)
        with tempfile.TemporaryDirectory() as folder, patch("experiments.bnn.run.DATA", Path(folder)):
            path = destination(cfg)
            meta = dict(config=json.dumps(cfg, sort_keys=True), status="ok")
            save(path / "state.npz", **meta)
            save(path / "fit.npz", **meta, pred_full=np.arange(3), **dict.fromkeys(
                ("design_hash", "rng_hash", "end_rng_hash", "init_hash", "order_hash"), "same"))
            np.testing.assert_array_equal(one(cfg)["pred_full"], np.arange(3))
            self.assertIn((561, 1.), saved_records())
            self.assertIsNone(one(config(561, .75, {"device": "cpu"}, False), load_only=True))
