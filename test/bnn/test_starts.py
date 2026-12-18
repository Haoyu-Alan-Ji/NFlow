"""B3 invariants: training-only screening, decoder orientation and q initialization."""
import itertools
import unittest

import numpy as np
import torch

from experiments.bnn.nonlinear.starts import initialize_blocks, screen_pairs
from Python.bnn.model import Layout
from Python.bnn.train import initialize


def example(width=20):
    layout = Layout((12, width, width, 1), R=2, r=(1,)*12+(2,)*(2*width))
    rng = torch.Generator().manual_seed(110)
    return initialize(5*torch.rand(90, 12, generator=rng)-2.5, torch.randn(90, generator=rng),
                      layout, 170, K_flow=2, flow_hidden_units=12)


class StartsTest(unittest.TestCase):
    def test_training_screen_matches_cell_means(self):
        rng = np.random.default_rng(123)
        x = rng.uniform(-2.5, 2.5, size=(300, 10)).astype(np.float32)
        y = x[:, 8]*x[:, 3] + rng.normal(size=len(x))
        x[0] = -2.5
        x[1] = 2.5
        scores = {}
        for i, j in itertools.combinations(range(x.shape[1]), 2):
            args = (x[:, i], x[:, j], 10, [[-2.5, 2.5]]*2)
            n = np.histogram2d(*args)[0]
            sums = np.histogram2d(*args, weights=y)[0]
            f = n > 0
            scores[i, j] = np.sum(n[f]*(sums[f]/n[f] - y.mean())**2)
        expected = sorted(scores, key=scores.get, reverse=True)[:5]
        np.testing.assert_array_equal(screen_pairs(x, y), expected)
        self.assertEqual(expected[0], (3, 8))

    def test_q_identity_and_untouched_rng(self):
        model = example()
        state = torch.get_rng_state()
        orig = {k: v.clone() for k, v in model.named_parameters()}
        info = initialize_blocks(model, "correct", 561)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for k, v in model.named_parameters():
            s = model.layout.J if k == "q0.loc" else 0
            self.assertTrue(torch.equal(v[s:], orig[k][s:]))
        self.assertLess(max(info["decoder_max_abs"]), 1e-5)
        self.assertEqual(info["flow_max_abs"], 0.)
        self.assertGreater(info["q_fn_var"], 0.)
        self.assertLess(info["q_fn_mean_rmse"], .1)
        # Exactly the same support and pairs, through the data-driven API.
        oracle = model.q0.loc.detach().clone()
        initialize_blocks(model, "estimated", 561, ranked=np.arange(9, -1, -1).reshape(5, 2))
        self.assertTrue(torch.equal(model.q0.loc, oracle))

    def test_swaps_and_overlap_preserve_candidates(self):
        ranked = np.array([[1, 3], [2, 7], [0, 9], [5, 8], [4, 11]])
        for kind, expected in (("estimated_wrong", 0), ("partial", 3)):
            info = initialize_blocks(example(), kind, 561, ranked=ranked)
            unchanged = set(map(tuple, ranked)) & set(map(tuple, info["pairs"]))
            self.assertEqual(len(unchanged), expected)
            np.testing.assert_array_equal(np.sort(np.ravel(info["pairs"])), np.sort(ranked.ravel()))
        ranked[2, 0] = 1
        info = initialize_blocks(example(), "estimated", 561, ranked=ranked)
        self.assertEqual(len(info["screen_columns"]), 9)
        self.assertEqual(sorted(info["pairs"]), sorted(ranked.tolist()))

    def test_width_scale_and_noncandidate_centers(self):
        ranked = np.arange(10).reshape(5, 2)
        for kind in ("matched", "wrong", "random_block", "screen_random"):
            model = example(40)
            w = model.q0.loc[model.layout.blocks[0][0]].view(40, 12)
            old = w.detach().clone()
            initialize_blocks(model, kind, 561, ranked=ranked)
            self.assertEqual(torch.count_nonzero(w[:, 10:]).item(), 0)
            if kind == "screen_random":
                self.assertTrue(torch.equal(w[:, :10], old[:, :10]))
            elif kind == "matched":
                torch.testing.assert_close(w[:20].norm(dim=1), old[:20].norm(dim=1))
            else:
                torch.testing.assert_close(w[:20].square().sum(1), torch.full((20,), 2.))
