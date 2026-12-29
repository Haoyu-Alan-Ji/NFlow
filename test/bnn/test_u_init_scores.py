"""Numerical and isolation checks for two-half statistics and first-layer U transforms."""
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.bnn.depth_tuning import models
from experiments.bnn.u_init import scoring as s, initialization as init, design as d


class CrossedBins(unittest.TestCase):
    def test_one_way_two_way_and_empty_cells(self):
        rng = np.random.default_rng(39)
        n, p, k, seed = 120, 13, 8, 100
        x = rng.normal(size=(n, p))
        y = rng.normal(size=n)
        x[::3, 1] = .1
        x[:, 3] = 7.
        splits = np.stack([rng.permutation(n).reshape(2, -1) for _ in range(5)])
        r = s._one_k(x, y, seed, k, splits)
        for j, v in enumerate(x.T):
            self.assertTrue(np.array_equal(r["bins"][j], np.digitize(v, np.quantile(v, np.arange(1, k)/k))))
        i, j = 1, 7
        e = list(combinations(range(p), 2)).index((i, j))
        bins = r["bins"]
        for repeat, split in enumerate(splits):
            marg = []
            joint = []
            for a in range(k):
                ma = []
                for half, indices in enumerate(split):
                    cell = indices[bins[i, indices] == a]
                    mx = y[cell].mean()-y[indices].mean() if len(cell) else np.nan
                    np.testing.assert_allclose(mx, r["m"][repeat, half, i, a], atol=1.e-14)
                    ma.append(mx)
                if np.isfinite(ma).all():
                    marg.append((np.sum(bins[i] == a), ma[0]*ma[1]))
                for b in range(k):
                    h = []
                    for half, indices in enumerate(split):
                        l = bins[i, indices] == a
                        q = bins[j, indices] == b
                        z = y[indices]
                        effect = z[l&q].mean()-z[l].mean()-z[q].mean()+z.mean() if (l&q).any() else np.nan
                        np.testing.assert_allclose(effect, r["h"][repeat, half, e, k*a+b], atol=1.e-14)
                        h.append(effect)
                    if np.isfinite(h).all():
                        joint.append((np.sum((bins[i] == a) & (bins[j] == b)), h[0]*h[1]))
            for terms, field, lost, idx in ((marg, "s", "lost_s", i), (joint, "interaction", "lost_i", e)):
                count, values = zip(*terms)
                self.assertAlmostEqual(r[lost][repeat, idx], 1-sum(count)/n)
                self.assertAlmostEqual(r[field][repeat, idx], np.average(values, weights=count)/y.var())
        self.assertGreater(r["lost_i"][:, e].mean(), .1)
        self.assertLess(r["interaction"].mean(0).min(), 0.)
        np.testing.assert_allclose(r["s"][:, 3], 0., atol=1.e-14)

    def test_degenerate_and_ties(self):
        with self.assertRaisesRegex(ValueError, "No common"):
            s._cross(np.array([[np.nan, 2.]]), np.array([[1., np.nan]]), np.array([[1, 1]]), 1.)
        with tempfile.TemporaryDirectory() as tmp:
            for y in (np.zeros(40), np.full(40, np.nan)):
                with self.assertRaises(ValueError):
                    s.estimate(np.ones((40, 12)), y, 21, tmp)
        for seed in (44, 51):
            tie = np.random.default_rng(s.stream(seed, 40)).permutation(17)
            np.testing.assert_array_equal(s._rank(np.zeros(17), tie), tie+1)

    def test_archive_and_post_lock_tables(self):
        rng = np.random.default_rng(502)
        x = rng.uniform(size=(640, 12))
        y = np.sin(4*x[:, 2]+4*x[:, 11])+rng.normal(size=len(x))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base/"scores"
            receipt = s.estimate(x, y, 122, root)
            self.assertEqual(receipt, s.verify(root, 122))
            info = s.load(root)
            with np.load(root/"scores.npz", allow_pickle=False) as z:
                np.testing.assert_equal(np.sort(z["splits"].reshape(5, -1), axis=1),
                                        np.tile(np.arange(len(x)), (5, 1)))
                self.assertEqual(len({t.tobytes() for t in z["splits"]}), 5)
                for k in (4, 8, 12, 16):
                    self.assertEqual(z[f"h_{k}"].shape, (5, 2, 66, k*k))
                top = np.argsort(z["pair_rank_8"])[:10]
                np.testing.assert_array_equal(z["pairs"][top], info["edges"])
                scores = z["interaction_8"].mean(0)
                np.testing.assert_array_equal(scores[top], info["weights"])
                for i, v in enumerate(info["interaction"]):
                    self.assertEqual(v, scores[(z["pairs"] == i).any(1)].max())
            with self.assertRaises(ValueError):
                s.estimate(x, -y, 122, root)
            (root/"scores.npz").write_bytes(b"interrupted")
            with self.assertRaises(ValueError):
                s.verify(root, 122)
            self.assertEqual(s.estimate(x, y, 122, root), receipt)
            summary = s.summarize([("confirm", 122, root)], base)
            json.dumps(summary, allow_nan=False)
            self.assertEqual(summary["confirm"]["8"]["n"], 1)
            for name, n in dict(rankings=64, candidate_edges=40, score_distributions=12,
                                score_stability=20, score_coverage=4).items():
                with (base/(name+".csv")).open(encoding="utf8", newline="") as f:
                    self.assertEqual(len(list(csv.DictReader(f))), n)
            self.assertEqual(s.verify(root, 122), receipt)


class GuidedLocation(unittest.TestCase):
    def test_degree_constraints_and_minimum_overlap(self):
        # A star has no alternative. A 4-cycle permits precisely two replaced edges.
        star = [(0, j) for j in range(1, 11)]
        np.testing.assert_array_equal(init.shuffle(star, 77), star)
        for graph, overlap in [([(0, 1), (1, 2), (2, 3), (0, 3)], 2),
                               ([(i, i+1) for i in range(10)], 0)]:
            changed = init.shuffle(graph, 126)
            edges = set(map(tuple, changed))
            self.assertEqual(len(edges & set(graph)), overlap)
            self.assertTrue(all(i < j for i, j in edges))
            self.assertEqual(len(edges), len(graph))
            self.assertEqual(Counter(changed.ravel()), Counter(np.ravel(graph)))
            np.testing.assert_array_equal(init.shuffle(graph, 126), changed)
        with self.assertRaises(ValueError):
            init.shuffle([(0, 1), (1, 0)], 17)

    def test_orthogonal_fallback_and_zero_row(self):
        m = np.zeros((2, 7))
        m[0, 1:3] = (3., -3.)
        new, zero, fallback = init.direct(m, np.array([[1, 2], [2, 3]]),
                                         np.arange(2), np.array([[1, -1], [-1, -1]]), .2, 744)
        self.assertEqual((zero, fallback), ([1], [0]))
        np.testing.assert_array_equal(new[1], m[1])
        self.assertAlmostEqual(np.square(new[0, 1]-new[0, 2])/2, .2*np.square(m[0]).sum())
        self.assertAlmostEqual(np.linalg.norm(new), np.linalg.norm(m))

    def test_all_eleven_shared_template(self):
        seed = 272
        p = 200
        unit = models.streams(seed, p)
        net = models.prepare(d.osc(), unit, torch.zeros(16, p), torch.zeros(16))
        edges = [[i, i+1] for i in range(10)]
        info = dict(seed=270, marginal=np.arange(p).tolist(), interaction=np.arange(p)[::-1].tolist(),
                    edges=edges, weights=np.linspace(.05, .002, len(edges)).tolist())
        loc = net.q0.loc
        sl = net.layout.blocks[0][0]
        original = loc.detach().clone()
        ref = original[sl].reshape(20, p).numpy()
        outside = [t for t in net.parameters() if t is not loc]+list(net.buffers())
        untouched = models.digest(outside)
        noise = models.noise(net, unit, 41, 256)
        rng = torch.get_rng_state()
        audits = {}
        for u in (*d.FIRST, "U6", "U7"):
            cfg = d.osc(u, alpha=.1)
            with torch.no_grad():
                loc.copy_(original)
            record = init.apply(net, info, seed, cfg["u"], cfg["alpha"])
            json.dumps(record, allow_nan=False)
            audits[u] = record
            new = loc[sl].detach().numpy().reshape(20, p).astype(float)
            self.assertTrue(torch.equal(loc[:sl.start], original[:sl.start]))
            self.assertTrue(torch.equal(loc[sl.stop:], original[sl.stop:]))
            self.assertEqual(models.digest(outside), untouched)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertTrue(torch.equal(models.noise(net, unit, 41, 256), noise))
            self.assertAlmostEqual(record["kl_before"], record["kl_after"], places=6)
            np.testing.assert_allclose(np.linalg.norm(new, axis=1), np.linalg.norm(ref, axis=1),
                                       rtol=1.e-6)
            if u == "U0":
                self.assertTrue(torch.equal(original, loc))
            elif u in init.PERMUTATIONS:
                np.testing.assert_array_equal(sorted(record["permutation"]), np.arange(p))
                np.testing.assert_array_equal(new, ref[:, record["permutation"]])
                np.testing.assert_allclose(new@new.T, ref.astype(float)@ref.astype(float).T, atol=1.e-11)
                self.assertLess(record["sv_error"], 1.e-11)
                if u in ("U3", "U5"):
                    self.assertGreater(record["objective_end"], record["objective_start"])
                else:
                    order = np.argsort(np.square(new).sum(0))
                    np.testing.assert_array_equal(order, np.arange(p) if u=="U1" else np.arange(p)[::-1])
            else:
                ii = record["rows"]
                sign = np.array(record["signs"])
                self.assertEqual(int((sign.prod(1)==1).sum()), 5)
                self.assertEqual(len(set(ii)), 10)
                np.testing.assert_array_equal(np.delete(ref, ii, axis=0), np.delete(new, ii, axis=0))
                a = new[np.array(ii)[:, None], record["applied_edges"]]
                shares = np.square((a*sign).sum(1))/(2*np.square(new[ii]).sum(1))
                np.testing.assert_allclose(shares, cfg["alpha"], atol=1.e-7)
        for key in ("rows", "signs", "edges", "random", "shuffled", "weights"):
            self.assertTrue(all(a[key] == audits["U0"][key] for a in audits.values()))
        self.assertEqual(audits["U7"]["applied_edges"], audits["U5"]["applied_edges"])
        self.assertEqual(len(set(map(tuple, audits["U6"]["applied_edges"]))), 10)
