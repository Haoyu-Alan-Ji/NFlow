"""Pairing and calibration on independent draws. No scoring of formal datasets."""
from collections import Counter
import hashlib
import json
import unittest

import numpy as np
from scipy.special import ndtr

from experiments.bnn import design
from experiments.bnn.multistart550 import datasets as ds
from experiments.bnn.multistart550.protocol import SCENARIOS, SMOOTH, tasks


def digest(group):
    def one(data):
        h = hashlib.sha256()
        for key in sorted(data):
            h.update(np.ascontiguousarray(data[key]))
        return h.hexdigest()
    return {name: one(values) for name, values in group.items()}


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = tasks(True)[0]['data_seed']
        cls.frozen = json.loads(json.dumps(ds.calibrate(), allow_nan=False))
        cls.group = ds.generate_group(cls.seed, cls.frozen)
        cls.main = design.generate(cls.seed, 'sine')
        cls.val = design.generate(cls.seed+90000000, 'sine')

    @classmethod
    def tearDownClass(cls):
        del cls.group, cls.main, cls.val

    def test_seed_sharing_and_replay(self):
        self.assertEqual(self.seed, 7090)
        keys = Counter()
        for t in tasks():
            self.assertEqual(t['data_seed'], 6100+10*t['d'])
            self.assertEqual(t['run_seed'], t['data_seed']+t['r'])
            keys[t['scenario'], t['data_seed']] += 1
        self.assertEqual(len(keys), 80)
        for (name, _), count in keys.items():
            self.assertEqual(count, 20 if name == SMOOTH else 5)
        streams = [v for s in [self.seed, *range(6100, 6200, 10)]
                   for v in ds.seed_map(s).values()]
        self.assertEqual(len(set(streams)), len(streams))
        hashes = digest(self.group)
        self.assertEqual(len(set(hashes.values())), 8)
        self.assertEqual(hashes, digest(ds.generate_group(self.seed, self.frozen)))

    def test_legacy_smooth_cpu_and_prefixes(self):
        tr, te = np.split(np.random.default_rng(self.seed+123456).permutation(5000), [4000])
        original = dict(x=self.main['X'][tr], y=self.main['y'][tr], xa=self.val['X'][:1000],
                        ya=self.val['y'][:1000], xb=self.main['X'][te], b=self.main['signal'][te],
                        train_idx=tr, test_idx=te)
        for key, value in original.items():
            np.testing.assert_array_equal(self.group[SMOOTH][key], value)
        by_width = {s['p']: self.group[k] for k, s in SCENARIOS.items()
                    if s['rho'] == 0 and s['omega'] == 1}
        for p, q in ((200, 500), (500, 1000), (1000, 4000)):
            for k in ('x', 'xa', 'xb'):
                self.assertTrue(np.array_equal(by_width[q][k][:, :p], by_width[p][k]))
            for k in ('y', 'ya', 'b'):
                np.testing.assert_array_equal(by_width[q][k], original[k])
        s = ds.seed_map(self.seed)
        for key, seed in [('x', s['append']), ('xa', s['append_a'])]:
            row = tr.tolist().index(0) if key == 'x' and 0 in tr else 0
            source = tr[row] if key == 'x' else row
            rng = np.random.default_rng(seed)
            expected = rng.random((source+1, 3800), dtype=np.float32)[-1]*5-2.5
            np.testing.assert_array_equal(by_width[4000][key][row, 200:], expected)

    def test_all_noise_signal_and_split_pairs(self):
        tr, te = self.main['train_idx'], self.main['test_idx']
        for name, data in self.group.items():
            m = self.frozen['scenarios'][name]
            cols = list(range(9, 190, 20)) if m['rho'] else list(range(10))
            self.assertEqual(m['support'], cols)
            np.testing.assert_array_equal(data['train_idx'], tr)
            np.testing.assert_array_equal(data['test_idx'], te)
            if not m['rho'] and m['omega'] == 1:
                continue
            for xkey, ykey, noise in [('x', 'y', self.main['noise'][tr]),
                                      ('xa', 'ya', self.val['noise'][:1000]), ('xb', 'b', 0)]:
                u = data[xkey][:, cols].astype(np.float64)
                g = np.sin(m['omega']*(u[:, ::2]+u[:, 1::2])).sum(axis=1)
                g += np.sin(m['omega']*(u[:, 0]+u[:, 2]))
                g += 3*(u[:, 0]*u[:, 1]+u[:, 2]*u[:, 3]) / 12.5
                f = ((g-m['rho']**20)*m['scale']).astype(np.float32)
                np.testing.assert_array_equal(data[ykey], f+noise)
                if m['omega'] == 2:
                    np.testing.assert_array_equal(data[xkey], self.group[SMOOTH][xkey])

    def test_gaussian_innovations_are_common_across_rho_and_independent_of_A(self):
        seeds = ds.seed_map(self.seed)
        e = np.random.default_rng(seeds['copula']).standard_normal((5000, 200))
        ea = np.random.default_rng(seeds['copula_a']).standard_normal((1000, 200))
        for name, spec in SCENARIOS.items():
            if not spec['rho']:
                continue
            data = self.group[name]
            ix = np.arange(200)
            c = spec['rho']**np.abs(ix[:, None]-ix)
            sigma = 2*np.sin(c*np.pi/6)
            np.fill_diagonal(sigma, 1.)
            lower = np.linalg.cholesky(sigma)
            for x, draws in [('x', e[data['train_idx']]), ('xb', e[data['test_idx']]), ('xa', ea)]:
                want = 5*ndtr(draws@lower.T)-2.5
                np.testing.assert_allclose(data[x], want, atol=2e-7, rtol=0)

    def test_moments_and_observed_pearson(self):
        for name, m in self.frozen['scenarios'].items():
            self.assertEqual(m['center'], m['rho']**20)
            self.assertAlmostEqual(m['variance']*m['scale']**2, 2.25, places=13)
            check = m['verification']
            self.assertAlmostEqual(check['mean_x'], 0, delta=.01)
            self.assertAlmostEqual(check['mean_column_variance'], 6.25/3, delta=.01)
            self.assertAlmostEqual(check['mean_f'], 0, delta=.03)
            self.assertAlmostEqual(check['variance_f'], 2.25, delta=.06)
            for h in (1, 2, 5, 10, 20):
                self.assertAlmostEqual(check['pearson'][str(h)], m['rho']**h, delta=.005)
            if m['rho']:
                self.assertLess(m['cholesky_max_abs'], 1e-13)
                self.assertLess(m['pearson_max_abs'], 1e-13)
                self.assertLess(m['variance_delta'], 1e-8)
                if m['rho'] == .75:
                    self.assertAlmostEqual(m['variance'], 3.52830273047, places=9)
            else:
                scale = .7987937314 if m['omega'] == 1 else .7940303203
                self.assertAlmostEqual(m['scale'], scale, places=10)

    def test_invalid_pairing_and_calibration_rejected(self):
        bad = json.loads(json.dumps(self.frozen))
        bad['scenarios'][SMOOTH]['scale'] *= 1.01
        with self.assertRaisesRegex(ValueError, 'calibration'):
            ds.generate_group(self.seed, bad)
        high = 'high_p500_r0_w1'
        broken = dict(self.group)
        for key in ('x', 'b', 'test_idx'):
            broken[high] = dict(self.group[high])
            broken[high][key] = broken[high][key].copy()
            broken[high][key].flat[0] += 1
            with self.assertRaises(ValueError):
                ds._check_group(broken)
