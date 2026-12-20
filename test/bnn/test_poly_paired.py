"""Pairing, matched-cost comparisons and resampling on fabricated scores only."""
import unittest

import numpy as np
import pandas as pd

from experiments.bnn.poly_transfer import paired as p


def case(method, value, seed=1, shape="a", n=100, study="formal", **fields):
    return dict(study=study, shape=shape, n=n, seed=seed, method=method, population_r2=value,
                **fields)


class PairedStudy(unittest.TestCase):
    def test_full_matrix_and_interactions(self):
        vals = {f"N{i}": i*i for i in range(10)}
        vals.update(P1=3, P2=5, P3=14, T2=7, T6=11)
        rows = [case(name, value, seed) for seed in range(1, 11)
                for name, value in vals.items() if seed <= 3 or name[0] != "T"]
        raw, stats = p.build(pd.DataFrame(rows).sample(frac=1, random_state=2))
        counts = raw.groupby("contrast").size()
        self.assertSetEqual(set(counts.index), set(p.CORE+p.CP+p.TIME))
        self.assertTrue((counts[list(p.CORE+p.CP)] == 10).all())
        self.assertTrue((counts[list(p.TIME)] == 3).all())
        x = raw[raw.seed == 1].set_index("contrast").delta_population_r2
        self.assertEqual(x["N2-P2"], -1)
        self.assertEqual(x["N6-P3"], 22)
        self.assertEqual(x["N6-N2-P3+P2"], 23)
        self.assertEqual(x["N5-N3-N4+N1"], (25-9)-(16-1))
        self.assertEqual(x["N9-N7-N8+N1"], (81-49)-(64-1))
        self.assertEqual(x["N2-T2"], -3)
        self.assertEqual(x["N6-T6"], 25)
        self.assertEqual(stats.query("n == 100 and shape == 'a' and contrast == 'N6-T6'")
                         .n_seeds.item(), 3)

    def test_seed_blocks_and_intervals(self):
        rows = []
        delta = np.array([-8., -2., 0., 2., 9.])
        for i in range(len(delta)):
            for shape, effect in (("a", 20.), ("b", -20.)):
                for n, size in ((100, -2.), (2000, 2.)):
                    base = 100*i
                    rows.append(case("N0", base, i, shape, n))
                    rows.append(case("N2", base+effect+size+delta[i], i, shape, n))
        frame = pd.DataFrame(rows)
        raw, stats = p.build(frame)
        a, b = p.build(frame.sample(frac=1, random_state=4))
        pd.testing.assert_frame_equal(raw, a)
        pd.testing.assert_frame_equal(stats, b)
        row = stats.query("shape == 'all' and n == 0").iloc[0]
        self.assertEqual((row.n_pairs, row.n_seeds, row.population_r2_count), (20, 5, 5))
        self.assertAlmostEqual(row.population_r2_mean, delta.mean())
        self.assertEqual(row.population_r2_median, 0.)
        self.assertEqual(row.population_r2_wins, 2)
        # Independent direct resampling of vectors, not shape or sample-size cells.
        sampled = np.random.default_rng(p.BOOT_SEED).choice(delta, size=(10_000, 5))
        np.testing.assert_allclose([row.population_r2_lo, row.population_r2_hi],
                                   np.quantile(sampled.mean(1), [.025, .975]), atol=1e-13)
        self.assertAlmostEqual(stats.query("shape == 'all' and n == 100")
                               .population_r2_mean.item(), delta.mean()-2.)

    def test_missing_estimands_and_directions(self):
        rows = []
        for seed, change in enumerate((-2, -1, 1, 0)):
            rows.append(case("P2", 3+change, seed, fit_s=4+change, fdp=.5+.1*change,
                             exact=change > 0))
            rows.append(case("P1", 3, seed, fit_s=4, fdp=np.nan, exact=np.nan))
            rows.append(case("P3", 4, seed, fit_s=4, fdp=.5, exact=False))
        raw, stats = p.build(pd.DataFrame(rows))
        block = stats.query("n == 100 and shape == 'a'").set_index("contrast")
        r = block.loc["P2-P1"]
        self.assertEqual((r.fit_s_wins, r.population_r2_wins), (2, 1))
        self.assertEqual(r.exact_count, 0)
        self.assertTrue(np.isnan(r.exact_mean) and np.isnan(r.fdp_wins))
        self.assertTrue(raw.query("contrast == 'P2-P1'").delta_fdp.isna().all())
        self.assertEqual(block.loc["P3-P2", "fdp_wins"], 1)
        self.assertAlmostEqual(block.loc["P3-P2", "exact_mean"], -.25)
        with self.assertRaises(ValueError):
            p.build(pd.DataFrame(rows+[rows[0]]))

    def test_development_and_no_oracle_pairing(self):
        methods = ["P1", "P2", "P3", "N0", "N2", "N6", "N3", "N5", "N7", "N9",
                   "N5_train", "N9_train", "P2_B1", "P2_B2", "P3_B1", "P3_B2"]
        methods += [f"P{i}_{v}" for i in (1, 2, 3) for v in ("path", "joint")]
        rows = [case(m, i, study="development") for i, m in enumerate(methods)]
        rows += [case(m, -i, study="oracle") for i, m in enumerate(methods)]
        rows.append(case("N5", 999, seed=2, study="development"))
        rows.append(case("N3", 42, seed=2, shape="b", study="development"))
        raw, _ = p.build(pd.DataFrame(rows))
        self.assertTrue((raw.study == "development").all())
        self.assertTrue((raw.seed == 1).all())
        self.assertTrue(set(p.DEV).issubset(raw.contrast))
        contrast = raw.set_index("contrast").delta_population_r2
        self.assertEqual(contrast["P3_path-P3_joint"], -1)
        self.assertEqual(contrast["N5-N5_train"], -3)
        self.assertEqual(contrast["N9_train-N7"], 3)
        self.assertFalse(set(p.TIME).intersection(raw.contrast))


if __name__ == "__main__":
    unittest.main()
