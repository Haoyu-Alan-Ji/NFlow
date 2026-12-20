"""Case pairing, bootstrap units, fallback handling and summary regeneration."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.bnn.component_transfer import base as c, tables as t


def example():
    rows = []
    for shape, n in (("square", 100), ("product", 100), ("square", 2000)):
        for seed in (811, 812, 813):
            baseline = .2 + .01*(seed-811)
            fallback = int(seed == 812 and shape == "product")
            for width in (20, 64):
                ordinary = baseline + .1*(width == 64)
                inc = .2*(seed-812) + .08*(shape == "square") + .02*(width == 64)
                if fallback:
                    inc = 0.
                values = dict(plain=ordinary, total=ordinary-.02, total_hold=ordinary-.01,
                              component=ordinary+.03, component_hold=ordinary+inc)
                if width == 20:
                    values["teacher"] = .8
                for name, v in values.items():
                    rows.append(dict(study="development", shape=shape, n=n, seed=seed,
                                     width=width if name != "teacher" else 0, method=name,
                                     population_r2=v, start_population_r2=v/2,
                                     final_minus_start=v/2, fallback=fallback, failed=0,
                                     fit_s=8., actual_s=3., peak_mb=120., near_constant=False,
                                     **{k: v for k in t.DIFFERENCES[1:]}))
    return pd.DataFrame(rows)


class ComponentTableTests(unittest.TestCase):
    def test_case_signs_and_interactions(self):
        fits = example()
        d = t.differences(fits)
        self.assertFalse(d.duplicated(t.KEYS+["width", "contrast"]).any())
        part = d[(d.seed == 811) & (d["shape"] == "square") & (d.n == 100)]
        w20 = part[part.width == 20].set_index("contrast").population_r2
        w64 = part[part.width == 64].set_index("contrast").population_r2
        self.assertAlmostEqual(w20["component_hold-plain"], -.12)
        self.assertAlmostEqual(w20["component_hold-teacher"], -.72)
        self.assertAlmostEqual(w20["component_hold-start"], .04)
        self.assertAlmostEqual(w20["component_hold-component-total_hold+total"], -.16)
        self.assertAlmostEqual(w64["plain_w64-plain_w20"], .1)
        self.assertAlmostEqual(w64["component_hold_w64-component_hold_w20"], .12)
        self.assertAlmostEqual(w64["component_hold_w64-plain_w64-component_hold_w20+plain_w20"], .02)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            t.differences(pd.concat([fits, fits.iloc[:1]]))

    def test_bootstrap_after_within_seed_pooling(self):
        fits = example()
        scores = t.contrasts(fits.sample(frac=1., random_state=5))
        pooled = scores[(scores.contrast == "component_hold-plain") & (scores.width == 20) &
                        (scores.n == 0) & (scores["shape"] == "all")].set_index("sample")
        for label, n_pairs, middle in (("all", 9, .16/3), ("nonconstant", 8, .08)):
            expected = np.array([-.2+.16/3, middle, .2+.16/3])
            index = np.random.default_rng(c.BOOT).integers(3, size=(10_000, 3))
            lo, hi = np.quantile(expected[index].mean(1), [.025, .975])
            row = pooled.loc[label]
            self.assertEqual(row.n_seeds, 3)
            self.assertEqual(row.n_pairs, n_pairs)
            self.assertAlmostEqual(row.population_r2_mean, expected.mean())
            self.assertAlmostEqual(row.population_r2_median, expected[1])
            self.assertEqual(row.population_r2_wins, 2)
            self.assertEqual(row.false_pair_error_wins, 1)
            self.assertAlmostEqual(row.population_r2_lo, lo)
            self.assertAlmostEqual(row.population_r2_hi, hi)
        overall = t.summary(fits)
        row = overall[(overall["shape"] == "all") & (overall.n == 0) &
                      (overall.width == 20) & (overall.method == "plain")].iloc[0]
        self.assertEqual((row.n_seeds, row.n_cases, row.fallback), (3, 9, 1))
        self.assertAlmostEqual(row.population_r2_mean, .21)
        costs = t.costs(fits)
        self.assertEqual(costs.fit_s_sum.sum(), len(fits)*8)
        self.assertEqual(costs.actual_s_sum.sum(), len(fits)*3)

    def test_failures_and_absent_nonconstant_cases(self):
        data = example()
        data.loc[data["shape"] == "product", "fallback"] = 1
        bad = (data.seed == 811) & (data.width == 20) & (data.method == "component_hold")
        data.loc[bad, "population_r2"] = np.nan
        data.loc[bad, "failed"] = 1
        out = t.contrasts(data)
        cell = out[(out["shape"] == "product") & (out.width == 20) & (out.n == 100) &
                   (out.contrast == "component_hold-plain")].set_index("sample")
        self.assertEqual(cell.loc["all", "n_pairs"], 2)
        self.assertEqual(cell.loc["all", "n_cases"], 3)
        self.assertEqual(cell.loc["nonconstant", "n_pairs"], 0)
        self.assertTrue(np.isnan(cell.loc["nonconstant", "population_r2_mean"]))

    def test_reload_only_score_archives(self):
        case = ("development", "mixed", 811, 100)
        def score(raw):
            value = raw["value"]
            summary = dict(population_r2=value, points_each=16384, sobol_seed=1,
                           near_constant=False)
            groups = [dict(component=j, d=0, kind="linear", j=j, k=-1, gain=value/8,
                           normalized_gain=value, delta=.125) for j in range(1, 9)]
            return summary, [], groups, []

        with TemporaryDirectory() as tmp, patch.object(c, "DATA", Path(tmp)), \
                patch.object(c, "cases", return_value=[case]), patch.object(t.evaluate, "rows", score):
            folder = c.folder(case)/"scores"
            c.save(folder/"teacher.npz", info=json.dumps(dict(fallback=True)), value=.7)
            for name in ("plain", "component_hold"):
                c.save(folder/"w20"/(name+"_start.npz"), value=.5, c6=np.zeros(2))
                c.save(folder/"w20"/(name+".npz"), info=json.dumps(dict(fallback=False)),
                       value=.6, c6=np.zeros(2), dyn_step=[0, 100, 200, 1000], dyn_diagnostic_s=1.,
                       dyn_teacher_mean_mse=np.ones(4), dyn_predictive_variance=np.ones(4),
                       dyn_teacher_draw_mse=2*np.ones(4))
            fits, steps, mixed = t.read(["development"])
            self.assertEqual((len(fits), len(steps), len(mixed)), (3, 8, 24))
            np.testing.assert_array_equal(fits.fallback, 1)
            np.testing.assert_allclose(fits.loc[fits.width == 20, "final_minus_start"], .1)
            np.testing.assert_allclose(mixed.teacher_normalized_gain, .7)


if __name__ == "__main__":
    unittest.main()
