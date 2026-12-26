"""CPU regression tests with synthetic vectors only. Never opens a study B set."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.bnn.ablation4 import analysis as a


F = np.array([-1., 1.])


def events(nx=10, h1=10, h2=5):
    g = np.zeros((500, 240), dtype=bool)
    g[:, :nx] = True
    g[:, 200:200+h1] = True
    g[:, 220:220+h2] = True
    return g


SPARSE = events()
FULL = events(200, 20, 20)


def fit(m=2, s=400, **kw):
    return dict(dict(method=m, seed=s, steps=2000, numeric_failure="", train_s=2.5, score_s=.5,
                     a=F, pred_a=F*.5, train_mean=0., b=F, pred_b=F, gates=None if m == 1 else SPARSE),
                **kw)


def grid():
    return [fit(m, s) for m in range(1, 5) for s in range(400, 500)]


class StructureTests(unittest.TestCase):
    def test_hidden_product_within_draw(self):
        for nx in (200, 10, 0):
            for h1, h2, p in ((20, 20, 0.), (0, 5, 100.), (20, 0, 100.), (10, 5, 87.5)):
                r = a.structure(2, events(nx, h1, h2))
                self.assertEqual(r["path_sparsity_pct"], p)
        joint = FULL.copy()
        joint[250:, 200:] = False
        info = a.structure(2, joint)
        self.assertEqual(info["path_sparsity_pct"], 50.)
        self.assertEqual(info["nH1"], 0)  # PIP=0.5 is excluded.
        self.assertFalse(info["no_route"])
        self.assertEqual(info["no_route_rate"], .5)

    def test_recovery_with_structure(self):
        for g, keep in ((FULL, False), (events(200), True), (events(10, 20, 20), True),
                        (events(200, 0, 20), False), (events(0, 20, 20), False),
                        (None, False), (events()[:-1], False)):
            r = a.structure(3, g)
            self.assertEqual(a.category(3, .0001, r) == "kept", keep)
        dense = a.structure(1, None)
        self.assertIsNone(dense["full_open"])
        self.assertIsNone(dense["tpr"])
        self.assertEqual(dense["path_sparsity_pct"], 0.)
        self.assertEqual(a.category(1, .0001, dense), "kept")
        for x in (np.nextafter(0., 1.), .2, .3):
            self.assertEqual(a.category(2, x, a.structure(2, SPARSE)), "kept")
        # All PIPs above .5 with zero jointly all-open draws.
        full = FULL.copy()
        full[np.arange(500), np.arange(500) % 240] = False
        self.assertTrue(a.structure(2, full)["full_open"])
        self.assertEqual(a.structure(2, full)["joint_full_rate"], 0)
        # Each layer occasionally opens, but no draw has a full route.
        mixed = SPARSE.copy()
        mixed[:250, :200] = False
        mixed[250:, 200:220] = False
        self.assertTrue(a.structure(2, mixed)["no_route"])
        mixed[0, 0] = True
        self.assertTrue(a.score(fit(gates=mixed))["keep"])

    def test_invalid_inputs_and_nonpositive(self):
        for pred, r2 in ((-F, -3.), (0*F, 0.)):
            r = a.score(fit(pred_b=pred, gates=FULL))
            self.assertEqual(r["r2"], r2)
            self.assertEqual(r["category"], "nonpositive")
            self.assertTrue(r["failed_recovery"] and r["full_open"])
        self.assertEqual(a.score(fit(b=F*0))["b_error"], "invalid_baseline")
        self.assertFalse(a.score(fit(pred_b=F*np.nan))["scorable"])
        self.assertTrue(a.score(fit(pred_a=F*np.nan))["scorable"])
        self.assertFalse(a.score(fit(steps=100))["scorable"])
        self.assertFalse(a.score(fit(numeric_failure="nonfinite"))["scorable"])
        self.assertTrue(a.validation(fit(pred_a=F*1e-4))["pass_A"])
        self.assertFalse(a.validation(fit(pred_a=F*9.99e-5))["pass_A"])
        self.assertIsNone(a.validation(fit(a=F*0))["q_a"])


class GroupTests(unittest.TestCase):
    def test_keys(self):
        for s, g5, g10 in ((400, 1, 1), (404, 1, 1), (405, 2, 1), (409, 2, 1),
                           (410, 3, 2), (499, 20, 10)):
            self.assertEqual((a.group(s, 5), a.group(s, 10)), (g5, g10))
        for width in (5, 10):
            counts = [sum(a.group(s, width) == i for s in range(400, 500))
                      for i in range(1, 100 // width + 1)]
            self.assertEqual(counts, [width] * len(counts))
        rows = grid()
        with self.assertRaises(ValueError):
            a.select(rows[:-1])
        with self.assertRaises(ValueError):
            a.select(rows + rows[:1])

    def test_a_only_lock(self):
        rows = grid()
        rows[0].update(pred_a=F, pred_b=-F)
        rows[1].update(pred_a=F, pred_b=F)
        for row in rows[5:10]:
            row["pred_a"] = -F
        rows[7]["pred_a"] = 0 * F
        for row in rows[10:15]:
            row["pred_a"] = None
        # A near constant can have a larger Q than a passing competitor.
        rows[15].update(train_mean=100., pred_a=0 * F)
        rows[16].update(pred_a=(.5 + 1e-14) * F)
        chosen = a.select(reversed(rows))
        self.assertEqual(len(chosen), 80)
        self.assertEqual([c["seed"] for c in chosen[:4]], [400, 407, None, 416])
        self.assertEqual(chosen[1]["selection_status"], "all_failed_A")
        self.assertEqual(chosen[2]["selection_status"], "no_scorable_A")
        for r in rows:
            r.update(b=None, pred_b=0*F, gates=None, train_s=float("nan"))
        self.assertEqual(chosen, a.select(rows))
        for r in rows:
            for name in ("b", "pred_b", "gates", "train_s"):
                del r[name]
        self.assertEqual(chosen, a.select(rows))

    def test_strict_denominator_categories_and_partial(self):
        args = [dict(pred_b=-F, gates=FULL), dict(pred_b=F*0), dict(gates=None),
                dict(gates=FULL), dict(gates=events(0)), dict(pred_b=None)]
        rows = [a.score(fit(s=400+i, **kw)) for i, kw in enumerate(args + [{}] * 4)]
        g = a.group_stats(rows)
        self.assertEqual([g[k + "_n"] for k in a.CATEGORIES], [1, 2, 1, 1, 1, 4])
        self.assertIsNone(g["raw_r2"])
        self.assertEqual(g["scorable_r2_n"], 9)
        self.assertEqual(g["kept_r2"], 1.)
        self.assertEqual(g["kept_tpr_n"], 4)
        self.assertEqual(g["bin_04_10"], 4)
        all_fail = a.group_stats([a.score(fit(pred_b=-F)) for i in range(10)])
        self.assertEqual(all_fail["raw_r2"], -3.)
        self.assertEqual(all_fail["kept_n"], 0)
        self.assertIsNone(all_fail["kept_r2"])
        self.assertIsNone(all_fail["drop_min_gain"])
        self.assertEqual(all_fail["total_train_s"], 25.)
        bins = a._partial([dict(r2=v) for v in [.1, .2, .3, .4, 1.]])
        self.assertEqual([bins[k] for k in a.BINS], [1] * 5)
        self.assertAlmostEqual(bins["drop_min_gain"], (.4 - .1) / 4)


class Integration(unittest.TestCase):
    def test_equal_vs_pooled_and_no_replacement(self):
        # The first block retains one R²=.75, the second retains ten R²=1.
        rows = grid()
        for r in rows[:100]:
            r["pred_b"] = F*0
        rows[0]["pred_b"] = .5*F
        for r in rows[10:20]:
            r["pred_b"] = F
        with TemporaryDirectory() as root:
            data = a.summarize(rows, a.select(rows), root)
            d = data["methods"][0]
            self.assertEqual(d["kept_n"], 11)
            self.assertEqual(d["equal_kept_r2_n"], 2)
            self.assertAlmostEqual(d["equal_kept_r2"], .875)
            self.assertAlmostEqual(d["kept_r2"], 10.75 / 11)
            self.assertAlmostEqual(d["equal_raw_r2"], 10.75 / 100)
            self.assertAlmostEqual(d["kept_minus_raw"], (.75 - .075) / 2)
            self.assertAlmostEqual(d["best_minus_group_raw"], (.75 - .15) / 20)
            self.assertEqual(d["best_nonpositive_n"], 17)
            self.assertEqual(d["best_kept_n"], 3)
            self.assertEqual(d["best_r2_n"], 20)

    def test_four_full_tables_and_replay(self):
        rows = grid()
        rows[0].update(pred_b=-F)
        rows[100].update(gates=FULL)
        for r in rows[200:210]:
            r.update(pred_a=F*0, pred_b=-F)
        for r in rows[300:305]:
            r.update(pred_a=None, pred_b=None, gates=None, steps=1, train_s=.1, numeric_failure="test")
        choices = a.select(rows)
        with TemporaryDirectory() as root:
            out = Path(root)
            summary = a.summarize(rows, choices, out)

            def read(name):
                with (out / (name + ".csv")).open(encoding="utf8", newline="") as stream:
                    return list(csv.DictReader(stream))

            self.assertEqual([len(read(n)) for n in ("runs", "best5", "groups10", "paired", "methods")],
                             [400, 80, 40, 8, 4])
            self.assertEqual(len(read("retained")), 383)
            self.assertEqual(len(read("excluded_positive")), 1)
            self.assertEqual(float(read("best5")[0]["r2"]), -3.)
            self.assertEqual(read("best5")[60]["seed"], "")
            self.assertEqual(read("best5")[60]["r2"], "")
            self.assertEqual(read("best5")[40]["selection_status"], "all_failed_A")
            self.assertEqual(read("paired")[0]["tpr_n"], "0")
            self.assertEqual(read("paired")[3]["common_n"], "90")
            self.assertEqual(read("paired")[4]["common_n"], "95")
            self.assertEqual(summary["methods"][3]["train_s"], 2.5)
            self.assertEqual(summary["methods"][2]["equal_kept_r2_n"], 9)
            self.assertEqual(summary["agreement"]["all_same"], 19)
            self.assertEqual(summary, json.loads((out / "summary.json").read_text(encoding="utf8")))
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            a.summarize(reversed(rows), choices, out)
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})
            choices[0]["seed"] = 402
            with self.assertRaisesRegex(ValueError, "lock"):
                a.summarize(rows, choices, out)

    def test_pilot(self):
        rows = [fit(m=m, s=999, steps=16, pred_b=0*F) for m in range(1, 5)]
        with TemporaryDirectory() as root:
            s = a.summarize(rows, a.select(rows, pilot=True), root, pilot=True)
            self.assertTrue(s["pilot"])
            self.assertEqual(s["runs"], 4)
            self.assertEqual(s["methods"][0]["kept_n"], 0)
        with self.assertRaises(ValueError):
            a.select(grid(), pilot=True)
