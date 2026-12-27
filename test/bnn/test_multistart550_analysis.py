"""Synthetic A/B disagreements and outcome checks. No study files are opened."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import numpy as np

from experiments.bnn.multistart550 import analysis as a, stats
from experiments.bnn.multistart550.protocol import SCENARIOS, STEPS, tasks


F = np.tile(np.array([-1., 1.]), 500)


def gates(p=200, support=range(10)):
    g = np.zeros((500, p+40), dtype=bool)
    g[:, list(support)] = True
    g[:, p:p+10] = True
    g[:, p+20:p+25] = True
    return g


def grid(pilot=False):
    events = {name: gates(c["p"], c["support"]) for name, c in SCENARIOS.items()}
    checkpoints = (0, 8, 9, 16) if pilot else STEPS
    return [dict(t, steps=checkpoints[-1], train_mean=0., numeric_failure="",
                 train_s=2., diag_s=.4, score_s=.1, wall_s=3., a=F, b=F, pred_a=F*.5,
                 pred_b=F, gates=None if t["method"] == 1 else events[t["scenario"]],
                 diagnostics=[dict(step=s, path_rate=1., a_mse=1., train_mse=1.,
                                   init_xmu_var=1. + t["r"], forced_a_r2=.1, a_r2=-.1)
                              for s in checkpoints]) for t in tasks(pilot)]


class Decisions(unittest.TestCase):
    def test_grid(self):
        rows = grid()
        self.assertEqual(len(set(map(a._key, rows))), 550)
        choices = a.select(reversed(rows))
        by_key = stats.groups(choices, "scenario", "method", "d")
        self.assertEqual(len(by_key), 110)
        self.assertEqual(len(choices), 3410)
        self.assertEqual(choices, json.loads(json.dumps(choices, allow_nan=False)))
        for block in by_key.values():
            self.assertEqual(Counter(t["k"] for t in block), {1: 5, 2: 10, 3: 10, 4: 5, 5: 1})
            self.assertEqual(len({t["subset"] for t in block}), 31)
        for bad in (rows[:-1], [*rows, rows[0]], [dict(rows[0], p=500), *rows[1:]]):
            with self.assertRaises(ValueError):
                a.select(bad)

    def test_mse_ignores_pass_b_and_gates(self):
        rows = grid()
        rows[0].update(pred_a=F, pred_b=-F)
        rows[1].update(pred_a=F, pred_b=F)
        for t in rows[5:10]:
            t["pred_a"] = -F
        rows[7]["pred_a"] = 0 * F
        for t in rows[10:15]:
            t["pred_a"] = F * np.nan
        for t in rows[15:20]:
            t.update(train_mean=10., pred_a=-F)
        rows[15]["pred_a"] = 0*F  # Fails the legacy SD test yet has lower MSE.
        rows[21]["pred_a"] = (0.5 + 1.e-14)*F
        decisions = a.select(rows)
        winners = [c for c in decisions if c["k"] == 5]
        self.assertEqual([c["r"] for c in winners[:5]], [0, 2, None, 0, 1])
        self.assertEqual([c["selection_status"] for c in winners[:4]],
                         ["passed_A", "all_failed_A", "no_scorable_A", "selected_failed_A"])
        for t in rows:
            t.update(b=F*0, pred_b=None, gates=None, train_s=np.nan)
        self.assertEqual(decisions, a.select(reversed(rows)))
        for t in rows:
            for name in ("b", "pred_b", "gates", "train_s", "diagnostics"):
                del t[name]
        self.assertEqual(decisions, a.select(rows))
        self.assertEqual(a.validation(dict(rows[0], train_mean=None))["mse_a"], 0.)
        self.assertIsNone(a.validation(dict(rows[0], steps=1999))["mse_a"])


class Outcomes(unittest.TestCase):
    def test_structure(self):
        g = gates()
        g[:250, 200:], g[250:, 200:] = True, False
        f = a.structure(2, g, 200, range(10))
        self.assertEqual(f["path_sparsity_pct"], 50.)
        self.assertEqual((f["nH1"], f["nH2"], f["path_rate"]), (0, 0, .5))
        self.assertFalse(f["no_route"])
        g[:250, :200] = False
        self.assertTrue(a.structure(2, g, 200, range(10))["no_route"])
        g[0, 0] = True
        self.assertFalse(a.structure(2, g, 200, range(10))["no_route"])
        for size in (200, 500, 1000, 4000):
            g = gates(size)
            g[:, -41] = True
            f = a.structure(4, g, size, range(10))
            self.assertEqual((f["tp"], f["fp"], f["tn"], f["fn"]), (10, 1, size-11, 0))
            self.assertEqual((f["fpr"], f["fdp"]), (1/(size-10), 1/11))
        g = gates(support=range(9, 190, 20))
        self.assertTrue(a.structure(4, g, 200, range(9, 190, 20))["exact"])
        self.assertFalse(a.structure(4, g, 200, range(10))["exact"])
        self.assertIsNone(a.structure(4, None, 200, range(10))["fpr"])

    def test_categories(self):
        dense, sparse = grid()[::50][:2]
        row = a.score(dense)
        self.assertEqual(row["path_sparsity_pct"], 0.)
        self.assertIsNone(row["tpr"])
        self.assertTrue(row["success"])
        self.assertEqual(a.score(dict(sparse, gates=None))["category"], "missing_structure")
        self.assertTrue(a.score(dict(sparse, gates=None))["missing"])
        full = np.ones((500, 240), bool)
        full[np.arange(500), np.arange(500) % 240] = False
        full_flags = a.structure(2, full, 200, range(10))
        self.assertEqual(full_flags["joint_full_rate"], 0.)
        self.assertEqual(a.category(2, .0001, full_flags), "full_open")
        self.assertEqual(a.category(2, 0., full_flags), "nonpositive")
        self.assertEqual(a.score(dict(sparse, gates=np.zeros_like(full)))["category"], "no_route")
        for sl in (slice(0, 200), slice(200, 240)):
            g = gates()
            g[:, sl] = True
            for r2 in (.0001, .2, .3):
                self.assertEqual(a.category(2, r2, a.structure(2, g, 200, range(10))), "success")
        self.assertIsNone(a.score(dict(sparse, b=0*F))["r2"])
        self.assertTrue(a.score(dict(sparse, pred_a=None))["scorable"])

    def test_failures_and_denominators(self):
        sparse = grid()[50]
        mods = [dict(gates=None), dict(gates=np.ones((500, 240), bool)),
                dict(gates=np.zeros((500, 240), bool)), dict(pred_b=-F), dict(pred_b=None),
                dict(numeric_failure="nonfinite", steps=5, train_s=.25)]
        records = [a.score(dict(sparse, **d)) for d in mods + [{}]*4]
        result = stats.aggregate(records)
        self.assertEqual([result[k + "_n"] for k in stats.CATEGORIES], [2, 1, 1, 1, 1, 4])
        self.assertEqual([result[k + "_n"] for k in stats.STATUS], [4, 4, 2])
        self.assertEqual(result["sum_train_s"], 18.25)
        self.assertIsNone(result["strict_r2"])
        self.assertEqual(result["r2"], .5)
        self.assertEqual(result["r2_n"], 8)
        self.assertEqual(result["success_r2"], 1.)
        self.assertEqual(result["tpr_n"], 7)
        self.assertEqual(result["failure_rate"], .4)


class Integration(unittest.TestCase):
    def test_rebuild_formal(self):
        rows = grid()
        rows[0]["pred_b"] = -F
        rows[5]["pred_b"] = None
        for t in rows[10:15]:
            t.update(steps=1, numeric_failure="nonfinite", diagnostics=t["diagnostics"][:1],
                     train_s=.1, wall_s=.7, pred_a=None, pred_b=None)
        for t in rows[15:20]:
            t.update(pred_b=-F)
        # Paired means use the intersection on each dataset.
        rows[50].update(pred_b=-F)
        rows[51].update(pred_b=F*.5)
        rows[100].update(pred_b=F*.5)
        rows[101].update(pred_b=-F)
        t = next(r for r in rows if r["rho"] == .25)
        t["gates"] = t["gates"].copy()
        t["gates"][:, 9], t["gates"][:, 8] = False, True
        decisions = a.select(rows)
        with TemporaryDirectory() as temp:
            path = Path(temp)

            def read(name):
                with (path / (name + ".csv")).open(encoding="utf8", newline="") as f:
                    return list(csv.DictReader(f))

            def hashes():
                return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in path.iterdir()}

            result = a.summarize(rows, decisions, path)
            self.assertEqual(result, json.loads((path / "summary.json").read_text(encoding="utf8")))
            self.assertEqual([len(read(name)) for name in ("runs", "best5", "best_of_k", "checkpoints",
                                                         "initialization", "k_by_data", "k_summary", "paired")],
                             [550, 110, 3410, 7700, 550, 550, 55, 60])
            self.assertEqual(read("checkpoints")[141]["absent_reason"], "nonfinite")
            self.assertEqual(read("proxies")[0]["replaced"], "True")
            self.assertEqual(read("fp_distance")[0]["fp"], "1")
            wins = read("best5")
            self.assertEqual((wins[0]["r2"], wins[0]["missed_success"]), ("-3.0", "True"))
            self.assertEqual((wins[1]["r"], wins[1]["r2"], wins[1]["missing"]), ("0", "", "True"))
            self.assertEqual((wins[2]["r"], wins[2]["failure"]), ("", "True"))
            self.assertAlmostEqual(float(wins[2]["total_train_s"]), .5)
            self.assertEqual((wins[3]["r2"], wins[3]["any_success"]), ("-3.0", "False"))
            paired = next(r for r in read("paired") if r["contrast"] == "3-2" and
                          r["mode"] == "single" and r["sample"] == "both_success")
            self.assertEqual((paired["r2_n"], paired["delta_r2"]), ("48", "0.0"))
            for row in read("k_summary"):
                if row["k"] not in ("1", "5"):
                    continue
                main = next(t for t in result["methods"] if t["scenario"] == row["scenario"] and
                            t["method"] == int(row["method"]) and
                            t["mode"] == ("single" if row["k"] == "1" else "selected"))
                for metric in ("failure_rate", "success_rate", "wall_s", "r2"):
                    name = "equal_r2" if metric == "r2" and row["k"] == "1" else metric
                    self.assertAlmostEqual(float(row[metric]), main[name])
            ElementTree.parse(path / "best_of_k.svg")
            before = hashes()
            a.summarize(reversed(rows), decisions, path)
            self.assertEqual(before, hashes())
            decisions[0]["r"] = 4
            with self.assertRaisesRegex(ValueError, "lock"):
                a.summarize(rows, decisions, path)

    def test_pilot(self):
        rows = grid(True)
        with TemporaryDirectory() as tmp:
            locks = a.select(rows, True)
            result = a.summarize(rows, locks, tmp, True)
            self.assertEqual([result[x] for x in ("runs", "best5", "best_of_k")], [7, 7, 7])
            self.assertEqual(result["tables"]["checkpoints"], 28)
            rows[0]["diagnostics"].pop()
            with self.assertRaisesRegex(ValueError, "diagnostics"):
                a.summarize(rows, locks, tmp, True)
