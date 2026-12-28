"""Post-lock checks on synthetic arrays. These tests never read the study directory."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.bnn.depth_tuning import analysis, design as d, stats, selection


F = np.tile([-1., 1.], 500)


def fit(cfg, seed, r, end=2000, cohort="confirm"):
    t = d.task(cfg, seed, r, end, cohort)
    gates = np.ones((500, cfg["p"]+sum(cfg["hidden"])), dtype=bool)
    gates[:, 10:cfg["p"]] = False
    diag = [dict(step=s, train_mse=1., a_mse=1.5, a_r2=.1, train_r2=.4,
                 path_rate=float(s > 0), w1_xmu_var=3.+r, w1_flow_draw_sd=.1)
            for s in (0, cfg["warmup"], cfg["warmup"]+75, 500, end)]
    return dict(t, b=F, pred_b=.5*F, components=np.stack((F, F, 2*F), axis=1), gates=gates,
                steps=end, numeric_failure="", mse_a=1.+r, a_sd=.2, q_a=.3, a_r2=.3,
                train_s=2., score_s=.1, diag_s=.5, wall_s=5., attempt_s=5.5,
                replay_s=float(end>2000), replay_steps=2000 if end>2000 else 0,
                diagnostics=diag, stage="long" if end>2000 else cohort, run_id="test", revision="test")


class DynamicPaths(unittest.TestCase):
    def test_joint_events(self):
        for p in (200, 1000, 4000):
            for h in ((20,40), (20,20,20), (40,40,40), (64,64)):
                g = np.ones((500, p+sum(h)), dtype=bool)
                def analyze():
                    return analysis.structure(g, p, h)
                q = analyze()
                self.assertEqual(q["path_max"], np.prod(h))
                self.assertEqual(q["path_mean"], q["path_max"])
                self.assertEqual(q["path_sparsity_pct"], 0.)
                self.assertTrue(q["full_open"])
                self.assertEqual(q["edges_mean"], q["edges_pruned_mean"])
                g[:, :p] = False
                self.assertTrue(analyze()["no_route"])
                self.assertEqual(analyze()["path_sparsity_pct"], 0.)
                g[:, :10] = True
                g[:, -h[-1]:] = False  # for depth three, close only H3
                q = analyze()
                self.assertTrue(q["no_route"])
                self.assertEqual(q["path_sparsity_pct"], 100.)
                self.assertTrue(q["any_hidden_zero"])
                self.assertFalse(q["all_hidden_zero"])
                self.assertEqual((q["tp"],q["tn"],q["fp"],q["fn"]), (10,p-10,0,0))
                g[:250,p:], g[250:,p:] = True, False
                q = analyze()
                self.assertTrue(q["all_hidden_zero"])  # PIP exactly 0.5
                self.assertEqual((q["path_sparsity_pct"],q["path_rate"]), (50., .5))
                # Two draws' marginal means are unchanged, but never have a joint route.
                g[:250,-h[-1]:], g[250:,-h[-1]:] = False, True
                self.assertEqual(analyze()["path_sparsity_pct"], 100.)

    def test_categories_and_tiny_positive(self):
        row = fit(d.config(d.OSC),7300,0)
        g = row["gates"].copy()
        g[6:,200:] = False
        tiny = analysis.score(dict(row, gates=g, pred_b=8.2e-6*F, a_sd=0.))
        self.assertTrue(tiny["success"] and tiny["path_lt10"] and tiny["a_near_constant"])
        self.assertEqual(tiny["path_rate"], .012)
        self.assertAlmostEqual(tiny["r2"], .0000164, places=8)
        self.assertEqual(analysis.score(row)["beta_9_10"], .25)
        self.assertIsNone(analysis.score(dict(row, b=np.full(1000,.1)))["r2"])
        changes = [dict(b=0*F), dict(pred_b=-F,gates=None), dict(gates=None),
                   dict(gates=np.ones_like(g)), dict(gates=np.zeros_like(g)), {}]
        self.assertEqual(tuple(analysis.score(dict(row,**r))["category"] for r in changes),
                         stats.CATEGORIES)
        self.assertIsNone(analysis.score(dict(row, steps=5, numeric_failure="bad"))["r2"])
        g[6:,200:] = True
        g[:,9] = False
        g[:,10] = True
        z = analysis.structure(g,200,[20,20])
        self.assertEqual((z["tp"],z["fn"],z["tn"],z["fp"]), (9,1,189,1))
        self.assertFalse(z["both_9_10"])
        self.assertEqual(z["fpr"],1/190)
        self.assertEqual(z["recall6"],5/6)
        self.assertEqual(z["fdp"],.1)
        self.assertFalse(analysis.structure(g[:10],200,[20,20])["structure_valid"])


class PostLock(unittest.TestCase):
    def test_rebuild(self):
        cfgs = [d.config(d.OSC,h) for h in ((20,40), (20,20,20))]
        rows = [fit(c, seed, r) for c in cfgs for seed in (7300,7310) for r in range(5)]
        refs = [selection._ref(c,"matched"+str(i+2),cohort="confirm") for i,c in enumerate(cfgs)]
        plans = {"final":dict(frozen=refs)}
        rows[0].update(a_sd=0., pred_b=-F)  # A selects a near constant despite better B alternatives
        rows[1].update(mse_a=1.)
        for row in rows[5:10]:
            row.update(mse_a=None, numeric_failure="nan", steps=10, gates=None)
        rows[10].update(pred_b=F)
        rows[15].update(pred_b=None)
        choices = selection.choose(rows)
        with TemporaryDirectory() as folder:
            out = Path(folder)
            def read(name):
                with (out/(name+".csv")).open(encoding="utf8", newline="") as file:
                    return list(csv.DictReader(file))

            def hashes():
                return {p.name:hashlib.sha256(p.read_bytes()).digest() for p in out.iterdir()}

            result = analysis.summarize(rows, choices, plans, out)
            self.assertEqual(result["tables"]["subsets"], 4*31)
            self.assertEqual(json.loads((out/"summary.json").read_text(encoding="utf8")), result)
            self.assertEqual(result["numeric_failures"], 5)
            best = {(r["hidden"],int(r["data_seed"])):r for r in read("best5")}
            self.assertEqual(best["20x40",7300]["r2"], "-3.0")
            self.assertEqual(best["20x40",7300]["missed_success"], "True")
            self.assertEqual(best["20x40",7310]["b_error"], "no_scorable_A")
            self.assertEqual(best["20x40",7310]["total_attempt_s"], "27.5")
            self.assertEqual(best["20x20x20",7310]["unknown_with_success"], "True")
            self.assertEqual(best["20x20x20",7310]["r2"], "")
            contrast = next(r for r in read("paired") if r["mode"] == "best5" and r["sample"] == "all")
            self.assertEqual(contrast["delta_r2"], "4.0")
            self.assertEqual(contrast["r2_n_data"], "1")
            self.assertEqual(contrast["common_success_data"], "0")
            with gzip.open(out/"inclusion.csv.gz","rt",encoding="utf8") as file:
                items = list(csv.DictReader(file))
                self.assertEqual(len(items),20)
                self.assertEqual(max(len(t["pip"].split()) for t in items),260)
            old = hashes()
            analysis.summarize(reversed(rows),choices,plans,out)
            self.assertEqual(old,hashes())
            choices[0]["r"] = 3
            with self.assertRaises(ValueError):
                analysis.summarize(rows,choices,plans,out)

    def test_pairs_by_dataset(self):
        cfgs = [d.config(d.OSC,h) for h in ((20,40), (20,20,20))]
        refs = [selection._ref(c,"matched"+str(i+2),cohort="confirm") for i,c in enumerate(cfgs)]
        raw = [fit(c, seed, r) for c in cfgs for seed in (7300,7310) for r in range(5)]
        for t in raw[10:15]:
            t.update(pred_b=F)
        for t in raw[15:]:
            t.update(pred_b=None if t["r"] else 0*F)
        runs = [analysis.score(t) for t in raw]
        best,_ = stats.select_locked(runs, stats.verify(raw,selection.choose(raw),{}))
        pairs,_ = stats.paired(runs,best,{"final":{"frozen":refs}})
        self.assertEqual(pairs[0]["r2_n"],6)
        self.assertEqual(pairs[0]["delta_r2"],(.25-.75)/2)
        self.assertEqual(pairs[0]["common_success"],5)
        self.assertEqual(pairs[0]["common_success_data"],1)
        self.assertEqual(pairs[1]["delta_r2"],.25)
        self.assertEqual((pairs[0]["r2_lo"],pairs[0]["r2_hi"]),(-.75,.25))

    def test_cumulative_time_and_short(self):
        cfg = d.config(d.HIGH,lr=1e-5)
        starts = [fit(cfg,7200,r,end,"dev") for end in (2000,4000,8000) for r in range(5)]
        starts.extend(fit(d.config(d.SCALE),7400,r,300,"short") for r in range(5))
        runs = [analysis.score(t) for t in starts]
        plans = {"final":{"tasks":starts}}
        choices = selection.choose(starts)
        best,_ = stats.select_locked(runs, stats.verify(starts,choices,plans))
        self.assertIsNone(best[-1]["success"])
        self.assertEqual(len(stats.summaries(runs,best)[0]), 6)
        stages = stats.cumulative_costs(runs,plans)
        self.assertEqual(runs[10]["attempt_s"],3*5.5)
        self.assertEqual(runs[10]["replay_s"],2.)
        self.assertEqual(sum(x["attempt_s"] for x in stages),20*5.5)
        self.assertEqual(sum(x["steps"] for x in stages),5*(8000+300))
        with self.assertRaises(ValueError):
            stats.verify(starts[:-5],choices,plans)
        with self.assertRaises(ValueError):
            stats.verify(starts,choices,{"final":{"tasks":starts[:-1]}})
