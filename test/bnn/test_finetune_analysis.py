"""Exercise frozen selection and the CPU report without fitting a model."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from experiments.bnn.finetune import analysis, analysis_report, selection as sel


def stage_rows(stage, decisions, success=lambda cfg, seed, rep: True):
    for method, cfg in sel.configs(stage, decisions).items():
        for seed in range(1,6):
            for rep in range(1,5):
                ok = success(cfg, seed, rep)
                q = rep/10 if ok else -.1
                trace = [dict(step=step, q_a=q, no_path=.05) for step in
                         sorted({200, cfg["warmup"], 500, 1000, 1500, 1750, 2000})]
                yield dict(stage=stage, method=method, key=f"{method}_{seed}_{rep}", **cfg,
                           seed=seed, rep=rep, success=ok, q_a=q, a_sse=10*(1-q), a_baseline=10,
                           reason="" if ok else "not_better_than_train_mean",
                           r2=(.85-.1*rep if rep!=4 else -.1) if ok else None,
                           fn=1, fp=rep, hidden_open=8, train_s=120, trajectory=trace)


def suite(success):
    all_rows, decisions = [], {}
    for stage in sel.STAGES:
        rows = list(stage_rows(stage, decisions, success))
        decisions[stage] = json.loads(json.dumps(sel.select(stage, rows, decisions), allow_nan=False))
        all_rows.extend(rows)
    return all_rows, decisions


class TestFinetuneSelection(unittest.TestCase):
    def test_A_only_and_tie(self):
        block = list(stage_rows("s1", {}))[:4]
        block[2]["q_a"] = block[3]["q_a"]
        block[0].update(success=False, q_a=.85)
        self.assertIs(sel.best_of_four(block)[1], block[2])
        block[2].update(r2=None, b_error=True)
        self.assertIs(sel.best_of_four(block)[1], block[2])
        stats = sel.summarize("s1", "test", dict(mlp=[20,20]), block, 0)
        self.assertEqual((stats["n"], stats["coverage"], stats["best_r2"]), (3,1,None))

    def test_coverage_and_ties(self):
        rows = list(stage_rows("s1", {}))
        base = sel.select("s1", rows, {})["ranking"][0]
        def score(d):
            return dict(base, coverage=len(d), best_r2=sel.average(d.values()),
                        best_by_seed=[dict(seed=s, r2=v) for s,v in d.items()])
        high = score({1:.9})
        low = score({1:.1,2:.1})
        a = dict(score({1:.25, 2:.25, 3:.25}), best_fn=0)
        b = dict(score({1:.5, 2:.25, 4:0.}), best_fn=1)
        ranked = sel.ranked([high, low, a, b])
        self.assertEqual([r["coverage"] for r in ranked], [3,3,2,1])
        self.assertEqual((ranked[0]["best_fn"], ranked[0]["tied_seeds"]), (1,[1,2]))
        for key in ("best_fn", "best_fp", "best_hidden_open", "train_s", "order"):
            rival = dict(a, **{key:a[key]+1})
            self.assertEqual(sel.ranked([rival,a])[0][key], a[key])

    def test_missing_or_inconsistent(self):
        rows = list(stage_rows("s1", {}))
        for bad in (rows[:-1], rows+[rows[0]], [dict(rows[0], q_a=.2)]+rows[1:]):
            with self.assertRaises(ValueError):
                sel.select("s1", bad, {})

    def test_independent_branches(self):
        rows, choices = suite(lambda cfg,seed,rep: len(cfg["mlp"])==3 and cfg["G"]==5
                              and seed<=2 and rep==1)
        self.assertEqual(len(choices["s1"]["selected"]), 1)
        self.assertTrue(choices["s1"]["selected"][0]["limited"])
        self.assertEqual(len(choices["s2"]["selected"]), 1)
        self.assertEqual(len(choices["s2"]["blocked"]), 2)
        self.assertEqual(len(sel.configs("s3", choices)),18)
        self.assertTrue(choices["s3"]["overall"]["limited"])
        tables = analysis.summaries(rows, choices)
        self.assertEqual(len(tables["summary"]), 24+6+17)
        self.assertFalse(any(r["contrast"]=="clipping" for r in tables["contrasts"]))

    def test_fixed_reference_even_if_failed(self):
        rows, choices = suite(lambda cfg,seed,rep: cfg["G"]!=5)
        self.assertEqual(len(rows), 2240)
        self.assertEqual([r["n"] for r in choices["s2"]["selected"]], [0,20,0,20])
        self.assertNotEqual(choices["s3"]["overall"]["config"]["G"],5)

    def test_reuse_consistency(self):
        rows, choices = suite(lambda *args: True)
        reused = next(r for r in rows if r["stage"]=="s2")
        reused["trajectory"][0]["q_a"] = -.4
        with self.assertRaisesRegex(ValueError, "Changed reused"):
            analysis.summaries(rows, choices)

    def test_few_successes_and_disjoint_pairing(self):
        # Three successes can outrank 20. Two nearly perfect covered datasets cannot.
        rows = list(stage_rows("s1", {}))
        for i, row in enumerate(rows):
            if i < 40:
                row["success"] = row["rep"]==1 and row["seed"]<= (3 if i < 20 else 2)
                row["r2"] = .8 if i < 20 else .99
        winner = sel.select("s1", rows, {})["selected"][0]
        self.assertEqual((winner["n"], winner["coverage"]), (3,3))
        self.assertAlmostEqual(winner["best_r2"],.8)
        by_seed = {"A":{1:dict(r2=.1), 3:dict(r2=.2)}, "B":{3:dict(r2=.8),4:dict(r2=.9)},
                   "C":{5:dict(r2=.5)}}
        ab, ac, bc = analysis._pairs(by_seed)
        self.assertEqual(ab["seeds"], [3])
        self.assertAlmostEqual(ab["delta_r2"], -.6)
        self.assertIsNone(ac["delta_r2"])
        self.assertIsNone(bc["delta_r2"])

    def test_trajectory_examples(self):
        rows = list(stage_rows("s1", {}))[:4]
        rows[0]["trajectory"][-1]["q_a"] += .1
        rows[2]["trajectory"][-1]["q_a"] -= .2
        rows[3]["trajectory"][-1]["no_path"] = 1
        self.assertEqual(set(analysis_report.examples(rows)), set(analysis_report.PATTERN))


class TestFinetuneReport(unittest.TestCase):
    def verify_report(self, success):
        rows, choices = suite(success)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            analysis.finish(rows, choices, out)
            self.assertTrue((out/"memory.md").exists())
            self.assertTrue((out/"merge.md").exists())
            self.assertEqual(len(list(out.glob("*.png"))),5)
            self.assertEqual(json.loads((out/"selection_record.json").read_text("utf8")), choices)
            report = (out/"report.md").read_text("utf8")
            tables = {}
            for path in out.glob("*.csv"):
                with path.open(encoding="utf8", newline="") as f:
                    tables[path.stem] = list(csv.DictReader(f))
        return tables, report, choices

    def test_normal(self):
        tables, report, choices = self.verify_report(lambda *args: True)
        self.assertEqual([len(choices[s]["ranking"]) for s in sel.STAGES], [24,16,72])
        self.assertIn("104 种配置、2080 次去重拟合", report)
        self.assertEqual(len(tables["ranking"]),112)
        self.assertEqual(len(tables["summary"]),104)
        self.assertEqual(len(tables["paired"]),5356)
        self.assertEqual(len(tables["best_of_4"]),520)
        self.assertEqual(len(tables["runs"]),2080)
        self.assertEqual(len({r["key"] for r in tables["runs"]}),2080)
        self.assertEqual(len(tables["trajectory"]),2080*6+48*20)
        self.assertTrue(all(r["rep"]=="4" and float(r["r2"])<0 for r in tables["best_of_4"]))
        self.assertTrue(all(float(r["success_r2"])>0 and float(r["best_r2"])<0
                            for r in tables["summary"]))
        self.assertEqual(sum(r["contrast"]=="clipping_x_lr" for r in tables["contrasts"]),30)
        self.assertFalse(tables["failures"])

    def test_all_failed(self):
        tables, report, choices = self.verify_report(lambda *args: False)
        self.assertFalse(any(d["selected"] for d in choices.values()))
        self.assertIsNone(choices["s3"]["overall"])
        self.assertIn("无法推荐独立确认配方", report)
        self.assertEqual(len(tables["summary"]),24)
        self.assertEqual(len(tables["failures"]),480)
        self.assertTrue(all(not r["rep"] for r in tables["best_of_4"]))
        self.assertTrue(all(not r["best_r2"] for r in tables["summary"]))
