"""Synthetic tables only. Nothing here is used by the actual training or data generation."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.bnn.msi_bnn import analysis, analysis_stats as stats, selection as choose


def toy(stage, decisions, success=16):
    rows = []
    start = {"confirm": 201, "transfer": 301}.get(stage, 101)
    n = 8 if stage in choose.DEVELOPMENT else 20
    for name, cfg in choose.configs(stage, decisions).items():
        for i in range(2*n):
            for readout in (("natural", "open") if cfg["warmup"] == 2000 else ("natural",)):
                ok = i < success if n == 8 else i % 8 != 0
                score = 0.35 + .01*(i//2) + .02*(i%2)
                if stage in choose.EVALUATION:
                    score += {"old_requ": 0, "old_smooth": .02, "new_requ": .035, "new_smooth": .075}[name]
                rows.append(dict(stage=stage, method=name, seed=start+i//2, rep=i%2+1, readout=readout,
                                 **cfg, success=ok, reason="" if ok else "validation", b_error="",
                                 r2=score, mse=1-score, tp=8, fn=2, fp=3, tpr=.8, fpr=3/190,
                                 first4_recall=1., last6_recall=4/6, h1=10., h2=7.,
                                 dparam=.1, network_density=.105, path_density=.01, no_path=.0,
                                 all_selected=False, empty=False, near_constant=False, nonfinite=False,
                                 train_s=50., actual_train_s=45., peak_gpu_mb=7600.))
    return rows


def generated(success=14, g90=7.):
    decisions = {}
    all_rows = []
    for stage in choose.DEVELOPMENT+choose.EVALUATION:
        rows = toy(stage, decisions, success)
        if stage in choose.DEVELOPMENT:
            decisions[stage] = choose.select(stage, rows, decisions)
            if stage == "s1":
                decisions[stage]["g90"] = g90
        all_rows.extend(rows)
    return all_rows, json.loads(json.dumps(decisions, allow_nan=False))


class FrozenSelection(unittest.TestCase):
    def test_complete_plan(self):
        rows, d = generated(g90=5.)
        cfg = [choose.configs(stage, d) for stage in choose.DEVELOPMENT+choose.EVALUATION]
        self.assertEqual([len(c) for c in cfg], [4, 24, 18, 24, 4, 4])
        self.assertEqual(len(rows), 1440 + 4*16)
        self.assertEqual(len({json.dumps(r, sort_keys=True) for r in cfg[2].values()}), 12)
        self.assertTrue(d["s3"]["g90_duplicates_default"])
        self.assertEqual(cfg[0]["anchor"], cfg[1]["uniform_300_keep"])
        self.assertEqual(cfg[4], cfg[5])
        self.assertEqual(cfg[4]["old_requ"], choose.ORIGINAL)
        self.assertEqual(cfg[4]["old_smooth"]["gate_scale"], cfg[4]["new_smooth"]["gate_scale"])
        self.assertEqual(cfg[4]["new_requ"], dict(cfg[4]["new_smooth"], **choose.REQU))
        self.assertFalse(d["s4"]["selected"]["fallback"])
        with self.assertRaises(ValueError):
            choose.select("confirm", rows, d)

    def test_no_selection_on_ineligible_or_cross_stage(self):
        rows, d = generated(success=0)
        self.assertTrue(d["s4"]["selected"]["fallback"])
        self.assertEqual(d["s4"]["selected"]["config"], choose.ANCHOR)
        self.assertEqual(d["s3"]["branches"]["alternative"]["config"]["network"], "boundary")
        self.assertIsNone(d["s2"]["ranking"][0]["r2"])
        with self.assertRaises(ValueError):
            choose.select("s2", rows, d)
        data = toy("s1", {})
        for faulty in (data[1:], [*data[:-1], data[0]], data+[data[0]]):
            with self.assertRaises(ValueError):
                choose.select("s1", faulty, {})
        data[0]["r2"] = None
        data[0]["b_error"] = "nonfinite_B"
        with self.assertRaises(ValueError):
            choose.select("s1", data, {})

    def test_gate_controls_and_raw_success_ranking(self):
        _, d = generated()
        data = toy("s2", d)
        for r in data:
            r["r2"] = 100. if r["warmup"] == 2000 else .3
            if r["method"] == "uniform_200_keep":
                r.update(success=r["seed"] <= 106, fn=1)  # 12/16 ties against a higher success rate.
            elif r["method"] == "uniform_200_reset":
                r.update(success=r["seed"] <= 105, r2=.95)  # 10/16 falls below 14-2.
            elif r["network"] == "multi" and r["warmup"] == 0:
                r.update(r2=.30000001, fn=7)  # Full-precision mean dominates selection costs.
        result = choose.select("s2", data[::-1], d)
        self.assertEqual(result["branches"]["uniform"]["method"], "uniform_200_keep")
        self.assertEqual(result["branches"]["alternative"]["method"], "multi_0_keep")
        self.assertEqual(len(result["ranking"]), 28)
        self.assertFalse(result["ranking"][0]["eligible"])
        for r in result["ranking"]:
            if r["method"] == "uniform_200_keep":
                self.assertEqual(r["common_n"], 12)
        data = toy("s4", d)
        for r in data:
            if r["gate_type"] == "normalized_requ":
                r["r2"] = 99.
            elif r["gate_scale"] == 3.:
                r.update(r2=1., success=r["seed"] <= 104)
        chosen = choose.select("s4", data, d)["selected"]["config"]
        self.assertEqual(chosen["gate_type"], "smooth_step")
        self.assertNotEqual(chosen["gate_scale"], 3.)

    def test_common_support_and_negative_preserved(self):
        _, d = generated()
        data = toy("s2", d)
        for row in data:
            row["r2"] = -.2
            if row["seed"] == 108:
                row["r2"] = .99
        record = choose.select("s2", data, d)["ranking"][0]
        self.assertAlmostEqual(record["r2"], (-.2*14+.99*2)/16)
        self.assertEqual(record["common_n"], 14)
        self.assertEqual(record["common_datasets"], 7)


class MatchedIntervals(unittest.TestCase):
    def test_whole_dataset_resampling(self):
        values = np.array([0., 1., .2, .4])
        valid = [True, False, True, True]
        w = np.array([[0, 2], [1, 1], [2, 0]])
        center, draws = stats.estimate(values, valid, w)
        self.assertAlmostEqual(center, .2)
        np.testing.assert_allclose(draws, [.3, .2, 0.])
        center, draws = stats.estimate(values, [False, False, True, True], w)
        info = stats.interval(draws, 1)
        self.assertEqual(info["valid"], 2)
        self.assertIsNone(info["lo"])

    def test_own_common_interaction_and_failures(self):
        _, d = generated()
        data = toy("confirm", d)
        for row in data:
            if row["method"] == "new_smooth" and row["seed"] == 201:
                row.update(success=False, r2=None, fp=None, fn=None, path_density=None, nonfinite=True)
        blocks = choose.groups("confirm", data[::-1], d)
        paired, boot = stats.compare("confirm", blocks, stats.counts(20, "confirm"))
        info = {r["contrast"]: r for r in boot if r["metric"] == "r2"}
        self.assertEqual(len(paired), 40*6)
        self.assertAlmostEqual(info["primary"]["common"], .075)
        self.assertAlmostEqual(info["interaction"]["common"], .02)
        self.assertNotAlmostEqual(info["primary"]["own"], .075)
        self.assertAlmostEqual(info["primary"]["common_lo"], .075)
        self.assertEqual(info["primary"]["common_valid"], 5000)
        self.assertEqual(info["primary"]["common_n"], 34)
        self.assertEqual(info["primary"]["common_datasets"], 19)
        self.assertEqual(info["gate_old"]["common_n"], 35)

    def test_invalid_b_keeps_success_denominator(self):
        rows, d = generated()
        b = next(r for r in rows if r["stage"] == "confirm" and r["success"] and r["method"] == "new_smooth")
        b.update(r2=None, mse=None, b_error="nonfinite_B")
        result = analysis.summaries(rows, d)
        r = next(r for r in result["summary"] if r["stage"] == "confirm" and r["method"] == "new_smooth")
        self.assertEqual((r["n"], r["r2_n"], r["b_error_success"]), (35, 34, 1))
        self.assertIsNone(r["r2"])
        self.assertEqual(r["bootstrap_valid"], 0)
        for effect in result["bootstrap"]:
            if (effect["stage"], effect["contrast"], effect["metric"]) == ("confirm", "primary", "r2"):
                self.assertIsNone(effect["own"])
                self.assertIsNone(effect["common"])
                self.assertEqual(effect["common_n"], 35)

    def test_final_outputs_and_sparse_case(self):
        for sparse in (False, True):
            rows, d = generated(success=0 if sparse else 14)
            if sparse:
                for r in rows:
                    r.update(success=False, nonfinite=True, r2=None, mse=None, fp=None, fn=None, path_density=None)
                for s in choose.DEVELOPMENT:
                    d[s].update(choose.select(s, [r for r in rows if r["stage"] == s], d))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)
                analysis.finish(rows, d, path)
                for name in ("summary.csv", "bootstrap.csv", "paired.csv", "runs.csv", "memory.md",
                             "report.md", "merge.md", "paired.png", "sparsity.png", "resources.csv",
                             "selection.csv", "failures.csv", "ranking.csv", "selection_record.json"):
                    self.assertGreater((path/name).stat().st_size, 0)
                self.assertEqual((path/"paired.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                with (path/"summary.csv").open(encoding="utf8", newline="") as file:
                    self.assertEqual(len(list(csv.DictReader(file))), 82)
                text = (path/"report.md").read_text(encoding="utf8")
                self.assertIn("正弦确认", text)
                self.assertIn("乘积混合迁移", text)
                self.assertIn("证据有限" if sparse else "支持成功条件", text)
