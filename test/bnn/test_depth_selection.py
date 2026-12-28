"""Full staged simulations with synthetic A records, including the maximum budget."""
import json
import math
import unittest
from collections import Counter

from experiments.bnn.depth_tuning import design as d, selection as sel


def synthetic(t):
    c, end = t["config"], t["endpoint"]
    depth = len(c["hidden"])
    wide = c["hidden"] == ([64, 64] if c["scenario"] == d.OSC and depth == 2 else [40] * depth)
    # Promote different widths by depth. The best 2k configurations cannot be lengthened.
    q = .1 + .35 * wide + .1 * (c["lr"] == 2e-4) + .02 * (3 - depth)
    q += .1 * (c["jitter"] < .05 or c["delta"] == 3) + .1 * (c["made"] == 128)
    q += .05 * (c["warmup"] == (100 if c["scenario"] == d.HIGH else 300))
    if end > 2000:
        q = .9 if end == 4000 else .95
    q -= t["r"] / 100
    probes = [dict(step=end*i//8, train_mse=11.-i, a_mse=10.-i) for i in (6, 7, 8)]
    return dict(t, steps=end, numeric_failure="", mse_a=1-q, q_a=q, a_sd=.1, a_r2=q-.001,
                probes=probes, r2=-q, success=q < 0, tp=t["r"], b_error="ignored")


def sequence(make_row=synthetic):
    plans, rows = {}, []
    for stage in d.STAGES:
        p = plans[stage] = sel.plan(stage, rows)
        json.dumps(p, allow_nan=False)
        rows.extend(make_row(t) for t in p["tasks"])
    return plans, rows


class Design(unittest.TestCase):
    def test_networks_and_physical_keys(self):
        grid = d.s1()
        self.assertEqual(len({c["id"] for c in grid}), 121)
        self.assertEqual(Counter((c["scenario"], len(c["hidden"])) for c in grid),
                         {(d.HIGH, 2): 33, (d.HIGH, 3): 22, (d.OSC, 2): 44, (d.OSC, 3): 22})
        for scene, dimensions in ((d.HIGH, [21503, 21963, 21943, 42803, 44483]),
                                   (d.OSC, [4703, 5163, 5143, 10003, 11683, 17419])):
            self.assertEqual([d.latent_dim(c) for c in grid if c["scenario"] == scene
                              and c["warmup"] == 225 and c["lr"] == d.BASE_LR], dimensions)
            for net in d.NETWORKS:
                configs = [c for c in grid if c["scenario"] == scene and c["hidden"] == list(net)]
                self.assertEqual(len(configs), 11)
                self.assertEqual({c["lr"] for c in configs}, set(d.RATES))
                self.assertEqual({c["lr"] for c in configs if c["policy"] == "fixed"},
                                 {1e-5, 2e-5, 1e-4, d.BASE_LR})
        self.assertEqual(d.config(d.HIGH, policy="made"), d.config(d.HIGH))
        self.assertEqual(d.config(d.OSC, policy="window"), d.config(d.OSC))
        self.assertFalse(sel.low_rate(d.config(d.OSC, policy="window", lr=1e-5)))
        self.assertTrue(sel.low_rate(d.config(d.HIGH, policy="made", lr=5e-5)))
        self.assertTrue(sel.low_rate(d.config(d.OSC, policy="fixed", lr=2e-5)))
        self.assertEqual(len({d.key(d.task(grid[0], 7200, r, e)) for r in range(5)
                              for e in (2000, 4000, 8000)}), 15)


class Selection(unittest.TestCase):
    def test_no_threshold_or_B_for_choice(self):
        block = [synthetic(d.task(d.config(d.OSC), 7200, r)) for r in range(5)]
        for r, mse in zip(block, (1., .5, .5, .5, .5000000000000001)):
            r.update(mse_a=mse, q_a=1.-mse, a_sd=.0001)
        block[0].update(mse_a=math.nextafter(.5, 1.))
        block[1].update(a_sd=0., success=False)
        block[2].update(r2=1., success=True)
        choice = sel.choose(block)[0]
        self.assertEqual(choice["r"], 1)
        self.assertFalse(choice["a_valid"])
        self.assertTrue(choice["starts"][2]["a_valid"])
        self.assertNotIn("r2", choice["starts"][2])
        for r in block:
            r.update(mse_a=None, numeric_failure="nonfinite", steps=171)
        empty = sel.choose(block)[0]
        self.assertIsNone(empty["r"])
        self.assertEqual(empty["reason"], "no_scorable_start")
        self.assertEqual(len(empty["starts"]), 5)
        with self.assertRaises(ValueError):
            sel.choose(block[1:])

    def test_priority(self):
        row = dict(coverage=2, valid_winners=1, mean_q_a=-.3, valid_starts=2,
                   endpoint=4000, latent_dim=5143, made=128, config_id="b")
        for k, better in dict(coverage=3, valid_winners=2, mean_q_a=-.1, valid_starts=4,
                              endpoint=2000, latent_dim=4703, made=64, config_id="a").items():
            self.assertLess(sel.priority({**row, k: better}), sel.priority(row))
        self.assertLess(sel.priority(dict(row, coverage=3, valid_winners=0, mean_q_a=-3)),
                        sel.priority(row))
        self.assertLess(sel.priority(dict(row, valid_winners=2, mean_q_a=-3)), sel.priority(row))
        self.assertLess(sel.priority(dict(row, mean_q_a=-.2, valid_starts=1)), sel.priority(row))

    def test_length_averages_per_data_and_all_five(self):
        cfg = d.config(d.HIGH, policy="made", lr=5e-5)
        block = [synthetic(d.task(cfg, s, r)) for s in d.DEV for r in range(5)]
        score = dict(sel._summary(cfg, 2000, block), rank=1)
        for row in block:
            row["probes"][1]["train_mse"] = 100  # no monotonicity requirement
            row["probes"][2]["a_mse"] = 4.25 if row["data_seed"] != 7200 else 1.
        self.assertFalse(sel._length(score, block)["eligible"])  # only one dataset
        block[5]["probes"][2]["a_mse"] = 1.
        check = sel._length(score, block)
        self.assertTrue(check["eligible"])
        self.assertEqual(check["a_decreased_n"], 2)
        self.assertEqual(check["points"][2]["by_seed"][1]["a_mse"], 3.6)
        block[0]["steps"] = 1999
        self.assertFalse(sel._length(score, block)["eligible"])
        block[0]["steps"] = 2000
        block[1]["probes"][1]["a_mse"] = None
        self.assertFalse(sel._length(score, block)["eligible"])

    def test_full_budget_and_independent_confirmation(self):
        plans, rows = sequence()
        expected = (1815, 600, 210, 60, 60, 700, 200, 40, 0)
        self.assertEqual(tuple(len(p["tasks"]) for p in plans.values()), expected)
        self.assertEqual(plans["s2a"]["counts"]["reused"], 60)
        self.assertEqual(plans["s2b"]["counts"]["reused"], 60)
        self.assertEqual(len({d.key(r) for r in rows}), len(rows))
        self.assertEqual(sum(r["endpoint"] == 2000 for r in rows), 3345)
        self.assertEqual(sum(r["endpoint"] == 300 for r in rows), 20)
        for stage in ("s2a", "s2b", "ext4", "ext8"):
            self.assertEqual({(r["scenario"], r["depth"]) for r in plans[stage]["refs"]},
                             set(d.BRANCHES))
        for ref in plans["s2b"]["refs"]:
            center = next(x["config"] for x in plans["s2a"]["refs"]
                          if x["config_id"] == ref["source_config_id"])
            changed = [k for k, v in ref["config"].items() if k != "id" and center[k] != v]
            self.assertLessEqual(len(changed), 1)
        frozen = plans["confirm"]["frozen"]
        for scene in (d.HIGH, d.OSC):
            roles = {r["label"]: r for r in frozen if r["scenario"] == scene}
            for label, net in zip(("reference", "matched2", "matched3"), d.NETWORKS[:3]):
                self.assertEqual(roles[label]["config"], d.config(scene, net))
            for depth in (2, 3):
                self.assertEqual(roles[f"long{depth}"]["endpoint"], 8000)
                self.assertEqual(roles[f"prefix{depth}"]["config"], roles[f"long{depth}"]["config"])
                self.assertNotEqual(roles[f"prefix{depth}"]["config"], roles[f"best{depth}"]["config"])
        transfer = next(r for r in frozen if r["label"] == "transfer_winner")
        self.assertEqual(transfer["depth"], 2)
        self.assertAlmostEqual(transfer["config"]["jitter"], .05*math.sqrt(.05))
        for stage in ("long", "transfer", "final"):
            self.assertEqual(plans[stage]["frozen"], frozen)
        before = sel.choose(rows)
        for row in rows:
            row.update(r2=100+row["r"], b_error="", success=not row["success"], tp=-5)
        self.assertEqual(sel.choose(reversed(rows)), before)
        for row in rows:
            if row["cohort"] != "dev":
                row.update(mse_a=.001, q_a=-1000, a_sd=0., probes=None)
        self.assertEqual(sel.plan("final", reversed(rows)), plans["final"])

    def test_blocked_and_zero_extensions(self):
        def weak(t):
            row = synthetic(t)
            if t["scenario"] == d.HIGH and len(t["config"]["hidden"]) == 3:
                row.update(steps=10, numeric_failure="nan", probes=[], mse_a=None, q_a=None)
            else:
                row.update(q_a=-1., mse_a=2.)
                row["probes"][-1]["train_mse"] = 8.
            return row
        plans, _ = sequence(weak)
        for name in ("ext4", "ext8", "long"):
            self.assertEqual(plans[name]["tasks"], [])
        self.assertEqual(plans["s2a"]["blocked"],
                         [dict(scope="s1", scenario=d.HIGH, depth=3, reason="no_scorable_start")])
        self.assertEqual(len(plans["s2a"]["refs"]), 34)
        self.assertLessEqual(len(plans["confirm"]["tasks"]), 450)
        self.assertEqual(len([r for r in plans["confirm"]["refs"] if r["label"] == "matched3"]), 2)

    def test_identical_prefix_and_transfer_aliases(self):
        def paired(t):
            row = synthetic(t)
            base = d.config(t["scenario"])
            triple = d.config(t["scenario"], (20, 20, 20), lr=1e-5)
            q = .8 if t["config"] == base else .6 if t["config"] == triple else -.1
            if t["endpoint"] == 4000:
                q = .7
                row["probes"][-1]["a_mse"] = 5.
            return dict(row, mse_a=1.-q, q_a=q)
        plans, _ = sequence(paired)
        self.assertEqual(len(plans["ext4"]["tasks"]), 60)
        self.assertEqual(plans["ext8"]["tasks"], [])
        self.assertEqual(len(plans["confirm"]["tasks"]), 400)
        self.assertEqual(plans["confirm"]["counts"]["reused"], 200)
        self.assertEqual(len(plans["long"]["tasks"]), 100)
        self.assertEqual({r["label"] for r in plans["long"]["refs"]}, {"long3"})
        self.assertEqual(len(plans["transfer"]["tasks"]), 30)
        self.assertEqual(plans["transfer"]["counts"]["reused"], 10)

    def test_missing_and_duplicate_results_block_promotion(self):
        rows = [synthetic(t) for t in sel.plan("s1", [])["tasks"]]
        for block in (rows[1:], rows + [rows[0]], [dict(rows[0], steps=142)] + rows[1:]):
            with self.assertRaises(ValueError):
                sel.plan("s2a", block)
