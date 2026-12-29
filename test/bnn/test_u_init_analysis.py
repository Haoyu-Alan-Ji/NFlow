"""Known projections, gates, overlapping subsets and dataset-level summaries."""
import csv
import gzip
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.bnn.u_init import analysis as a, design as d, selection, stats


def synthetic(task, stage, failure=False):
    bad = failure and task["r"]==0
    return dict(task, stage=stage, numeric_failure="nonfinite_gradient" if bad else "",
                steps=3 if bad else task["endpoint"], mse_a=None if bad else 1-task["r"]*.01,
                q_a=.2, a_sd=.03, a_r2=.1, train_s=1., diag_s=.3, score_s=.2, replay_s=0.,
                wall_s=1.5,attempt_s=2.,run_id="model_check",revision="test-revision")


def study():
    raw, plans = [], {}
    for stage in d.STAGES:
        plans[stage] = selection.plan(stage,raw)
        raw.extend(synthetic(t,stage,stage=="dev1" and t["config"]["u"]=="U1")
                   for t in plans[stage]["tasks"])
    return raw,plans


def payload(rows):
    # Centered orthogonal columns. H has three columns and f one further component.
    rng = np.random.default_rng(182)
    q,_ = np.linalg.qr(rng.normal(size=(1000,4)))
    q,_ = np.linalg.qr(q-q.mean(0))
    truth = q.sum(1)
    common = {}
    for t in rows:
        c = t["config"]
        p = c["p"]
        if p not in common:
            # Both high-dimensional widths have sixty hidden nodes.
            g = np.ones((500,p+60),bool)
            g[:,10:p]=False
            common[p] = (g,g[:,:p].astype(np.float32))
        g,amp = common[p]
        bad = bool(t["numeric_failure"])
        obs = dict(t,b=truth,components=q[:,:3],pred_b=None if bad else (
            truth if t["r"] in (9,3) else -truth), gates=None if bad else g,
            amplitudes=None if bad else amp)
        yield obs


def full_replay(out):
    rows,plans=study()
    return a.summarize(payload(rows),selection.choose(rows),plans,out,{})


class Scoring(unittest.TestCase):
    def test_residual_projection_preserves_sign(self):
        row = next(payload([synthetic(d.pilots()[0],"pilot")]))
        r=a.score(row)
        self.assertAlmostEqual(r["r2"],-3.)
        self.assertAlmostEqual(r["c_h"],-2.25)
        self.assertAlmostEqual(r["r2_minus_c_h"],-.75)
        row["pred_b"]=row["b"].copy()
        r=a.score(row)
        self.assertAlmostEqual(r["c_h"],.75)
        self.assertAlmostEqual(r["r2_minus_c_h"],.25)
        self.assertAlmostEqual(r["beta_9_10"],1.)
        row["pred_b"]+=2.
        self.assertAlmostEqual(a.score(row)["c_h"],.75)

    def test_same_draw_and_near_constant(self):
        row=next(payload([synthetic(d.pilots()[0],"pilot")]))
        row["pred_b"]=row["b"]*.0001
        g=row["gates"]
        g[:250,4]=False
        g[250:,5]=False
        row["amplitudes"]=g[:,:1000]*.5
        r=a.score(row)
        self.assertEqual((r["pip_5"],r["pip_6"]),(.5,.5))
        self.assertEqual((r["joint_5_6"],r["gate_product_5_6"]),(0.,0.))
        self.assertEqual(r["gate_product_7_8"],.25)
        self.assertEqual(r["pair_count"],2)
        self.assertTrue(r["success"] and r["reclassified"] and r["weak_positive"])
        self.assertFalse(r["corrected"])
        row["pred_b"]=None
        self.assertTrue(a.score(row)["unknown"])
        row["pred_b"]=row["b"]
        row["gates"]=None
        self.assertEqual(a.score(row)["failure_type"],"missing_structure")

    def test_subset_weighting_unknown_and_cost(self):
        tasks=[x for x in d.tasks([d.osc()],"confirm") if x["data_seed"]==d.CONFIRM[0]]
        rows=[synthetic(t,"confirm") for t in tasks]
        rows[0].update(mse_a=rows[-1]["mse_a"])
        runs=[a.score(r) for r in payload(rows)]
        choices=list(selection.choose(rows))
        locks=stats.verify(runs,choices,{"confirm":dict(tasks=tasks)})
        self.assertEqual(choices[-1]["r"],0)
        ov,wins,by,summary,aligned=stats.budgets(runs,locks)
        self.assertEqual(sum(x["planned_n"] for x in by),1023)
        self.assertEqual(by[4]["planned_n"],252)
        self.assertEqual({w["mode"]:w["r"] for w in wins},{"first5":0,"best10":0})
        self.assertEqual(summary[-1]["missed_success_n"],1)
        self.assertEqual(summary[4]["attempt_s"],10.)
        cells=aligned[("U0-L0","enum5")][d.CONFIRM[0]]
        self.assertEqual(len(cells["mask"]),252)
        expected=sum(x["r"] in (9,3) for x in choices if x["k"]==5)
        self.assertEqual(summary[4]["success_n"],expected)
        with self.assertRaises(ValueError):
            stats.verify(runs,choices[:-1],{"confirm":dict(tasks=tasks)})
        for r in runs:
            r.update(mse_a=None,a_scorable=False)
        locks=stats.verify(runs,selection.choose(runs),{"confirm":dict(tasks=tasks)})
        _,w,_,s,_=stats.budgets(runs,locks)
        self.assertTrue(all(x["unknown"] and x["r"] is None for x in w))
        self.assertIsNone(s[-1]["r2"])
        self.assertEqual(s[-1]["unknown_with_success_n"],1)

    def test_bootstrap_dataset_weighting(self):
        q=stats.intervals([[2.,None,1.],[2.,None,1.],[2.,None,1.]])
        self.assertEqual(tuple(q[0]),(2.,2.))
        self.assertEqual(tuple(q[1]),(None,None))
        self.assertEqual(tuple(q[2]),(1.,1.))
        self.assertEqual(q,stats.intervals([[2.,None,1.]]*3))

    def test_joint_subset_transitions_and_four_cells(self):
        tasks=d.tasks([d.osc()],"confirm")[:10]
        rows=[synthetic(t,"confirm") for t in tasks]
        runs=[a.score(r) for r in payload(rows)]
        locks=stats.verify(runs,selection.choose(rows),{"confirm":dict(tasks=tasks)})
        *_,aligned=stats.budgets(runs,locks)
        seed=d.CONFIRM[0]
        best,first,combo=(aligned["U0-L0",m][seed] for m in ("best10","first5","enum5"))
        diff=stats._paired_cell({},seed,[best,first])
        self.assertEqual((diff["success_rescued"],diff["success_lost"]),(1,0))
        self.assertEqual(diff["delta_attempt_s"],10.)
        self.assertIsNone(diff["delta_success_common_r2"])
        g=stats._paired_cell({},seed,[best,combo])
        self.assertEqual(g["planned_pairs"],252)
        self.assertEqual(g["success_rescued"]+g["success_common"],252)
        self.assertEqual(g["delta_success_common_r2"],0.)
        self.assertAlmostEqual(g["delta_success"],g["success_rescued"]/252)
        self.assertEqual(stats._paired_cell({},seed,[best,first,best,first])["delta_r2"],0.)

    def test_pilot_archive_replay(self):
        tasks=d.pilots()
        rows=[synthetic(t,"pilot") for t in tasks]
        plans={"pilot":dict(tasks=tasks,decisions={})}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def rebuild():
                rr=list(payload(rows))
                for x in rr:
                    x["diagnostics"]=[dict(step=0,w1_flow_draw_sd=.025)]
                    x["warmup"]=3
                    x["probe_gates"]=x["gates"][None,:64]
                    x["probe_amplitudes"]=x["amplitudes"][None,:64]
                a.summarize(iter(rr),selection.choose(rows),plans,root,{})
                return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in root.iterdir()}
            self.assertEqual(rebuild(),rebuild())
            with gzip.open(root/"interaction.csv.gz","rt",encoding="utf8") as f:
                points=list(csv.DictReader(f))
                self.assertEqual(len(points),2*len(tasks))
                self.assertEqual(int(points[0]["relative_step"]),-3)
            self.assertEqual(len(list(root.iterdir())),18)


if __name__=="__main__":
    unittest.main()
