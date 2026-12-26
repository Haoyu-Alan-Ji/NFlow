"""Pure CPU, synthetic vectors only. No simulation seeds and no formal paths."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.bnn.iaf_group_a import analysis as a
from experiments.bnn.msi_bnn import common as c


class ChooseTests(unittest.TestCase):
    def test_thresholds_and_precision(self):
        t = np.array([-1., 1.])
        self.assertFalse(a.validation(t*0, t, t)["success"])
        self.assertFalse(a.validation(2*t, t, t)["success"])
        self.assertTrue(a.validation(t*1e-4, t, t)["success"])
        self.assertFalse(a.validation(t*.99999e-4, t, t)["success"])
        self.assertFalse(a.validation(t*np.nan, t, t)["success"])
        rows = [dict(rep=rep, success=rep<4, q_a=.4, r2=rep, fp=6-rep) for rep in range(5,0,-1)]
        self.assertEqual(a.choose(rows)["rep"],1)
        rows[2]["q_a"] += 1e-14
        self.assertEqual(a.choose(rows)["rep"],3)
        rows[2].update(r2=float("nan"), fp=99, hidden_open=99)
        self.assertEqual(a.choose(rows)["rep"],3)
        rows[0].update(q_a=1.0)
        self.assertEqual(a.choose(rows)["rep"],3)
        for r in rows:
            r.update(success=False)
        self.assertIsNone(a.choose(rows))
        with self.assertRaises(ValueError):
            a.choose(rows[:-1])

    def test_signal_and_events(self):
        f = np.array([-1., 1.])
        self.assertEqual(a.signal(-f, f),dict(r2=-3., mse=4., b_error=""))
        self.assertIsNone(a.signal(f*np.inf, f)["r2"])
        active = np.zeros((500,240),bool)
        active[:250,1] = True
        active[:, [0,5,10]] = True
        active[:250, [200,220,221]] = True
        _, stats = a.structure(active)
        self.assertEqual(stats["selected_inputs"],[1,6,11])
        self.assertEqual((stats["fp"],stats["fn"],stats["tpr"],stats["fpr"]),(1,8,.2,1/190))
        self.assertEqual((stats["first4_recall"],stats["last6_recall"]),(.25,1/6))
        self.assertEqual(stats["no_path"],.5)
        self.assertEqual(stats["network_density"],4/4420)
        self.assertEqual(stats["dparam"],0)
        self.assertEqual(stats["path_density"],4/80000)
        _, full = a.structure(np.ones_like(active))
        for k in ("network_density", "dparam", "path_density"):
            self.assertEqual(full[k],1.)

    def test_frozen_contrasts(self):
        rows = []
        for i in a.IDS:
            row = dict.fromkeys(a.DELTA,0)
            row.update(id=i, rep=1, covered=True,b_error="",success=True,r2=int(i)**2)
            rows.append(row)
        t = list(a.differences(rows,rows))
        self.assertEqual(len(t),16)
        self.assertEqual(t[11]["contrast"],"(09−07)−(11−10)")
        self.assertEqual(t[11]["delta_r2"],(81-49)-(121-100))
        self.assertEqual(t[11]["common_mean"],t[11]["delta_r2"])
        self.assertEqual(t[3]["delta_r2"],64-49)


class EndToEnd(unittest.TestCase):
    def fixture(self, all_fail=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        f = np.tile([-1.,1.],500)
        np.savez(root/"dataset.npz", y=np.zeros(4000), ay=f, bf=f,
                 bx=np.zeros((1000,200), dtype=np.float32))
        tasks = []
        for rep in range(1,6):
            for i in a.IDS:
                key = f"{int(i)*100+rep:024x}"
                cfg = dict(id=i,name=i+"人工对照",orders=["UVT","VTU","TUV"],structured=[3] if i=="02" else [])
                t = dict(key=key,cfg=cfg,unit=dict(seed=1,rep=rep))
                tasks.append(t)
                e = root/"fits"/key
                # Five real vectors for group 01, ties and an invalid B score in 02,
                # one covered repeat for each of groups 04 through 11, and a failure-only 03.
                bad = all_fail or i=="03" or (rep>1 and i not in ("01","02"))
                c.write(e/"result.json",dict(t,steps=2 if bad else 2000,draws=0 if bad else 500,
                        train_s=10.,wall_s=11.,peak_gpu_mb=30.,nonfinite=bad,
                        reason="nonfinite_training" if bad else "",
                        diagnostics=[dict(step=2000,layer=3,lam=.02,delta_rms=3.,shift_rms=.06)]
                        if i=="02" and not bad else []))
                if bad:
                    continue
                xi = np.zeros((500,4703),dtype=np.float32)
                xi[:,0] = int(i)*10+rep
                xi[:,[4461,4661,4700]] = 1.
                xi[:,4701:] = .5
                active = xi[:,4461:4701] > .5
                p = f * (1. if rep==1 or (i=="02" and rep==2) else .5 if rep==2 else 0.)
                np.savez_compressed(e/"final.npz",xi=xi,pred_a=p,logq=np.zeros(500),active=active)
        c.write(root/"manifest.json", dict(run_id="fixture_only",tasks=tasks))
        return root, root/"out",f

    @staticmethod
    def read_csv(path):
        with path.open(encoding="utf8",newline="") as h:
            return list(csv.DictReader(h))

    def test_five_way_then_score_then_replay(self):
        root,out,f = self.fixture()
        seen = []

        def predict(xi, bx):
            lock = c.read(root/"selection.json")
            self.assertEqual(len(lock["choices"]),11)
            self.assertEqual([r["rep"] for r in lock["choices"][:3]],[1,1,None])
            j = int(xi[0,0])
            seen.append(j)
            if j==11:
                return -f
            if j==21:
                return f*np.nan
            return f

        receipt = a.finish(root,out,predict)
        self.assertEqual(len(seen),12)
        self.assertEqual(receipt["b_errors"],1)
        self.assertEqual(receipt["covered"],10)
        saved = (root/"selection.json").read_bytes()
        self.assertEqual(a.recompute(root,out),receipt)
        self.assertEqual(a.finish(root,out,lambda *args:self.fail("Scored B twice")),receipt)
        self.assertEqual(saved,(root/"selection.json").read_bytes())
        best = self.read_csv(out/"best_of_5.csv")
        rr = self.read_csv(out/"runs.csv")
        cc = self.read_csv(out/"contrasts.csv")
        self.assertEqual((len(rr),len(best),len(cc)),(55,11,16))
        self.assertEqual((best[0]["rep"],best[0]["r2"],best[0]["success_r2"]),("1","-3.0","-1.0"))
        self.assertEqual((best[1]["rep"],best[1]["r2"],best[1]["fn"]),("1","","9"))
        self.assertEqual((best[2]["rep"],best[2]["r2"],best[2]["fp"]),("","",""))
        self.assertEqual(cc[0]["status"],"B 评分异常")
        self.assertEqual(cc[0]["delta_r2"],"")
        self.assertEqual(cc[1]["status"],"未覆盖")
        self.assertEqual(float(best[1]["total_wall_s"]),55.)
        print("synthetic 55/11/16, A first vs better B, B NaN retained, replay and restart exact")
        path = out/"best_of_5.csv"
        path.write_bytes(path.read_bytes()+b"X")
        with self.assertRaises(ValueError):
            a.recompute(root,out)
        c.write(root/"selection.json",{})
        with self.assertRaises(ValueError):
            a.finish(root,out,predict)

    def test_no_coverage(self):
        root,out,_ = self.fixture(True)
        receipt = a.finish(root,out,lambda *args:self.fail("Scored a failed repeat"))
        self.assertEqual(receipt["covered"],0)
        self.assertEqual(receipt["successes"],0)
        self.assertTrue(all(r["n"]=="0" and not r["r2"] for r in self.read_csv(out/"best_of_5.csv")))
        self.assertTrue(all(not t["delta_r2"] for t in self.read_csv(out/"contrasts.csv")))


if __name__=="__main__":
    unittest.main()
