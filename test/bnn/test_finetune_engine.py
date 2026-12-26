"""Numerical and structural checks for the MSI tuning batch."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import torch

from experiments.bnn.finetune import engine, metrics
from experiments.bnn.msi_bnn import engine as previous, evaluation, conditioners

UNIT = dict(seed=840999, rep=1, a_seed=90840999, init_seed=17009999, flow_seed=27009999,
            mc_seed=37009999, final_seed=47009999, dgp="sine")
CFG = dict(mlp=[20, 20], made=128, warmup=2, lr=.0003, G=5)


class Topology(unittest.TestCase):
    def test_joint_and_marginal_topology(self):
        for widths, _ in engine.PILOT_SIZES:
            layout = engine.layout_for(widths)
            self.assertEqual(layout.r, (1,)*200+(2,)*sum(widths))
            self.assertEqual(len(layout.nodes), 200+sum(widths))
            # On draw 0 every layer is active. On draw 1 the last layer is closed.
            active = np.ones((2, layout.G), dtype=bool)
            active[1, -widths[-1]:] = False
            r = metrics.structure(active, layout.widths)
            self.assertEqual(r["tp"], 10)
            self.assertEqual(r["fp"], 190)
            self.assertEqual(r["tn"], 0)
            self.assertEqual(r["fn"], 0)
            self.assertEqual(r["fdp"], .95)
            self.assertEqual(r["hidden_rate"], 1 - widths[-1]/(2*sum(widths)))
            self.assertEqual(r["path_density"], .5)
            self.assertEqual(r["no_path"], .5)
            self.assertEqual(r[f"h{len(widths)}_selected"], 0)
            self.assertEqual(r[f"h{len(widths)}_rate"], .5)
            self.assertEqual(r["h3"] is None, len(widths)==2)
            edges = sum(a*b for a, b in zip(layout.widths, layout.widths[1:]))
            removed = widths[-1]*(widths[-2]+1)
            self.assertAlmostEqual(r["dparam"], (edges-removed)/edges)
            self.assertAlmostEqual(r["network_density"], (edges-removed/2)/edges)

    def test_input_selection_and_partial_paths(self):
        layout = engine.layout_for([40,40,40])
        activity = np.zeros((4, layout.G), dtype=bool)
        activity[:, :10] = True
        activity[:2, 10:50] = True
        for start in [200,240,280]:
            activity[:, start:start+20] = True
        r = metrics.structure(activity, layout.widths)
        self.assertTrue(r["exact"])
        self.assertEqual(r["tp"], 10)
        self.assertEqual(r["fp"], 0)
        self.assertEqual(r["h3_selected"], 20)
        self.assertAlmostEqual(r["path_density"], 30/200 * .5**3)
        self.assertEqual(r["no_path"], 0.)
        r = metrics.structure(activity*False, layout.widths)
        self.assertEqual(r["no_path"], 1.)
        self.assertEqual(r["fdp"], 0.)

    def test_all_grid_boundaries(self):
        for widths in ([20,20], [40,40], [48,48], [40,40,40]):
            layout = engine.layout_for(widths)
            for width in (64,128,256):
                for cuts in ((layout.J,layout.J+layout.G),(layout.G,layout.G+2),(2,layout.J+2)):
                    grid = conditioners.degrees(layout.dim,width,cuts,"boundary")
                    self.assertEqual(len(set(grid)),width)
                    self.assertEqual((grid[0],grid[-1]), (1,layout.dim-1))
                    self.assertTrue(set(cuts)<=set(grid))

    def test_clip_statistics(self):
        trace=np.zeros((4,5))
        trace[:,0]=[3,4,10,80]
        trace[:,1]=[0,0,.5,.5]
        trace[:,2]=[.1,.1,.2,.2]
        out=engine._phase_stats(trace,5)
        self.assertEqual(out["clip_rate"], .5)
        self.assertEqual(out["bound_fraction"], .25)
        self.assertEqual(out["grad_norm_q50"], 7.)
        self.assertEqual(engine._phase_stats(trace[:2],5)["clip_rate"],0)
        self.assertEqual(engine._phase_stats(trace[2:],5)["clip_rate"],1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA training requires a GPU allocation")
class CUDAFits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=evaluation.inputs(UNIT)
        cls.tf32=torch.backends.cuda.matmul.allow_tf32
        cls.cudnn=torch.backends.cudnn.allow_tf32
        cls.deterministic=torch.are_deterministic_algorithms_enabled()
        previous.configure_cuda()

    @classmethod
    def tearDownClass(cls):
        torch.backends.cuda.matmul.allow_tf32=cls.tf32
        torch.backends.cudnn.allow_tf32=cls.cudnn
        torch.use_deterministic_algorithms(cls.deterministic)

    def test_previous_configuration_and_exact_restart(self):
        # Four paired updates, covering both sides of the same all-on transition.
        old_cfg=dict(network="boundary",mc=256,G=5,c=3.,gate_type="smooth_step",
                     gate_scale=2.25,reset=False,warmup=2)
        def interrupt(step):
            if step==2:
                raise InterruptedError("simulated node loss")
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            old,_,stats=previous.train(old_cfg,UNIT,self.data["x"],self.data["y"],
                                       folder/"old",steps=4,chunk=128)
            del old
            def run(directory, **kw):
                return engine.fit(CFG,UNIT,self.data,folder/directory,128,steps=4,
                                  checkpoint_every=2,**kw)
            full=run("full")
            self.assertEqual(stats["final_param_hash"],full["final_param_hash"])
            self.assertEqual(stats["grad_norm_q90"],full["grad_norm_q90"])
            self.assertEqual(full["draws"],500)
            self.assertEqual(full["adam_steps"],4)
            self.assertEqual(full["steps"],4)
            self.assertEqual([r["forced"] for r in full["trajectory"]],[True,False])
            self.assertEqual([r["step"] for r in full["trajectory"]],[2,4])
            self.assertEqual(full["q_a"],1-full["a_sse"]/full["a_baseline"])
            self.assertAlmostEqual(full["elbo"],full["loglik"]-full["kl"])
            with self.assertRaises(InterruptedError):
                run("partial", progress=interrupt)
            retry=run("partial")
            self.assertEqual(retry["resumed_step"],2)
            self.assertEqual(retry["final_param_hash"],full["final_param_hash"])
            self.assertEqual(retry["trajectory"],full["trajectory"])
            self.assertEqual(retry["r2"],full["r2"])
            done=run("partial")
            self.assertEqual(done["resumed_step"],4)
            self.assertEqual(done["trajectory"],full["trajectory"])
            self.assertEqual(done["actual_train_s"],0.)
            self.assertEqual([p.name for p in (folder/"full").iterdir()],["checkpoint.pt"])
            with self.assertRaisesRegex(ValueError,"another configuration"):
                engine.fit(dict(CFG,G=50),UNIT,self.data,folder/"full",128,steps=4)
            (folder/"partial"/"checkpoint.pt").write_bytes(b"PK\x03\x04corrupt")
            rebuilt=run("partial")
            self.assertTrue(rebuilt["checkpoint_corrupt"])
            self.assertEqual(rebuilt["final_param_hash"],full["final_param_hash"])
            json.dumps(rebuilt,allow_nan=False)

    def test_three_layer_numerical_failure_and_bad_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            small=dict(CFG,mlp=[40,40,40],made=64,warmup=1)
            r=engine.fit(small,UNIT,dict(self.data,y=self.data["y"]*1.e28),tmp,128,steps=3)
            self.assertFalse(r["success"])
            self.assertTrue(r["nonfinite"])
            self.assertEqual(r["steps"],0)
            self.assertIsNone(r["r2"])
            json.dumps(r,allow_nan=False)
            with self.assertRaisesRegex(ValueError,"Invalid training data"):
                engine.fit(small,UNIT,dict(self.data,y=self.data["y"]*np.nan),tmp,128,steps=3)


if __name__=="__main__":
    unittest.main()
