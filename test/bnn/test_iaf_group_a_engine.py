"""Independent CUDA comparisons with the archived tuning driver, using test streams only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.bnn.finetune import engine as anchor
from experiments.bnn.iaf_group_a import engine, flow
from experiments.bnn.msi_bnn import engine as prior


UNIT = engine.TEST_UNIT
REFERENCE = dict(mlp=[20,20], made=64, warmup=225, G=40000, lr=.0003)


@unittest.skipUnless(torch.cuda.is_available(), "requires local CUDA")
class TestJointTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=(torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                 torch.are_deterministic_algorithms_enabled())
        prior.configure_cuda()
        cls.data=engine._test_inputs()
        cls.small={k:v[:80] for k,v in cls.data.items()}

    @classmethod
    def tearDownClass(cls):
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,det=cls.old
        torch.use_deterministic_algorithms(det)

    def tensors(self, data):
        return [torch.as_tensor(data[k],device="cuda",dtype=torch.float32) for k in ("x","y")]

    def test_ordinary_schedules_against_archived_affine(self):
        x,y=self.tensors(self.small)
        errors=dict(xi=0.,ld=0.,logq=0.,elbo=0.,gradient=0.)
        def compare(name,a,b):
            errors[name]=max(errors[name],float((a-b).abs().max().detach()))
            torch.testing.assert_close(a,b,atol=0.,rtol=0.)
        for cid,cfg in flow.CONFIGS.items():
            if cfg["structured"]:
                continue
            net=flow.prepare(cfg,UNIT,x,y)
            opt=torch.optim.Adam(net.parameters(), **prior.OPT)
            # Nonzero output heads are necessary to exercise the role orderings.
            for step in (1,2):
                eps=anchor.noise(UNIT,step,net)
                prior.gradients(net,eps,256,True)
                torch.nn.utils.clip_grad_norm_(net.parameters(),40000.)
                opt.step()
            self.assertTrue(all(layer.conditioner.output.weight.count_nonzero() for layer in net.flow.layers))
            eps=anchor.noise(UNIT,3,net)
            with torch.no_grad():
                x_old,q_old,scales=prior.transform(net,eps)
                xi,logq=flow.transform(net,eps)
                z=net.q0.loc+net.q0.raw_log_scale.clamp(-5.,2.).exp()*eps
                _,ld=net.flow(z,return_logdet=True)
                expected_ld=torch.zeros_like(ld)
                for layer_scales in scales:
                    expected_ld=expected_ld+layer_scales.sum(1)
                compare("ld",ld,expected_ld)
                compare("logq",logq,q_old)
                compare("xi",xi,x_old)
            for warm in (True,False):
                old_obj,_=prior.gradients(net,eps,256,warm)
                grads=[p.grad.clone() for p in net.parameters()]
                compare("elbo",engine._gradients(net,eps,warm),old_obj)
                for p,g in zip(net.parameters(),grads):
                    compare("gradient",p.grad,g)
        print("01,03,05,07,10 vs archived affine, maximum absolute errors",errors,flush=True)

    def test_anchor_225_to_226(self):
        x,y=self.tensors(self.data)
        net,stats=anchor.prepare(REFERENCE,UNIT,x,y)
        other=flow.prepare(flow.CONFIGS["05"],UNIT,x,y)
        self.assertEqual(net.state_dict().keys(),other.state_dict().keys())
        for k,v in net.state_dict().items():
            self.assertTrue(torch.equal(v,other.state_dict()[k]),k)
        del other
        # Full production dimensions and actual switching step. This test never reads B.
        opt=anchor._optimizer(net,REFERENCE)
        for step in range(1,227):
            eps=anchor.noise(UNIT,step,net)
            prior.gradients(net,eps,256,step<=225)
            torch.nn.utils.clip_grad_norm_(net.parameters(),40000.)
            opt.step()
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            trace=[]
            measured=engine._run(flow.CONFIGS["05"],UNIT,self.data,folder,226,225,trace.append)
            self.assertEqual(trace[-2:],[225,226])
            self.assertEqual(measured["final_param_hash"],prior._digest(net.parameters()))
            checkpoint=torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=True)
            self.assertEqual(prior._payload_digest(checkpoint["optimizer"]),
                             prior._payload_digest(opt.state_dict()))
            with torch.no_grad(), np.load(folder/"final.npz",allow_pickle=False) as f:
                gen=torch.Generator(device=x.device).manual_seed(UNIT["final_seed"])
                base=torch.randn(500,4703,device=x.device,generator=gen)
                draws,logq,_=prior.transform(net,base)
                self.assertTrue(torch.equal(torch.as_tensor(f['xi'],device=x.device),draws))
                self.assertTrue(torch.equal(torch.as_tensor(f['logq'],device=x.device),logq))
        print("05 full-size 225 warm + 1 natural vs anchor, parameter/Adam/xi/logq max error 0",
              measured["final_param_hash"],flush=True)

    def test_interruption_and_conditional_readout(self):
        cfg=flow.CONFIGS["09"]
        x,y=self.tensors(self.small)
        def stop(step):
            if step==3:
                raise InterruptedError("Test interruption after warm-up")
        with tempfile.TemporaryDirectory() as tmp:
            left,right=Path(tmp)/"left",Path(tmp)/"right"
            def run(folder,progress=None):
                return engine._run(cfg,UNIT,self.small,folder,6,3,progress,checkpoint_every=3)
            baseline=run(left)
            with self.assertRaises(InterruptedError):
                run(right,stop)
            with self.assertRaises(ValueError):
                engine._run(flow.CONFIGS["11"],UNIT,self.small,right,6,3)
            resumed=run(right)
            self.assertEqual(resumed["resumed_step"],3)
            self.assertEqual(baseline["final_param_hash"],resumed["final_param_hash"])
            self.assertEqual(baseline["diagnostics"],resumed["diagnostics"])
            self.assertEqual(resumed["draws"],500)
            json.dumps(resumed,allow_nan=False)
            for layer in cfg["structured"]:
                observations=[d for d in resumed["diagnostics"] if d["layer"]==layer]
                self.assertEqual(observations[0]["lam"],0.)
                self.assertGreater(observations[-1]["shift_rms"],0.)
                for r in observations:
                    self.assertAlmostEqual(r["shift_rms"],abs(r["lam"])*r["delta_rms"],delta=1.e-10)
            net=flow.prepare(cfg,UNIT,x,y)
            opt=torch.optim.Adam(net.parameters(), **prior.OPT)
            ckpt=torch.load(right/"checkpoint.pt",map_location="cpu",weights_only=True)
            trace=np.zeros((6,5))
            step,_=anchor._load(right/"checkpoint.pt",ckpt["identity"],net,opt,trace)
            self.assertEqual(step,6)
            self.assertEqual(prior._digest(net.parameters()),resumed["final_param_hash"])
            self.assertEqual(engine._buffer_hash(net),resumed["buffer_hash"])
            for layer_id,layer in enumerate(net.flow.layers,1):
                self.assertEqual(hasattr(layer,"lam"),layer_id in cfg["structured"])
                if hasattr(layer,"lam"):
                    self.assertTrue(torch.equal(layer.thresholds,net.decoder.thresholds))
                    self.assertEqual(int(opt.state[layer.lam]["step"]),6)
            with torch.no_grad(), np.load(left/"final.npz") as f, np.load(right/"final.npz") as g:
                for key in ("pred_a","xi","logq","active"):
                    np.testing.assert_array_equal(f[key],g[key])
                # Independent evaluation through the BNN public posterior API.
                with torch.random.fork_rng():
                    torch.cuda.manual_seed(UNIT["final_seed"])
                    xi,q=net.sample_posterior(500)
                np.testing.assert_array_equal(xi.cpu().numpy(),g["xi"])
                np.testing.assert_array_equal(q.cpu().numpy(),g["logq"])
                expected=xi[:,4461:4701] > torch.cat((xi[:,4701,None].expand(-1,200),
                                                      xi[:,4702,None].expand(-1,40)),1)
                np.testing.assert_array_equal(expected.cpu().numpy(),g["active"])
                np.testing.assert_array_equal(engine.predict(g["xi"],self.small["ax"]),g["pred_a"])
            self.assertEqual(run(right)["resumed_step"],6)
        print("09 interrupted vs uninterrupted, maximum parameter, prediction and PIP errors 0",flush=True)

    def test_terminal_failure_and_data_guard(self):
        real=engine._gradients
        def bad(*args):
            return real(*args)*float("nan")
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with self.assertRaises(ValueError):
                engine.fit(flow.CONFIGS["02"],UNIT,self.small,folder)
            with patch.object(engine,"_gradients",bad):
                row=engine._run(flow.CONFIGS["02"],UNIT,self.small,folder,4,2)
            self.assertTrue(row["nonfinite"])
            self.assertEqual((row["failure_step"],row["draws"]),(1,0))
            self.assertFalse((folder/"final.npz").exists())
            json.dumps(row,allow_nan=False)


if __name__=="__main__":
    unittest.main()
