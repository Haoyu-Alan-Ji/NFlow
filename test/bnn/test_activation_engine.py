"""Controls on the original Smooth model, interventions, activation probes and replay."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from Python.bnn.model import Layout, Decoder
from experiments.bnn.activation600 import design as d, diagnostics as diag, engine, gates, model
from experiments.bnn.depth_tuning import engine as depth
from experiments.bnn.u_init import heads


class DecoderChecks(unittest.TestCase):
    def test_four_predictions_and_gradients(self):
        gen = torch.Generator().manual_seed(65)
        spec = Layout((4, 3, 2, 1), R=2, r=(1,)*4+(2,)*5)
        x = torch.randn(12, 4, generator=gen, dtype=torch.double, requires_grad=True)
        xi = torch.randn(5, spec.dim, generator=gen, dtype=torch.double)
        xi[:, spec.J:-2] = torch.rand(5, spec.G, generator=gen)*2+.1
        xi[:, -2:] = 0.
        xi.requires_grad_()
        reference = Decoder(spec, 2.25, gate_type="smooth_step")
        for name, fn in (("R", F.relu), ("T", torch.tanh), ("S", F.silu),
                         ("G", lambda z:F.gelu(z, approximate="none"))):
            decoder = gates.LayerDecoder(spec, 2.25, name)
            for policy in (gates.FULL, gates.NATURAL, gates.Policy(True, False), gates.Policy(False, True)):
                pred = decoder(x, xi, policy=policy)
                h = x[None].expand(len(xi), -1, -1)
                for i, ((w,b), amp) in enumerate(zip(spec.blocks, reference.by_layer(reference.events(xi)["gate"]))):
                    if not (policy.force_x if i==0 else policy.force_h):
                        h = h*amp[:,None,:]
                    h = torch.bmm(h, xi[:,w].reshape(len(xi), spec.widths[i+1], spec.widths[i]).transpose(1,2))
                    h = h+xi[:,None,b]
                    if i < 2:
                        h = fn(h)
                torch.testing.assert_close(pred, h[...,0], rtol=0, atol=0)
                grad = torch.autograd.grad(pred.square().mean(), (x, xi))
                expected = torch.autograd.grad(h.square().mean(), (x, xi))
                for a,b in zip(grad, expected):
                    torch.testing.assert_close(a,b,rtol=1.e-12,atol=1.e-13)
                self.assertTrue(torch.equal(decoder.events(xi)["active"], reference.events(xi)["active"]))
            if name != "R":
                with self.assertRaisesRegex(ValueError, "activation"):
                    decoder.load_state_dict(gates.LayerDecoder(spec,2.25,"R").state_dict())
        with self.assertRaises(ValueError):
            gates.LayerDecoder(spec, 2.25, "CELU")

    def test_derivatives_quantiles_and_participation(self):
        z = torch.tensor([[[-6., -1., 0.], [0.5, 2., 5.]]], dtype=torch.double, requires_grad=True)
        for name in d.ACTIVATIONS:
            h = gates.activate(name,z)
            grad, = torch.autograd.grad(h.sum(), z)
            measured = diag.derivative(name,z,h)
            torch.testing.assert_close(measured, grad, rtol=1.e-12, atol=1.e-14)
            stats = diag.layer_stats(name,z,h)
            self.assertEqual(set(stats),set(diag.LAYER_FIELDS))
            self.assertAlmostEqual(float(stats["d_abs"]), float(grad.abs().mean()))
            self.assertAlmostEqual(float(stats["d_sq"]), float(grad.square().mean()))
            self.assertAlmostEqual(float(stats["z_q50"]), .25)
            self.assertEqual(stats["relu_dead"] is not None, name=="R")
            self.assertEqual(stats["tanh_sat"] is not None, name=="T")
        h = torch.tensor([[[1.,1.],[-1.,1.],[1.,-1.],[-1.,-1.]],
                          [[2.,2.],[1.,1.],[2.,2.],[1.,1.]],
                          [[2.,1.],[2.,1.],[2.,1.],[2.,1.]]])
        rank, rel, zero = diag.participation(h)
        self.assertAlmostEqual(float(rank), 1.5)
        self.assertAlmostEqual(float(rel), .75)
        self.assertAlmostEqual(float(zero), 1/3)
        self.assertTrue(diag.participation(h[-1:])[0].isnan())
        self.assertEqual(len(set(diag.indices(4000))),128)

    def test_true_boundaries(self):
        for cfg in d.configs():
            for step in (0,1,224,225,226,374,375,376,1750,2000):
                phase = gates.schedule(cfg,step)
                self.assertEqual(phase.force_x,step<=225 or (step<=375 and cfg["gate"]=="GH"))
                self.assertEqual(phase.force_h,step<=225 or (step<=375 and cfg["gate"]=="GX"))
                self.assertEqual((phase.beta_h,phase.beta_x),(1.,1.))
                self.assertEqual(model.rates(cfg), {
                    "A":(3.e-4,)*4, "B":(3.e-4,3.e-4,3.e-4,1.5e-4),
                    "C":(3.e-4,2.e-5,2.e-5,1.e-5)}[cfg["recipe"]])
            self.assertEqual(engine.checkpoints(cfg),list(d.STEPS))


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(3)
        rng = np.random.default_rng(d.PILOT)
        cls.data = {k:rng.normal(size=shape).astype("float32") for k, shape in
                    dict(x=(22,200), y=(22,), xa=(14,200), ya=(14,), xb=(17,200)).items()}
        cls.x, cls.y = [torch.from_numpy(cls.data[k]) for k in ("x","y")]
        cls.unit = engine.streams(d.PILOT, 200)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_shared_template_and_made_relu(self):
        sha = set()
        for name in d.ACTIVATIONS:
            cfg = d.config(name, "B", "GX")
            net, audit = model.initialize(cfg,self.unit,self.x,self.y)
            sha.add((audit["template_sha256"], audit["buffers_sha256"]))
            made = net.flow.layers[0].conditioner
            z = engine.noise(net, self.unit, "diagnostic", 3)
            with torch.no_grad():
                made.output.weight.fill_(.002)
                expected = made.output(F.relu(made.hidden[1](F.relu(made.hidden[0](z)))))
                self.assertTrue(torch.equal(expected, torch.cat(made(z),dim=1)))
        self.assertEqual(len(sha),1)

    def test_half_proposal_on_actual_w1_shift_only(self):
        for recipe in ("B","C"):
            cfg = d.config("G",recipe,"GH")
            net, _ = model.initialize(cfg,self.unit,self.x,self.y)
            original = engine.prepare(cfg,self.unit,self.x,self.y)
            opt = model.optimizer(net,cfg)
            standard = depth.optimizer(original,cfg)
            targets = {id(p):mask for p,mask in heads.targets(net,"H2")}
            self.assertEqual(len(targets),12)
            w,b = net.layout.blocks[0]
            for layer in net.flow.layers:
                for p in (layer.conditioner.output.weight,layer.conditioner.output.bias):
                    selected = targets[id(p)].flatten().nonzero().flatten()
                    wanted = net.layout.dim+layer.inverse_permutation[w]
                    self.assertTrue(torch.equal(wanted.sort().values,selected))
                    self.assertFalse(targets[id(p)].flatten()[net.layout.dim+layer.inverse_permutation[b]].any())
            for step in (1,2):
                before = []
                with torch.no_grad():
                    for a,b in zip(net.parameters(),original.parameters(),strict=True):
                        before.append(a.clone())
                        b.copy_(a)
                        a.grad = torch.full_like(a,.1 if step==1 else -.02)
                        b.grad = a.grad.clone()
                opt.step()
                standard.step()
                for a,b,old in zip(net.parameters(),original.parameters(),before,strict=True):
                    mask = targets.get(id(a))
                    expected = b if mask is None else torch.where(mask,torch.lerp(old,b,.5),b)
                    self.assertTrue(torch.equal(a,expected))
                    for key in ("step","exp_avg","exp_avg_sq"):
                        self.assertTrue(torch.equal(opt.state[a][key],standard.state[b][key]))

    def test_readout_reference_and_interactions(self):
        cfg = d.config("R","A","G0")
        result, a = engine._run(cfg,d.PILOT,self.data,None,True)
        json.dumps(result,allow_nan=False)
        self.assertTrue(result["audit"]["final_reference"])
        self.assertTrue(result["audit"]["verified_reload"])
        self.assertEqual((result["mc"],result["draws"]),(256,500))
        np.testing.assert_array_equal(a["gates"],a["gate_margin"]>0)
        np.testing.assert_array_equal(a["probe_b"][:4,0],a["probe_b"][:4,1])
        np.testing.assert_array_equal(a["probe_b"][4:,1],a["probe_b"][4:,2])
        self.assertEqual(result["final_check"]["probe_draws"],500)
        np.testing.assert_array_equal(a["pred_b"],a["final_b"][2])
        xb = self.data["xb"]
        corners = engine.interactions(cfg,a,xb,xb[:,4:10],True,"cpu")
        self.assertEqual(tuple(corners),d.PILOT_DIFF)
        for v in corners.values():
            np.testing.assert_array_equal(v[:,:,1:],np.repeat(v[:,:,:1],3,axis=2))
        with self.assertRaisesRegex(ValueError,"activation"):
            engine.interactions(dict(cfg,activation="G"),a,xb,xb[:,4:10],True,"cpu")

    def test_matched_gates_and_read_only_probes(self):
        # Use the real 225 boundary for a matched one-step comparison from identical states.
        states=[]
        for gate in ("GX","GH"):
            cfg=d.config("S","B",gate)
            net, _=model.initialize(cfg,self.unit,self.x,self.y)
            opt=model.optimizer(net,cfg)
            if gate=="GH":
                diag.checkpoint(net,self.unit,cfg,*(torch.from_numpy(self.data[k]) for k in ("xa","ya","xb")),
                                0,False,{},False)
            for step in (1,225):
                reason, *_ = engine.advance(net,opt,cfg,self.unit,step)
                self.assertFalse(reason)
            states.append(engine._fingerprint(net,opt,cfg,self.unit,225))
        self.assertEqual(*states)

    def test_failure_preserves_probes_and_rejects_labels(self):
        cfg=d.config("T","C","GX")
        with self.assertRaises(ValueError):
            engine._run(cfg,d.PILOT,dict(self.data,truth=self.y),None,True)
        with patch.object(engine,"advance",return_value=("nonfinite_gradient",.1,0.,None,{})):
            result,a=engine._run(cfg,d.PILOT,self.data,None,True)
        self.assertEqual(result["steps"],0)
        self.assertEqual(result["numeric_failure"],"nonfinite_gradient")
        self.assertEqual(a["probe_b"].shape[0],1)
        self.assertNotIn("pred_a",a)
