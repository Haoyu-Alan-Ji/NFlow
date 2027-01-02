"""Check p-dependent X6 streams, communication with GH175, and high-dimensional replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.bnn.depth_tuning.models import noise, streams
from experiments.bnn.gh103 import latent
from experiments.bnn.gh175 import design as previous, engine as reference
from experiments.bnn.gh425 import gates
from experiments.bnn.u_init import heads
from experiments.bnn.x6ten import design as d, engine, model


class X6Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @staticmethod
    def data(p):
        rng = np.random.default_rng(d.PILOT)
        shapes = dict(x=(19,p), y=(19,), xa=(13,p), ya=(13,), xb=(17,p))
        return {k: rng.normal(size=s).astype("float32") for k,s in shapes.items()}

    def test_original_fork_equals_uninterrupted(self):
        data = self.data(200)
        task = d.make("W1", d.PILOT, 0, pilot=True)
        before = previous.make("P1", previous.PILOT, 0, pilot=True)
        after = previous.make("X6", previous.PILOT, 0, pilot=True)
        with TemporaryDirectory() as tmp, patch.object(latent, "HIGH", 128):
            path = Path(tmp)/"prefix.pt"
            first, prefix = reference._run(before, data, pilot=True, checkpoint=path)
            last, branch = reference._run(after, data, pilot=True, checkpoint=path,
                                          branch_path=Path(tmp)/"branch.pt")
            meta, draws = engine._run(task, data, pilot=True)
        self.assertEqual(meta["prefix_hashes"], first["prefix_hashes"])
        self.assertEqual(meta["streams"], last["streams"])
        self.assertEqual(meta["updates"], 12)
        self.assertEqual(meta["draws"], 500)
        self.assertTrue(meta["audit"]["verified_reload"])
        np.testing.assert_array_equal(draws["grad_norm"], np.r_[prefix["grad_norm"],branch["grad_norm"]])
        for step in (3,4,5):
            np.testing.assert_array_equal(prefix[f"xi_{step}"], draws[f"xi_{step}"])
        for key in ("xi_12", "pred_train", "pred_a", "pred_b", "gates", "amplitudes",
                    "raw_margin", "effective_margin", "original_b", "original_gates", "original_amplitudes"):
            np.testing.assert_array_equal(branch[key], draws[key], err_msg=key)
        for key in engine.diagnostics.ARCHIVE:
            np.testing.assert_array_equal(branch[key], draws[key][5:], err_msg=key)
        engine.replay(task, draws, data, pilot=True, device="cpu")
        xp = data["xb"][::-1,4:10].copy()
        corners = engine.interactions(task, draws, data["xb"], xp, pilot=True, device="cpu")
        old = reference.interactions(after, branch, data["xb"], xp, pilot=True, device="cpu")
        self.assertEqual(set(corners), {3,5,12})
        for step in (5,12):
            np.testing.assert_array_equal(corners[step], old[step])

    def test_dimension_and_frequency_pairing(self):
        data = self.data(200)
        x, y = [torch.as_tensor(data[k]) for k in ("x","y")]
        unit = streams(d.PILOT, 200)
        self.assertNotEqual(unit, streams(d.PILOT,1000))
        audits = []
        for name in ("W1","W2","W3"):
            cfg = d.config(name)
            net, audit = model.initialize(cfg, unit, x, y+len(audits))
            audits.append(audit)
            for k in ("mask_sha256","effective_init_sha256","template_sha256","mc1_sha256",
                      "diagnostic_sha256","template_index_sha256","tau0"):
                self.assertEqual(audit[k],audits[0][k])
            for step, policy in ((225,gates.FULL),(226,gates.HIDDEN_NATURAL),(375,gates.HIDDEN_NATURAL),
                                 (376,gates.NATURAL),(2000,gates.NATURAL)):
                self.assertEqual(gates.schedule(cfg,step), policy)
            del net

    def test_high_width_uses_all_coordinates(self):
        data = self.data(1000)
        task = d.make("P1000", d.PILOT, 0, pilot=True)
        cfg = task["config"]
        unit = streams(d.PILOT,1000)
        x, y, xb = [torch.as_tensor(data[k]) for k in ("x","y","xb")]
        net, audit = model.initialize(cfg, unit, x, y)
        expected = .05*noise(net,unit,"jitter",1)[0]
        self.assertEqual(audit["tau0_original"],float(expected[-2]))
        expected[-2] = expected[-2].abs()+.05
        self.assertTrue(torch.equal(expected,net.q0.loc))
        self.assertEqual(net.layout.widths[0],1000)
        for _,mask in heads.targets(net, "H2"):
            self.assertEqual(int(mask.sum()),1000*20)
        opt = model.optimizer(net, cfg)
        self.assertEqual([group["lr"] for group in opt.param_groups],[2.e-4,2.e-5])
        reason, _, _, norm, _ = engine.advance(net,opt,cfg,unit,1,pilot=True)
        self.assertEqual(reason,"")
        self.assertTrue(np.isfinite(norm))
        self.assertTrue(all(float(v["step"])==1 for v in opt.state.values()))
        xi = x.new_zeros((2, net.layout.dim))
        xi[:,net.layout.J+999] = torch.tensor([.05,.051])
        xi[:,net.layout.J+1000] = .03
        event = net.decoder.events(xi)
        self.assertEqual(event["active"][:,999].tolist(), [False,True])
        self.assertEqual(event["active"][:,1000].tolist(), [True,True])
        reason, a, _ = engine.diagnostics.readout(net.eval(),unit,torch.as_tensor(data["xa"]),
                                                 torch.as_tensor(data["ya"]),xb,12)
        self.assertEqual(reason,"")
        a.update(activation_id="S", config_id=task["config_id"], group=task["group"], cutoff=.05,
                 shifted=False,shift_vector=np.zeros(net.layout.dim,np.float32))
        self.assertEqual(a["gates"].shape, (500,1040))
        np.testing.assert_array_equal(a["gates"][:,:1000],a["raw_margin"][:,:1000]>.05)
        np.testing.assert_array_equal(a["gates"][:,1000:],a["raw_margin"][:,1000:]>0)
        result = engine.interactions(task,a,xb,xb[:,4:10],pilot=True,device="cpu")
        self.assertEqual(result[12].shape,(3,3,4,17))
        np.testing.assert_array_equal(result[12][:,:,0],result[12][:,:,3])
        with self.assertRaises(ValueError):
            engine.interactions(task,a,xb[:,:200],xb[:,4:10],pilot=True,device="cpu")
