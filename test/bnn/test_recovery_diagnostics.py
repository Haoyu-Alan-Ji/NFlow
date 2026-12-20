"""Numerical checks of both empirical decompositions and the replay kernel."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import unittest
import torch
import numpy as np

from Python.bnn.model import Decoder, Layout
from experiments.bnn.recovery import diagnostics as d, training, protocol as p


class RecoveryChecks(unittest.TestCase):
    def test_two_identities(self):
        rng = np.random.default_rng(324)
        for n in (100,2000):
            y = rng.normal(size=n)
            for s in (32,500):
                pred = rng.normal(size=(s,n))+rng.normal(size=(s,1))
                row = d.evaluation(torch.from_numpy(pred),torch.from_numpy(y))
                self.assertAlmostEqual(row["V"],row["V_intercept"]+row["V_shape"],places=12)
                self.assertAlmostEqual(row["B"]+row["V"],np.mean((pred-y)**2),places=12)
                self.assertAlmostEqual(row["V_intercept"],np.var(pred.mean(1)),places=12)
                centered = pred-pred.mean(1,keepdims=True)
                self.assertAlmostEqual(row["V_shape"],np.mean(centered.var(0)),places=12)
                ll = -.5*(np.log(2*np.pi)+(y-pred)**2).sum(1).mean()
                self.assertAlmostEqual(ll,-.5*n*(np.log(2*np.pi)+row["B"]+row["V"]),places=8)

    def test_time_and_zero(self):
        x = np.arange(5.)
        rows = d.series([x,2*x+4,-x,x*1.e-8,x*0],x,-x,[0,40,45,50,120])
        np.testing.assert_allclose(rows["cos_40"][:4],[1,1,-1,1])
        self.assertTrue(np.isnan(rows["cos_40"][-1]))
        self.assertTrue(np.isnan(rows["cos_prev"][0]))
        self.assertEqual(list(rows["weak"]),[False]*3+[True]*2)

    def test_matrix(self):
        self.assertEqual(len(p.BRANCHES)*len(p.CASES),450)
        self.assertEqual(sum(p.historical(n,b)!=None for _,_,n in p.CASES for b in p.BRANCHES),60)
        self.assertEqual(p.split("D_Gradual"),("D","gradual","original"))
        self.assertEqual(p.split("M50_Gradual_CP"),("M50","gradual","CP"))

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA deterministic index reduction")
    def test_paired_threshold_backward(self):
        old = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            layout = Layout((20,20,20,1),R=2,r=(1,)*20+(2,)*40)
            decs = [c(layout,gate_type="smooth_step").cuda() for c in (Decoder,training.PairedDecoder)]
            g = torch.Generator(device="cuda").manual_seed(812)
            for _ in range(6):
                x = torch.randn(32,layout.dim,device="cuda",generator=g,requires_grad=True)
                v = torch.randn(32,60,device="cuda",generator=g)
                gs = [dec.events(x)["gate"] for dec in decs]
                self.assertTrue(torch.equal(*gs))
                self.assertTrue(torch.equal(*(torch.autograd.grad(a,x,v)[0] for a in gs)))
        finally:
            torch.use_deterministic_algorithms(old)
