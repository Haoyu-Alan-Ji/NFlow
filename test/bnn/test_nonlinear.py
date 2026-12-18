import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from Python.bnn.model import Layout
from Python.bnn.train import initialize
from experiments.bnn.homogeneous import training as ht
from experiments.bnn.nonlinear import measure, shapes
from experiments.bnn.nonlinear.perturb import adjust
from experiments.bnn.nonlinear.plans import arms


class Experiment(unittest.TestCase):
    def test_holdout_intervals_never_mix_shapes(self):
        from experiments.bnn.nonlinear.holdplot import intervals
        diff=np.random.default_rng(83).normal(size=(5,10,3))+np.arange(5)[:,None,None]*100.
        ix=np.random.default_rng(691322).integers(10,size=(10000,10))
        limits=intervals(diff)
        self.assertEqual(limits.shape,(2,5,3))
        for i in range(5):
            for k in range(3):
                ref=np.quantile(diff[i,:,k][ix].mean(axis=1),[.025,.975])
                np.testing.assert_allclose(limits[:,i,k],ref)

    def test_hard_screen_respects_only_estimated_indices(self):
        from experiments.bnn.nonlinear.engine import screen_only
        m=self.make()
        keep=[12,55,89,173,175,190,191,192]
        x=torch.randn(11,200)
        z,_=m.sample_posterior(6)
        masked=x.clone()
        masked[:,np.setdiff1d(np.arange(200),keep)]=0
        reference=m.decoder(masked,z,force_all_on=True)
        screen_only(m,keep)
        self.assertTrue(torch.equal(reference,m.decoder(x,z,force_all_on=True)))
        with self.assertRaises(ValueError):
            m.decoder(x,z)

    def test_projection_marginals_and_direction(self):
        for name in ("linear","quadratic","half_inc","tanh_turn","sign","product"):
            data=shapes.generate(562,name)
            out=measure.projections(data,data["signal"][data["test_idx"]])
            self.assertLess(out["outside"],1e-13)
            self.assertLess(out["coef_abs_error"].max(),1e-7)
            if name in ("half_inc","tanh_turn"):
                self.assertLess(out["D_true"],0)
            if name in ("linear","quadratic"):
                self.assertAlmostEqual(out["U_true"],.3)

    def make(self):
        return initialize(torch.ones(20,200),torch.arange(20).float(),
                          Layout((200,20,20,1),2,(1,)*200+(2,)*40),102,
                          K_flow=2,flow_hidden_units=4)

    def test_affine_residual_respects_postflow_sd_and_center(self):
        for label,factor in (("small",.5),("large",2)):
            model=self.make()
            loc=model.q0.loc
            sd=model.q0.raw_log_scale.clamp(-5,2).exp()
            j=model.layout.J
            target=sd.detach().clone()
            target[:j]*=factor
            adjust(model,dict(seed=561,arm=arms()["sd_"+label]))
            test=model.q0.raw_log_scale.clamp(-5,2).exp()
            z=torch.stack((loc,loc+test,loc-test))
            transformed,_=model.flow(z,return_logdet=True)
            torch.testing.assert_close(transformed,torch.stack((loc,loc+target,loc-target)))

    def test_direction_and_gate_isolation(self):
        model=self.make()
        init=model.q0.loc.detach().clone()
        for label,ratio in (("jitter1",1.),("jitter_small",.5),("jitter_large",2.)):
            m=self.make()
            before=torch.get_rng_state()
            adjust(m,dict(seed=561,arm=arms()[label]))
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            delta=m.q0.loc.detach()-init
            self.assertFalse(delta[m.layout.J:].any())
            if ratio==1.:
                ref=delta
            torch.testing.assert_close(delta,ref*ratio)
        adjust(model,dict(seed=561,arm=arms()["matched_moment"]))
        ref=self.make()
        def energy(m,r):
            return (m.q0.loc[r].square()+(2*m.q0.raw_log_scale[r]).exp()).mean()
        for p in model.layout.blocks:
            for r in p:
                torch.testing.assert_close(energy(model,r),energy(ref,r))

    def test_adam_rng_resume(self):
        # A compact full 300-update first segment followed by the same next draw and step.
        def create():
            model=initialize(torch.eye(3),torch.ones(3),Layout((3,2,1),2,(1,1,1,2,2)),17,
                             K_flow=1,flow_hidden_units=4)
            return model,torch.optim.Adam(model.parameters(),lr=.0003)
        def update(m,opt,open_):
            opt.zero_grad(set_to_none=True)
            z,q=m.sample_posterior(4)
            loss=-(m.log_likelihood(z,force_all_on=open_)+m.log_prior(z)-q).mean()
            loss.backward()
            opt.step()
            return z,loss
        m,opt=create()
        for _ in range(300):
            update(m,opt,True)
        cfg={"seed":17}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"epoch300.pt"
            hist=torch.randn(300,10)
            ht.checkpoint(path,m,opt,cfg,hist,5.)
            y,loss=update(m,opt,False)
            n,adam=create()
            restored,_=ht.restore(path,n,adam,cfg)
            self.assertTrue(torch.equal(hist,restored))
            pred,value=update(n,adam,False)
            self.assertTrue(torch.equal(y,pred) and torch.equal(value,loss))
            for a,b in zip(m.parameters(),n.parameters()):
                self.assertTrue(torch.equal(a,b))
            with self.assertRaises(ValueError):
                ht.restore(path,n,adam,{"seed":19})
