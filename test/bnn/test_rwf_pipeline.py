"""Finite and missing endpoints, calibrated interactions, and A-only lock regression tests."""
import tempfile
from pathlib import Path
import unittest
import numpy as np

from experiments.bnn.rwf_gating import analysis as a, design as d, selection, protocol
from experiments.bnn.multistart550.datasets import _raw
from experiments.bnn.multistart550.pipeline import save
from experiments.bnn.msi_bnn.common import write


class Cohort(unittest.TestCase):
    def test_seeds_and_exact_design(self):
        plan=protocol.source_plan()
        self.assertEqual(len(plan['tasks']),2400)
        self.assertEqual(len(set(map(d.key,plan['tasks']))),2400)
        self.assertEqual({t['run_seed'] for t in plan['tasks']},set(range(9100,9200)))
        self.assertEqual({t['run_seed'] for t in plan['pilot']},{9250})
        self.assertEqual(sum(t['endpoint'] for t in plan['tasks']),4_800_000)
        self.assertEqual([len(d.STEPS),len(d.HIGH_STEPS)],[24,22])
        self.assertEqual({c['base_id'] for c in d.configs()},
                         {'de0306bcbbd8352c','e964793d27bdcfa4','31042d09b21225d7'})
        for c in d.configs():
            self.assertEqual(c['t_x'],c['warmup']+150*(c['gate'] in ('GH','GL')))
            self.assertEqual(c['t_h'],c['warmup']+150*(c['gate'] in ('GX','GL')))
            self.assertEqual(c['anneal_x'],c['gate'] in ('TX','TB'))
            self.assertEqual(c['anneal_h'],c['gate'] in ('TH','TB'))

    def test_held_out_labels_cannot_enter_a(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[]
            for t in d.tasks()[:10]:
                path=protocol.folder(root,t)
                dest=protocol.data_dir(root,t)
                write(path/'done.json',dict(steps=2000,numeric_failure='numeric' if t['r']==0 else ''))
                y=np.ones(1000)
                save(dest/'validation.npz',a=y,train_mean=1.)
                save(path/'a.npz',pred=y*(1 if t['r'] in (0,1,2) else 1.0001))
                save(dest/'truth.npz',b=y)
                before=selection.validation(root,t)
                save(dest/'truth.npz',b=-100*y,support=np.arange(14,24))
                self.assertEqual(before,selection.validation(root,t))
                self.assertNotIn('config',before)
                self.assertNotIn('b',before)
                rows.append(before)
            locks=list(selection.choose(rows))
            self.assertEqual(len(locks),1023)
            self.assertEqual(sum(s['k']==5 for s in locks),252)
            self.assertIsNone(locks[0]['r'])
            self.assertEqual(locks[30]['r'],1)
            self.assertEqual(locks[-1]['r'],1)
            self.assertFalse(locks[-1]['a_valid'])
            rows[1]['mse_a']=float('nan')
            self.assertEqual(list(selection.choose(rows))[-1]['r'],2)
            for row in rows:
                row.update(mse_a=None)
            self.assertTrue(all(s['r'] is None for s in selection.choose(rows)))

    def test_factorial_intervention_and_calibrated_oracle(self):
        rng=np.random.default_rng(9250)
        x=rng.uniform(-2.5,2.5,(1000,10))
        xp=a.replacements(9250,len(x))
        self.assertTrue(np.array_equal(xp,a.replacements(9250,len(x))))
        self.assertFalse(np.array_equal(xp,a.replacements(9251,len(x))))
        c=dict(scale=.7940303203,omega=2)
        truth=a.truth_diff(x,xp,c)
        for idx in range(3):
            i=4+2*idx
            grid=[x.copy() for _ in range(4)]
            for k in range(4):
                if k&1: grid[k][:,i]=xp[:,i-4]
                if k&2: grid[k][:,i+1]=xp[:,i-3]
            additive=np.array([t[:,i]**3+np.cos(t[:,i+1]) for t in grid])
            product=np.array([t[:,i]*t[:,i+1] for t in grid])
            exact=np.array([c['scale']*_raw(t,2) for t in grid])
            np.testing.assert_allclose(a.difference(additive),0,atol=1.e-14)
            np.testing.assert_allclose(a.difference(product),
                           (x[:,i]-xp[:,i-4])*(x[:,i+1]-xp[:,i-3]),atol=1.e-14)
            np.testing.assert_allclose(a.difference(exact),truth[idx],atol=1.e-14)
            self.assertEqual(a.interaction_score(truth[idx],truth[idx])['r2_int'],1.)
            self.assertEqual(a.interaction_score(truth[idx],a.difference(np.ones_like(exact)))['r2_int'],0.)
            self.assertLess(a.interaction_score(truth[idx],-truth[idx])['r2_int'],0.)
            self.assertIsNone(a.interaction_score(truth[idx]*0,truth[idx])['r2_int'])

    def test_projection_and_joint_gates(self):
        cfg=d.configs()[0]
        rng=np.random.default_rng(77)
        n=1000
        h=rng.normal(size=(n,3))
        b=h.sum(1)
        good=a.prediction(b,b,h)
        self.assertAlmostEqual(good['c_h'],1.)
        self.assertAlmostEqual(good['r2'],1.)
        self.assertLess(a.prediction(b,-b,h)['c_h'],0.)
        g=np.zeros((500,260),bool)
        g[:250,4]=True
        g[250:,5]=True
        g[:250,200:]=True
        s=a.structure(g,g.astype(float),cfg)
        self.assertEqual(s['joint_5_6'],0.)
        self.assertEqual(s['gate_product_5_6'],0.)
        self.assertEqual(s['x_pip_count'],0)
        self.assertEqual(s['path_rate'],.5)
        self.assertEqual(s['hidden_density'],.5)
        self.assertEqual(s['path_density'],.5/200)
        g[:]=False
        self.assertEqual(a.structure(g,np.ones_like(g,float),cfg)['path_rate'],0.)
        a._check_variance(np.array([[1.,3.,4.]]))
        with self.assertRaises(ValueError):
            a._check_variance(np.array([[1.,3.,5.]]))

    def test_historical_success_and_near_constant(self):
        t=d.tasks()[0]
        y=np.linspace(-1.,1.,1000)
        h=np.stack([np.sin(y),np.cos(y),y],axis=1)
        row=dict(steps=2000,numeric_failure='',clip_count=0,mse_a=1.,a_r2=-1.,a_sd=.01,
                 final_train_r2=1.,final_train_mse=0.)
        g=np.zeros((500,260),bool)
        g[:,[0,200,220]]=True
        arr=dict(pred_b=y*1.e-5,gates=g,amplitudes=g.astype(float),pred_train=y)
        r=a._scored(t,row,[],arr,y,h,y)
        self.assertTrue(r['success'] and r['reclassified'] and not r['corrected'])
        arr['pred_b']=-y
        r=a._scored(t,row,[],arr,y,h,y)
        self.assertTrue(r['scorable'] and r['r2']<0 and not r['success'])
        arr['pred_b']=y
        g[:,0:200]=True
        r=a._scored(t,row,[],arr,y,h,y)
        self.assertTrue(r['corrected'] and not r['all_input_gap'])
        g[:]=True
        r=a._scored(t,row,[],arr,y,h,y)
        self.assertTrue(r['full_open'] and r['all_input_gap'] and not r['success'])
        g[:,220:]=False
        r=a._scored(t,row,[],arr,y,h,y)
        self.assertTrue(r['any_hidden_zero'] and r['no_route'] and not r['success'])
        r=a._scored(t,dict(row,steps=774,numeric_failure='nonfinite_elbo'),[],{},y,h,y)
        self.assertTrue(r['unknown'] and r['r2'] is None and not r['corrected'])


if __name__=='__main__':
    unittest.main()
