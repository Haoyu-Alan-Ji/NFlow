"""Independent controls for the ten-start grid, noise pairing and corner truth."""
import math
import unittest
import numpy as np
from experiments.bnn import design as original
from experiments.bnn.x6ten import design as d, datasets as data, protocol
from experiments.bnn.rwf_gating.analysis import difference, replacements, truth_diff
from experiments.bnn.multistart550.datasets import _extend, seed_map


class TenStartDesign(unittest.TestCase):
    def test_grid(self):
        matrix={'W1':(200,1),'W2':(200,2),'W3':(200,3),'P1000':(1000,1)}
        expected={(name,s,r):(*pair,r%2==1-j%2) for name,pair in matrix.items()
                  for j,s in enumerate(range(9300,9350,10)) for r in range(10)}
        tasks=d.candidates()
        self.assertEqual({(t['name'],t['data_seed'],t['r']):(t['p'],t['omega'],t['fixed5'])
                          for t in tasks},expected)
        self.assertEqual((len(d.tasks()),len(d.historical()),len(set(t['physical_id'] for t in tasks))),
                         (175,25,200))
        self.assertEqual(sum(t['updates'] for t in tasks),350000)
        for t in tasks:
            self.assertEqual(t['run_seed'],t['data_seed']+t['r'])
            self.assertEqual(t['source_run']==d.PRIOR,t['fixed5'] and t['name']=='W1')
            self.assertEqual(d.boundaries(t['config']),(225,375,2000))
            self.assertNotEqual(t['run_seed'],d.PILOT)
        self.assertEqual(len(protocol.source_plan()['streams']['models']),102)

    def test_paired_truth(self):
        cal=data.calibration()
        group=data.generate_group(d.PILOT,cal)
        seeds=seed_map(d.PILOT)
        raw,val=original.generate(d.PILOT,'sine'),original.generate(seeds['a'],'sine')
        tr,te=raw['train_idx'],raw['test_idx']
        for name,row in group.items():
            scene,p,w=d.SCENARIOS[name]
            spec=cal['scenarios'][scene]
            u=np.sinc(2.5*w/np.pi)
            v=np.sinc(5*w/np.pi)
            scale=1.5/math.sqrt(3*(1-v*v)+.5+2*u*u*(1-v))
            self.assertAlmostEqual(spec['scale'],scale,14)
            def signal(x):
                x=x[:,:10].astype(float)
                s=np.sin(w*(x[:,::2]+x[:,1::2])).sum(axis=1)+np.sin(w*(x[:,0]+x[:,2]))
                return scale*(s+(x[:,0]*x[:,1]+x[:,2]*x[:,3])*.24)
            np.testing.assert_allclose(row['y']-signal(row['x']),raw['noise'][tr],atol=3.e-6,rtol=0)
            np.testing.assert_allclose(row['ya']-signal(row['xa']),val['noise'][:1000],atol=3.e-6,rtol=0)
            np.testing.assert_allclose(row['b'],signal(row['xb']),atol=2.e-6,rtol=0)
            if p>200:
                np.testing.assert_array_equal(row['x'],_extend(raw['X'],seeds['append'])[tr,:p])
                np.testing.assert_array_equal(row['xb'],_extend(raw['X'],seeds['append'])[te,:p])
                np.testing.assert_array_equal(row['xa'],_extend(val['X'][:1000],seeds['append_a'])[:,:p])
            xp=replacements(d.PILOT,1000)
            truth=truth_diff(row['xb'],xp,spec)
            for j in (0,2,4):
                predicted=[]
                for cols in ([],[j],[j+1],[j,j+1]):
                    x=row['xb'].copy()
                    x[:,[4+c for c in cols]]=xp[:,cols]
                    predicted.append(signal(x))
                np.testing.assert_allclose(truth[j//2],difference(np.stack(predicted)),atol=1e-13,rtol=0)
