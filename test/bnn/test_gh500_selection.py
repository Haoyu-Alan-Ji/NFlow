"""A-only selection and the separation of new and historical Smooth cohorts."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from experiments.bnn.gh500 import design as d, selection as s, protocol


def roster(tasks):
    y=np.linspace(-1,1,1000,dtype=np.float32)
    return [s.candidate(t,t['endpoint'],'',y,np.full_like(y,5),0.) for t in tasks]


class GHSelection(unittest.TestCase):
    def test_starts(self):
        plan=protocol.source_plan()
        new,old=plan['tasks'],plan['history_tasks']
        keys=list(map(d.key,new+old))
        self.assertEqual(len(set(keys)),600)
        self.assertEqual(len(set(t['config_id'] for t in new)),20)
        self.assertEqual(len(set(t['run_seed'] for t in old)),25)
        for t in new+old:
            self.assertEqual(t['run_seed'],t['data_seed']+t['r'])
            self.assertEqual(t['gate'],'GH')
            self.assertEqual(t['r']%2,int(t['data_seed'] in (9300,9320,9340)))
        for cfg in d.configs():
            ts=225+cfg['window']
            self.assertLessEqual(set([ts,ts+1,ts+25]),set(d.checkpoints(cfg)))
            self.assertEqual(set(d.diff(cfg)),{225,375,ts,2000})
        with self.assertRaises(ValueError):
            d.make('G','C-GH',9320,9)

    def test_negative_tie_empty_and_truth_blind(self):
        candidates=roster(d.tasks())
        rows,choices=s.choose(candidates[::-1],'test')
        self.assertEqual((len(rows),len(choices)),(500,100))
        self.assertTrue(all(r['a_r2']<0 and r['eligible'] for r in rows))
        self.assertEqual([r['rank_a'] for r in rows[:5]],[1,2,3,4,5])
        for i,c in enumerate(candidates):
            c.update(r2=i,all_selected=i%2==0,fp=i,gates=None,success=False)
        self.assertEqual(choices,s.choose(candidates,'test')[1])
        for row in candidates[:5]:
            row.update(mse_a=None,numeric_failure='nan',eligible=False,a_error='numeric_failure')
        candidates[6]['mse_a']=np.nextafter(candidates[5]['mse_a'],0.).item()
        rows,choices=s.choose(candidates,'test')
        self.assertTrue(choices[0]['missing'])
        self.assertIsNone(choices[0]['r'])
        self.assertEqual(choices[0]['reason'],'no_eligible_candidate')
        self.assertEqual(choices[1]['r'],candidates[6]['r'])
        self.assertFalse(any(r['selected'] for r in rows[:5]))
        with self.assertRaises(ValueError):
            s.choose(candidates[1:]+[candidates[-1]],'test')

    def test_only_finite_complete(self):
        t=d.tasks()[0]
        y=np.ones(1000,dtype='f')
        for n,err,p in [(1999,'',y),(2000,'inf',y),(2000,'',np.array([])),(2000,'',y*np.nan)]:
            self.assertFalse(s.candidate(t,n,err,y,p,0.)['eligible'])
        self.assertEqual(s.candidate(t,2000,'',y,y,0.)['mse_a'],0.)

    def test_lock(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            c=roster(d.tasks())
            s.lock(root,c,'rev')
            s.lock(root,c[::-1],'rev',check=True)
            c[1]['mse_a']-=1
            with self.assertRaises(ValueError):
                s.lock(root,c,'rev',check=True)
        old=roster(list(map(d.historical,d.prior_tasks())))
        self.assertEqual(len(s.choose(old,'prior',history=True)[1]),20)
        with self.assertRaises(ValueError):
            s.choose(old,'new')
