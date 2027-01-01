"""Source-stream identity, immutable A-only decisions and the 103-endpoint budget."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.bnn.gh103 import design as d, selection as s, protocol as p


class DesignTests(unittest.TestCase):
    def test_fixed_map(self):
        tasks=d.tasks()
        self.assertEqual(Counter(t['group'] for t in tasks),dict(zip(d.GROUPS,(25,25,25,20,8))))
        physical=d.prefixes()+tasks
        self.assertEqual(len(set(map(d.key,physical))),128)
        self.assertEqual(sum(t['updates'] for t in physical),196625)
        self.assertEqual({d.key(d.prefix_for(t)) for t in tasks if t['group'] in d.BRANCHES},
                         set(map(d.key,d.prefixes())))
        self.assertEqual([t['run_seed'] for t in d.prefixes()],
                         [9301,9303,9305,9307,9309,9310,9312,9314,9316,9318,9321,9323,9325,
                          9327,9329,9330,9332,9334,9336,9338,9341,9343,9345,9347,9349])
        self.assertEqual(len({t['run_seed'] for t in tasks if t['group']=='3A'}),20)
        self.assertTrue(all(t['run_seed']==d.original(t)['run_seed'] and
                            t['data_seed']==t['target_data_seed'] for t in tasks))
        self.assertEqual({t['run_seed'] for t in tasks if t['group']=='3B'},{9325,9329})
        self.assertEqual(len(p.random_plan()['extra']),27)
        for args in [('3A',9320,5,9320),('3B',9320,1,9310),('1',9300,1,9320)]:
            with self.assertRaises(ValueError):
                d.make(*args)

    def test_a_only_and_empty_pool(self):
        y=np.arange(1000,dtype=float)
        raw=[]
        for i,t in enumerate(d.tasks()):
            pred=y+2000 # deliberately negative validation R2
            if i<5:
                pred[0]=np.nan
            raw.append(s.candidate(t,2000,'',y,pred,500.))
        rows,choices=s.choose(raw[::-1],'r')
        self.assertEqual((len(rows),len(choices),sum(x['pool_size'] for x in choices)),(103,19,95))
        self.assertTrue(choices[0]['missing'])
        self.assertIsNone(choices[0]['source_r'])
        self.assertEqual(sum(x['selected'] for x in rows),18)
        self.assertTrue(all(c['source_r']==min(d.starts(c['source_data_seed'])) for c in choices[1:]))
        self.assertTrue(all(not x['selected'] and x['rank_a'] is None for x in rows if x['group']=='3B'))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            s.lock(root,raw,'r')
            self.assertEqual(s.lock(root,raw,'r',check=True)[1],choices)
            raw[7]['mse_a']=.0001
            with self.assertRaises(ValueError):
                s.lock(root,raw,'r',check=True)

    def test_blind_validation(self):
        with TemporaryDirectory() as tmp:
            root,t=Path(tmp),d.tasks()[0]
            dst=p.folder(root,t)
            p.write(dst/'done.json',dict(steps=2000,numeric_failure='',paired=False))
            ds=p.data_dir(root,t)
            ds.mkdir(parents=True,exist_ok=True)
            np.savez(ds/'validation.npz',a=np.arange(1000),train_mean=1.)
            np.savez(dst/'a.npz',pred=np.arange(1000)+.125)
            a=s.validation(root,t)
            self.assertEqual(a['mse_a'],.125**2)
            self.assertTrue(a['eligible'])
            np.savez(ds/'truth.npz',b=np.full(1000,np.nan))
            np.savez(dst/'arrays.npz',pred_b=np.full(1000,np.nan),gates=np.ones((500,240)))
            self.assertEqual(s.validation(root,t),a)
            with self.assertRaises(ValueError):
                s.choose([a]*103,'r')
