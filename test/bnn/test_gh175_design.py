"""Reference grid, physical origin and A-only selection checks."""
from collections import Counter
import unittest
import numpy as np
from experiments.bnn.gh175 import design as d, selection, protocol


class Grid(unittest.TestCase):
    def test_independent_factorial(self):
        seeds=(9300,9310,9320,9330,9340)
        expected={}
        for positive,matrix in [
            (False,(('L1','B2','B3'),('C5','X4','X5'))),
            (True,(('A5','X1','X2'),('X3','X6','X7')))]:
            for b,cells in zip((0.,.05),matrix,strict=True):
                for name,ratio in zip(cells,(15,10,12),strict=True):
                    for i,s in enumerate(seeds):
                        for r in range(1-i%2,10,2):
                            expected[name,s,r]=(positive,ratio,b,s+r,2000)
        rows=d.candidates()
        self.assertEqual(len(rows),300)
        self.assertEqual({(t['name'],t['data_seed'],t['r']):
            (t['config']['init_rule']=='abs_shift',t['config']['ratio'],t['config']['cutoff'],
             t['run_seed'],t['endpoint']) for t in rows},expected)
        self.assertEqual(len(set(t['physical_id'] for t in rows)),300)
        self.assertEqual(Counter(t['source_run'] for t in rows),
                         {d.RUN:175,d.OLD:25,d.PRIOR:25,d.SINGLE:75})
        for t in rows:
            cfg=t['config']
            self.assertEqual(cfg['made_lr'],2e-5)
            self.assertAlmostEqual(cfg['base_lr']/2e-5,cfg['ratio'])
            self.assertEqual(cfg['offset'],.05 if cfg['init_rule']=='abs_shift' else 0.)
            self.assertEqual(t['source_r'],t['r'])
        self.assertEqual({t['run_seed'] for t in d.pilots()},{9470})
        self.assertTrue(all(t['run_seed']!=9470 for t in rows))

    def test_mutually_exclusive_prefix_work(self):
        plan=protocol.source_plan()
        parents={d.key(p):p for p in plan['prefixes']}
        used=Counter()
        for t in plan['tasks']:
            p=d.prefix_for(t)
            self.assertEqual(p,parents[d.key(p)])
            self.assertEqual(p['run_seed'],t['run_seed'])
            self.assertEqual(p['endpoint'],375)
            self.assertEqual(p['config']['cutoff'],0.)
            self.assertEqual(t['updates'],1625)
            for k in set(p['config'])-{'id','name','cutoff'}:
                self.assertEqual(t['config'][k],p['config'][k])
            used[d.key(p)]+=1
        self.assertEqual(Counter(used.values()),{1:75,2:50})
        self.assertEqual(sum(t['updates'] for t in (*plan['prefixes'],*plan['tasks'])),331250)
        self.assertEqual(len(plan['history_tasks']),125)

    def test_no_truth_filter_and_empty_pool(self):
        y=np.arange(1000,dtype=float)/1000
        rows=[]
        for t in d.candidates():
            r=t['r']
            p=y+1.
            failure='nonfinite_gradient' if t['name']=='X7' else ''
            if r in (8,9):
                p[0]=np.nan
            c=selection.candidate(t,2000,failure,y,p,1.)
            c.update(whole_network=True,success=False,r2=-20.,hidden_paths=400.)
            rows.append(c)
        # A tiny positive difference still matters. All other ties use the original r.
        rows[0]['mse_a']=np.nextafter(rows[0]['mse_a'],np.inf)
        result,choices=selection.choose(rows[::-1],'test')
        self.assertEqual(len(choices),60)
        self.assertEqual(choices[0]['run_seed'],9303)
        self.assertEqual(choices[1]['run_seed'],9310)
        self.assertEqual(sum(c['missing'] for c in choices),5)
        self.assertTrue(all(c['r'] is None for c in choices[-5:]))
        self.assertEqual(sum(c['selected'] for c in result),55)
        for row in rows:
            row.update(whole_network=False,success=True,r2=.99,hidden_paths=1.)
        self.assertEqual(choices,selection.choose(rows,'test')[1])
        with self.assertRaises(ValueError):
            selection.choose(rows[1:],'test')
        self.assertFalse(selection.candidate(d.tasks()[0],1999,'',y,y,1.)['eligible'])
        self.assertFalse(selection.candidate(d.tasks()[0],2000,'',y,y[:-1],1.)['eligible'])
