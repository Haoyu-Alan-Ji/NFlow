"""Independent enumeration, source provenance and the A-only decision interface."""
from collections import Counter
import unittest
import numpy as np

from experiments.bnn.gh425 import OLD, PRIOR, RUN, design as d, selection as sel, protocol


class Study(unittest.TestCase):
    def test_one_factor_grid(self):
        cases=d.candidates()
        originals={9300:range(1,10,2),9310:range(0,10,2),9320:range(1,10,2),
                   9330:range(0,10,2),9340:range(1,10,2)}
        a=[('abs',0.),('shift',.05),('shift',.1),('shift',.15),('abs_shift',.05)]
        b=[(.00012,.00002),(.0002,.00002),(.00024,.00002),(.0004,.00002),
           (.0006,.00002),(.00015,.00001),(.0003,.00001)]
        c=[-.05,-.02,.01,.02,.05,.1,.2]
        values={'L1':('raw',0.,.0003,.00002,0.)}
        values.update({f'A{i}':(*x,.0003,.00002,0.) for i,x in enumerate(a,1)})
        values.update({f'B{i}':('raw',0.,*x,0.) for i,x in enumerate(b,1)})
        values.update({f'C{i}':('raw',0.,.0003,.00002,x) for i,x in enumerate(c,1)})
        self.assertEqual(len(cases),500)
        self.assertEqual({(t['name'],t['data_seed'],t['run_seed']) for t in cases},
            {(name,s,s+r) for name in values for s,indices in originals.items() for r in indices})
        for t in cases:
            cfg=t['config']
            self.assertEqual(values[t['name']],tuple(cfg[x] for x in
                ('init_rule','offset','base_lr','made_lr','cutoff')))
            self.assertEqual(d.boundaries(cfg),(225,375,2000))
            self.assertEqual(cfg['hidden'],[20,20])
            self.assertEqual(t['endpoint'],2000)
        manifest=protocol.source_plan()
        self.assertEqual(set(manifest['configs']),set(values))
        self.assertEqual(len({t['config_id'] for t in cases}),20)
        self.assertEqual(Counter(t['updates'] for t in cases),{0:75,2000:275,1625:150})
        self.assertEqual(len({d.key(t) for t in manifest['tasks']}),425)
        self.assertEqual(sum(t['updates'] for t in manifest['tasks']),793750)
        self.assertEqual(len({t['physical_id'] for t in cases}),489)
        self.assertEqual(len({t['physical_id'] for t in manifest['history_tasks']}),64)
        self.assertEqual(len({t['pool_id'] for t in cases}),100)
        self.assertEqual(len({d.key(d.prefix_for(t)) for t in d.tasks() if t['group']=='C'}),25)
        self.assertEqual(len({d.key(t) for t in manifest['pilot']}),17)
        self.assertTrue({t['run_seed'] for t in cases}.isdisjoint(t['run_seed'] for t in manifest['pilot']))

    def test_ordinary_pools_do_not_use_truth(self):
        def trials():
            y=np.zeros(1000,np.float32)
            for t in d.candidates():
                rs=t['run_seed']
                # A1's winner can come from either archive, even when its first candidate did not.
                p=np.full(1000,(10-t['r'])/10,np.float64)
                error=''
                if t['pool_id']=='B2-9300':
                    error='nonfinite_gradient'
                if t['pool_id']=='B4-9310':
                    p.fill(1.0 if rs in (9312,9316) else np.nextafter(1.,2.))
                if t['pool_id']=='C1-9340':
                    p.fill(np.nan)
                yield sel.candidate(t,2000,error,y,p,1.)
        rows=list(trials())
        ranked,locked=sel.choose(rows,'test')
        self.assertEqual(len(locked),100)
        self.assertEqual(sum(c['missing'] for c in locked),2)
        self.assertEqual(sum(c['selected'] for c in ranked),98)
        self.assertEqual(sum(c['source']=='recombined' for c in ranked),25)
        by_id={x['pool_id']:x for x in locked}
        self.assertEqual(by_id['B4-9310']['run_seed'],9312)
        self.assertIsNone(by_id['B2-9300']['source_run'])
        for c in ranked:
            if c['selected']:
                w=by_id[c['pool_id']]
                for k in ('physical_id','source_revision','source_run','mse_a','r'):
                    self.assertEqual(c[k],w[k])
        altered=[dict(c,b=-c['r'],r2=-99.,corrected=False,TP=10,FP=200,K=0) for c in reversed(rows)]
        self.assertEqual(sel.choose(altered,'test')[1],locked)
        with self.assertRaises(ValueError):
            sel.choose(rows[:-1]+rows[:1],'test')
        with self.assertRaises(ValueError):
            sel.choose([dict(rows[0],physical_id='changed'),*rows[1:]],'test')

    def test_positive_sources(self):
        positions=d.historical()
        sources=Counter(t['source_run'] for t in positions if t['name']=='A1')
        self.assertEqual(sources,{OLD:11,PRIOR:14})
        for t in positions:
            name=t['name']
            run,raw=d.origin(name,t['data_seed'],t['r'])
            self.assertEqual(raw['run_seed'],t['run_seed'])
            expected='2B' if name=='C5' else '1' if name=='A1' and d.original_m(t['run_seed'])<0 else 'S-L1'
            self.assertEqual(raw['name'],expected)
            self.assertNotEqual(run,RUN)
            self.assertEqual(t['physical_id'],run+'/'+d.key(raw))


if __name__=='__main__':
    unittest.main()
