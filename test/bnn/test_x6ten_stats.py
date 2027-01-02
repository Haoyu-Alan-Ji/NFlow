"""X6 ranking, subset-specific limits, paired estimates and frozen replay."""
import csv
import gzip
import io
from itertools import combinations
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.bnn.x6ten import design as d, selection as a, stats
from experiments.bnn.x6ten.protocol import read, sha


def candidate(t):
    r = t['r']
    return dict(t, steps=t['endpoint'], numeric_failure='', eligible=True,
                mse_a=1.+r/50., all_hidden=r%3==0, a_error='')


def outcome(r):
    level = r['r']
    return dict(r, structure_valid=True, n_h1=20, n_h2=20 if r['all_hidden'] else 19,
                hidden_paths=400.-level, hidden_sparsity=level/400, fp=1, fn=0, exact=False,
                scorable=True, corrected=level!=0, r2=-.1 if level==0 else .8, K=2, k2=True, k3=False,
                r2_int_5_6=.5,r2_int_7_8=.6,r2_int_9_10=.8,
                both_5_6=True,both_7_8=True,both_9_10=True,wall_s=11.,train_s=10.)


class X6Rules(unittest.TestCase):
    def test_masks_ties_relative_limit_and_majority(self):
        for p in (200,1000):
            gates=np.ones((500,p+40),bool)
            gates[:,:p]=False
            self.assertTrue(a.hidden_full(gates,p))
            gates[:250,p]=False
            self.assertFalse(a.hidden_full(gates,p))
            gates[0,p]=True
            self.assertTrue(a.hidden_full(gates,p))
            gates[:250,-1]=False
            self.assertFalse(a.hidden_full(gates,p))
        pool=[candidate(t) for t in d.candidates()[:10]]
        for c in pool:
            c.update(mse_a=1. if c['r']<5 else 1.1,all_hidden=c['r']<5)
        pool.reverse()
        self.assertEqual(a.decide(pool,10,'ordinary')['r'],0)
        self.assertEqual(a.decide(pool,10,'tolerance')['r'],5)
        self.assertEqual(a.decide(pool,10,'majority')['reason'],'no_strict_majority')
        pool[-1].update(eligible=False,numeric_failure='numerical',mse_a=None)
        self.assertEqual(a.decide(pool,10,'majority')['r'],5)
        for r in pool[:5]:
            r['mse_a']=math.nextafter(1.1,math.inf)
        self.assertEqual(a.decide(pool,10,'tolerance')['reason'],'outside_tolerance')
        self.assertEqual(a.decide(pool[5:],5,'tolerance')['reason'],'no_nonfull')
        for r in pool:
            r.update(eligible=False,mse_a=None)
        self.assertTrue(a.decide(pool,10,'tolerance')['missing'])

    def test_independent_enumeration_and_no_b_selection(self):
        rows=[candidate(t) for t in d.candidates()]
        for i,r in enumerate(rows):
            r['mse_a']= [1.,1.2,1.31,1.4,1.43,1.15,1.23,1.79,1.12,1.07][i%10]
            r['all_hidden']=r['r'] in (0,1,3,4,6,7,9)
        locks, subsets=a.decisions(rows)
        self.assertEqual((len(locks),len(subsets)),(100,10080))
        lookup={(c['name'],c['data_seed'],c['subset'],c['rule']):c for c in subsets}
        for i in range(0,200,10):
            pool=rows[i:i+10]
            for subset in combinations(range(10),5):
                best=sorted((pool[r] for r in subset),key=lambda x:(x['mse_a'],x['r']))
                alt=next((r for r in best if not r['all_hidden'] and r['mse_a']<=1.1*best[0]['mse_a']),best[0])
                for mode,winner in [('ordinary',best[0]),('tolerance',alt)]:
                    key=(pool[0]['name'],pool[0]['data_seed'],''.join(map(str,subset)),mode)
                    self.assertEqual(lookup[key]['r'],winner['r'])
                    self.assertEqual(lookup[key]['limit'],1.1*best[0]['mse_a'])
        for r in rows:
            r.update(r2=1-r['r'],K=r['r']%4,hidden_paths=400-r['r'],corrected=False,fp=0,fn=0)
        self.assertEqual((locks,subsets),a.decisions(rows[::-1]))

    def test_real_historical_controls(self):
        from experiments.bnn.x6ten import PRIOR,BASE
        import subprocess
        file = 'results/bnn/gh175/'+PRIOR+'/runs.csv'
        path=Path(__file__).resolve().parents[2]/file
        try:
            content=path.read_bytes()
        except (FileNotFoundError,PermissionError):
            if not (path.parents[4]/'.git').exists():
                self.skipTest('Windows repository historical audit only')
            content=subprocess.check_output(['git','show',BASE+':'+file],cwd=path.parents[4])
        reference={int(x['run_seed']):x for x in csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
                   if x['name']=='X6'}
        self.assertEqual(len(reference),25)
        winners=[]
        for seed in d.CONFIRM:
            pool=[]
            for t in d.historical():
                if t['data_seed']!=seed:
                    continue
                c=reference[t['run_seed']]
                pool.append(dict(t,mse_a=float(c['mse_a']),eligible=c['eligible']=='True',
                                 all_hidden=c['all_hidden']=='True'))
            first=a.decide(pool,5,'ordinary')
            picked=a.decide(pool,5,'tolerance')
            self.assertEqual(first['r'],picked['r'])
            winners.append(picked['run_seed'])
            if seed==9310:
                self.assertEqual((picked['first_nonfull_rank'],picked['first_nonfull_run_seed']),(3,9312))
                self.assertAlmostEqual(picked['first_nonfull_mse'],1.65334,places=5)
                self.assertAlmostEqual(picked['limit'],1.54182,places=5)
                self.assertEqual(picked['reason'],'outside_tolerance')
        self.assertEqual(winners,[9307,9318,9325,9332,9343])

    def test_recompute_and_missing(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            pairs=[candidate(t) for t in d.candidates()]
            for c in pairs[50:60]:
                c.update(eligible=False,numeric_failure='nonfinite',mse_a=None,all_hidden=None)
            rows,choices=a.lock(root,pairs,'test')
            self.assertEqual(a.lock(root,pairs[::-1],'test',check=True),(rows,choices))
            self.assertEqual(read(root/'decisions/frozen.json')['subsets'],5040)
            runs=[outcome(r) for r in rows]
            for r in runs[50:60]:
                r.update(unknown=True,r2=None,scorable=False,corrected=False,K=None,k2=None,k3=None,
                         structure_valid=False)
            for i in (1,2):
                out=root/str(i)
                summary=stats.summarize(out,runs,choices,dict(root=root,revision='test'))
                self.assertEqual(summary['missing_pools'],1)
                self.assertEqual(summary['tables'],dict(zip(
                    ('overview.csv','choices.csv','pools.csv','paired.csv','cost.csv','subsets.csv.gz','subset_summary.csv'),
                    (20,100,40,100,4,10080,48),strict=True)))
                ten=next(r for r in summary['overview'] if r['name']=='W2' and r['mode']=='ten_plain')
                self.assertEqual(ten['chosen_r2_n'],4)
                self.assertIsNone(ten['chosen_r2_mean'])
                self.assertAlmostEqual(ten['chosen_available_r2_mean'],-.1)
                self.assertEqual(ten['chosen_recovered_5_6'],0)
                with gzip.open(out/'subsets.csv.gz','rt',encoding='utf8') as stream:
                    self.assertEqual(sum(1 for _ in csv.DictReader(stream)),10080)
            self.assertEqual({f.name:sha(f) for f in (root/'1').iterdir()},
                             {f.name:sha(f) for f in (root/'2').iterdir()})
            runs[1]['mse_a']=0.
            with self.assertRaises(ValueError):
                stats.summarize(root/'3',runs,choices,dict(root=root,revision='test'))
            with self.assertRaises(ValueError):
                a.lock(root,pairs[1:],'test',check=True)
