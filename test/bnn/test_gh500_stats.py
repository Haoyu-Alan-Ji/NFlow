"""Post-lock diagnostics on analytic toy predictions and the complete GH pairing design."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.bnn.gh500 import analysis as a, design as d, stats, report, selection
from experiments.bnn.multistart550.datasets import _raw
from experiments.bnn.msi_bnn.common import encode


class Measurements(unittest.TestCase):
    def test_draw_paths_and_dropped_layers(self):
        for size,expected in ((20,8000),(40,64000)):
            widths = [size]*3
            g = np.ones((500,200+3*size),bool)
            g[:,10:200] = False
            g[:250,201:200+size] = False
            g[250:,201+size:200+2*size] = False
            actual = a.structure(g,widths)
            self.assertEqual(actual['path_max'],expected)
            self.assertEqual(actual['hidden_paths'],size*size)
            self.assertEqual(actual['n_h1'],1)
            self.assertEqual(actual['n_h2'],1)
            self.assertEqual(actual['n_h3'],size)
            self.assertTrue(actual['all_h3'])
            self.assertFalse(actual['all_hidden'])
            probe = a._gate_stats(g,np.ones_like(g),widths)
            for k in ('hidden_density','hidden_paths','path_rate','edges_pruned_mean'):
                self.assertAlmostEqual(probe[k],actual[k])
            g[:,-size:] = False
            self.assertTrue(a.structure(g,widths)['no_route'])

    def test_thresholds_and_missing_values(self):
        for value,k,hit in ((.5,2,False),(.50000001,3,True),(None,None,None)):
            row = a.recovery(dict(r2=.9, r2_int_5_6=value,r2_int_7_8=.8,r2_int_9_10=.7))
            self.assertEqual(row['K'],k)
            self.assertEqual(row['joint'],hit)
            self.assertTrue(row['r90'])
        self.assertFalse(a.recovery(dict(row,r2=.8999999,r2_int_5_6=.9))['joint'])
        for options,cause in (({},'success'),({'b_sd':9e-5},'near_constant'),({'r2':-.1},'connected_nonpositive'),
                              ({'full_open':True},'full_open'),({'no_route':True},'no_route')):
            r = dict(structure_valid=True,r2=.9,b_sd=1.e-4,full_open=False,no_route=False)
            self.assertEqual(a.old.classify(dict(r,**options))['failure_type'],cause)

    def test_four_corners(self):
        x = np.random.default_rng(36).uniform(-2.5,2.5,(120,200))
        xp = a.replacements(9300,len(x))
        cal = dict(omega=1,scale=a.projection.SCALE)
        truth = a.truth_diff(x,xp,cal)
        for i in range(3):
            corners = []
            for replace in ((),(0,),(1,),(0,1)):
                z = x.copy()
                for j in replace:
                    z[:,4+2*i+j] = xp[:,2*i+j]
                corners.append(z)
            for fun,known in ((lambda z:cal['scale']*_raw(z,1),1),
                              (lambda z:z[:,0]*0,0),(lambda z:z[:,:10].sum(1),0)):
                pred = a.difference(np.array([fun(z) for z in corners]))
                self.assertAlmostEqual(a.interaction_score(truth[i],pred)['r2_int'],known)


def fixture(pilot=False):
    runs,rows,choices = [],[],[]
    for historical in ((False,) if pilot else (True,False)):
        tasks = list(map(d.historical,d.prior_tasks())) if historical else d.pilots() if pilot else d.tasks()
        eligible = []
        for t in tasks:
            fail = t['name']=='G-L1' and t['data_seed']==9300
            y = np.zeros(1000)
            eligible.append(selection.candidate(t,0 if fail else t['endpoint'],'bad' if fail else '',
                                                y,y+t['r'],0.))
        candidates,locks = selection.choose(eligible,'revision',pilot,historical)
        rows.extend(candidates)
        choices.extend(locks)
        for t,c in zip(tasks,candidates,strict=True):
            fail = bool(c['numeric_failure'])
            g = np.ones((500,200+sum(t['config']['hidden'])),bool)
            g[:,10:200] = False
            y = np.linspace(-1,1,1000)
            fit = dict(steps=c['steps'],numeric_failure=c['numeric_failure'],clip_count=0,
                       data_hash='data',split_hash='split')
            arrays = {} if fail else dict(gates=g,pred_b=y if t['r']>=4 else .4*y)
            r = a.endpoint(t,c,fit,arrays,dict(b=y))
            r.update(origin=c['source'],batch=c['source_run'],replacement_sha='same')
            if not fail:
                r.update(r2_int_5_6=.9,r2_int_7_8=.7,r2_int_9_10=.8 if t['r']>=4 else .1)
            runs.append(a.recovery(r))
    return runs,choices,rows


class Tables(unittest.TestCase):
    def test_end_to_end(self):
        for pilot in (False,True):
            runs,choices,rows = fixture(pilot)
            tables = stats.summarize(runs,choices,rows,[],(),pilot)
            self.assertEqual(len(tables['overview.csv']),20 if pilot else 24)
            self.assertEqual(len(tables['alignment.csv']),10 if pilot else 300)
            self.assertEqual(len(tables['paired_by_data.csv']),len(tables['paired.csv'])*(1 if pilot else 5))
            summary = dict(runs=len(runs),decisions=len(choices),numeric_failures=5,overview=tables['overview.csv'],
                           tables={k:len(v) for k,v in tables.items()})
            encode(summary)
            with TemporaryDirectory() as root:
                report.render(Path(root),tables,summary,pilot)
                text = (Path(root)/'report.md').read_text('utf8')
                self.assertIn('独立预检' if pilot else '9329',text)
            if not pilot:
                self.assertEqual(len(tables['focus9320.csv']),120)
                self.assertEqual(sum(c['missing'] for c in tables['choices.csv']),1)
                missed = [m for m in tables['missed.csv'] if m['name']=='S-H2' and m['target']=='joint']
                self.assertEqual(len(missed),15)
                self.assertTrue(all(r['rank_a']>=3 for r in missed))
                row = next(r for r in tables['overview.csv'] if r['name']=='G-L1')
                self.assertEqual(row['corrected_coverage_n'],4)
                self.assertEqual(row['joint_not_chosen_n'],4)
                self.assertEqual(row['single_corrected_n'],20)
                self.assertTrue(row['twenty_of_25'])

    def test_did_and_pairing(self):
        runs,choices,rows = fixture()
        for r in runs:
            r['r2'] = {'C-GH':.75,'L2':.35,'L1':.41,'B-GH':.31}.get(r['recipe'],.58)
        tables = stats.summarize(runs,choices,rows,[],(),False)
        for r in tables['paired.csv']:
            if r['left_ref']:
                self.assertAlmostEqual(r['delta_r2'],.3)
        first = choices[0]
        first['r'] += 2
        with self.assertRaises(ValueError):
            stats.summarize(runs,choices,rows,[],(),False)
