"""Smooth truth identities, post-lock accounting and paired summaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.bnn.activation600 import analysis as a, design as d, projection as p, report, selection, stats
from experiments.bnn.multistart550.datasets import _raw
from experiments.bnn.msi_bnn.common import encode


class FunctionDiagnostics(unittest.TestCase):
    def test_true_zero_and_additive_interactions(self):
        x = np.random.default_rng(91).uniform(-2.5,2.5,(1000,200))
        xp = a.replacements(9300,len(x))
        cal = dict(scale=p.SCALE,omega=1)
        actual = a.truth_diff(x,xp,cal)
        y = p.SCALE*_raw(x,1)
        h = a.tail_terms(x,cal)
        self.assertAlmostEqual(a.prediction(y,y,h)['r2'],1)
        self.assertAlmostEqual(a.prediction(y,0*y,h)['c_h'],0)
        self.assertGreater(a.prediction(y,y,h)['c_h'],.1)
        for k,(i,j) in enumerate(((4,5),(6,7),(8,9))):
            corners = []
            additive = []
            for cols in ((),(i,),(j,),(i,j)):
                edited = x.copy()
                for col in cols:
                    edited[:,col] = xp[:,col-4]
                corners.append(p.SCALE*_raw(edited,1))
                additive.append(np.cos(edited).sum(1))
            np.testing.assert_allclose(a.difference(corners),actual[k],atol=1.e-12)
            for forecast,expected in ((corners,1),(np.zeros_like(corners),0),(additive,0)):
                self.assertAlmostEqual(a.interaction_score(actual[k],a.difference(forecast))['r2_int'],expected)
        self.assertIsNone(a.interaction_score(y*0,y)['r2_int'])

    def test_degree_calibration_and_cross_row_estimator(self):
        x = np.random.default_rng(9).uniform(-2.5,2.5,(32,200))
        y = p.SCALE*_raw(x,1)
        basis = p.matrices(x)
        records = list(p.estimate(basis,y))
        for rec in records:
            deg = rec['degree']
            keys,coefs,mass = p.geometry()[deg]
            self.assertEqual(len(keys),22 if deg==3 else 34)
            self.assertAlmostEqual(mass,p.REFERENCE[deg],places=11)
            self.assertAlmostEqual(coefs[keys.index(((0,deg),))],2*coefs[keys.index(((1,deg),))])
            z = basis[deg]*y[:,None]
            brute = np.mean([zi*zj for i,zi in enumerate(z) for j,zj in enumerate(z) if i!=j],axis=0)
            np.testing.assert_allclose(p.cross_square(z),brute,atol=1.e-13)
            self.assertAlmostEqual(rec['gain'],(2*coefs@z.mean(0)-brute.sum())/2.25)
            self.assertGreater(abs(rec['relative']-1),1.e-4)
        self.assertTrue(all(t['gain']==0 for t in p.estimate(basis,np.zeros(len(y)))))
        self.assertTrue(all(t['gain'] is None for t in p.estimate(basis,None)))

    def test_endpoint_structure_failure_rules(self):
        t = d.make('R','A',9300,0)
        g = np.ones((500,240),bool)
        g[:250,10:200] = False
        g[:250,201:220] = False
        g[250:,221:] = False
        y = np.linspace(-1,1,1000)
        c,_ = selection.candidate(t,2000,'',y,y,g,np.where(g,1.,-1.),0.)
        run = a.endpoint(t,c,dict(steps=2000,numeric_failure='',clip_count=0),dict(gates=g,pred_b=y),dict(b=y))
        self.assertEqual(run['r2'],1)
        self.assertEqual(run['hidden_density'],.05)
        self.assertEqual(run['n_h1'],1)
        self.assertEqual(run['tp'],10)
        self.assertEqual(run['fp'],0)
        self.assertTrue(run['corrected'])
        for x,reason in ((dict(b_sd=.00001),'near_constant'),(dict(r2=-.1),'connected_nonpositive'),
                         (dict(no_route=True),'no_route'),(dict(full_open=True),'full_open'),
                         (dict(numeric_failure='nonfinite',r2=None),'numeric'),
                         (dict(structure_valid=False),'missing_structure')):
            self.assertEqual(a.classify(dict(run,**x))['failure_type'],reason)
        self.assertTrue(a.classify(dict(run,b_sd=.0001,r2=1.e-7))['corrected'])


class ActivationStatistics(unittest.TestCase):
    @staticmethod
    def fixture(pilot):
        pairs = []
        for t in d.pilots() if pilot else d.tasks():
            no_model = t['name']=='T-B' and t['data_seed']==9310
            failure = 'bad' if no_model else ''
            c = {k:t[k] for k in selection.KEYS}
            c.update(steps=0 if failure else t['endpoint'],numeric_failure=failure,
                     structure_valid=True,structure_eligible=t['name']!='S-C',hidden_density=1/(t['r']+1),
                     path_rate=1.,all_selected=t['name']=='S-C',a_error='bad' if failure else '',
                     mse_a=None if failure else 1.,in_band=False)
            pairs.append((c,None if failure else np.ones(1000)))
        rows,choices = selection.choose(pairs,pilot)
        runs = []
        for c in rows:
            scorable = not c['numeric_failure']
            positive = c['name']!='S-C' and c['r']>0
            corrected = scorable and positive
            runs.append(dict(c,success=corrected,corrected=corrected,reclassified=False,unknown=not scorable,
                             fp=c['r'],r2=None if not scorable else c['r']/10,train_s=2.,
                             failure_type='success' if corrected else 'numeric' if not scorable else 'full_open'))
        return runs,rows,choices

    def test_matrix_and_report(self):
        for pilot in (True,False):
            runs,rows,choices = self.fixture(pilot)
            tables = stats.summarize(runs,choices,rows,[],(),pilot)
            self.assertEqual(len(tables['overview.csv']),12)
            self.assertEqual(len(tables['choices.csv']),52 if pilot else 260)
            self.assertEqual(len(tables['policy.csv']),80)
            self.assertEqual(len(tables['paired_by_data.csv']),len(tables['paired.csv'])*(1 if pilot else 5))
            summary = dict(groups=12 if pilot else 60,runs=len(runs),decisions=len(choices),
                           numeric_failures=sum(bool(r['numeric_failure']) for r in runs),
                           overview=tables['overview.csv'])
            encode(summary)
            with TemporaryDirectory() as dest:
                report.render(Path(dest),tables,summary,pilot)
                text = (Path(dest)/'report.md').read_text(encoding='utf8')
                self.assertIn('预检' if pilot else '三次',text)
            if not pilot:
                policies = {(r['name'],r['mode']):r for r in tables['policy.csv']}
                self.assertEqual(policies['S-C','sparse10']['fallback_n'],5)
                self.assertEqual(policies['T-B','sparse10']['missing_n'],1)
                self.assertEqual(policies['R-A','sparse10']['corrected_n'],5)
                self.assertEqual(policies['R-A','best10']['corrected_n'],0)
                self.assertEqual(policies['R-A','best10']['missed_corrected_n'],5)
                self.assertEqual(policies['R-B','gx_single']['planned_n'],25)
                self.assertEqual(policies['R-C','sparse10']['GH_n'],3)
                sparse = next(r for r in tables['paired.csv'] if r['left']=='R-A' and r['mode']=='sparse10'
                              and r['reference_mode']=='best10')
                self.assertAlmostEqual(sparse['delta_r2'],.9)
                self.assertIsNone(sparse['common_delta_r2'])
                self.assertEqual(sparse['r2_improved_n'],5)
                self.assertEqual(sparse['gained_n'],5)

    def test_equal_dataset_weighting_on_missing_predictions(self):
        runs,rows,choices = self.fixture(False)
        for r in runs:
            r['r2'] = 0 if r['data_seed']==9300 else (1 if r['r']==0 else None)
        tab = stats.summarize(runs,choices,rows,[],(),False)
        row = next(x for x in tab['policy.csv'] if x['name']=='R-A' and x['mode']=='single')
        self.assertAlmostEqual(row['r2'],.8)
        self.assertEqual((row['r2_data_n'],row['r2_n_obs']),(5,14))
