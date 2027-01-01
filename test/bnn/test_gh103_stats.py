"""GH103 post-lock estimands, strict gating and deterministic formal-layout reports."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from experiments.bnn.gh103 import analysis as a, design as d, report, stats
from experiments.bnn.rwf_gating.analysis import interaction_score


def scored(t):
    g = t.get('group', t['recipe'])
    pred = .9 if (t['run_seed']+len(g))%3 else -.012
    tau = (t['run_seed']%11-5)*.01
    s, r = t.get('source_data_seed', t['data_seed']), t['r']
    item = dict(t, group=g, source_data_seed=s, target_data_seed=t['data_seed'], source_r=r,
                pool_id=t.get('pool_id',f'{g}-from{s}-to{s}'), paired=True, numeric_failure='',
                selected=g!='3B' and r==d.starts(s)[0], r2=pred, scorable=True, exact=True, structure_valid=True,
                b_sd=1.e-4, full_open=False, no_route=False, tau0=-tau if g=='1' else tau, c375=tau,
                inputs375=0, inputs375_high=3, both_5_6=True, both_7_8=True, both_9_10=True,
                r2_int_5_6=.51, r2_int_7_8=.5 if r<5 else .9, r2_int_9_10=.7)
    a.old.classify(item)
    return a.gh.recovery(item)


class PostLock(unittest.TestCase):
    def setUp(self):
        self.past = list(map(scored,d.prior_tasks()))
        self.rows = list(map(scored,d.tasks()))

    def test_target_not_used_for_source_and_unpaired_kept(self):
        self.rows[25]['paired'] = False
        self.rows[0]['tau0'] = self.past[0]['tau0'] = 0.
        pairs = stats.pair(self.rows,self.past)
        self.assertEqual(len(pairs),103)
        self.assertEqual(len(stats.selected(pairs,group='3A',source_r=0)),2)
        self.assertEqual(len(stats.selected(pairs,group='3B',run_seed=9325)),4)
        self.assertIsNone(pairs[25]['delta_r2'])
        self.assertIsNotNone(pairs[25]['ref_r2'])
        self.assertEqual(stats.transitions(stats.selected(pairs,group='2A'))['paired'],24)
        self.assertTrue(any(p.get('original_sign')=='zero' and not p['oriented'] for p in pairs))
        p = next(p for p in pairs if p.get('original_sign')=='negative')
        self.assertEqual(p['pos_minus_neg_r2'],p['delta_r2'])
        p = next(p for p in pairs if p.get('original_sign')=='positive')
        self.assertEqual(p['pos_minus_neg_r2'],-p['delta_r2'])
        self.rows[-1]['run_seed'] = self.rows[-1]['target_data_seed']+9
        with self.assertRaises(ValueError):
            stats.pair(self.rows,self.past)

    def test_gh_boundaries_and_missing(self):
        z = self.rows[0]
        for v,k,hit in ((.5,2,False),(.500001,3,True),(None,None,None)):
            row = a.gh.recovery(dict(z,r2=.9,r2_int_7_8=v))
            self.assertEqual((row['K'],row['joint']),(k,hit))
        self.assertIsNone(interaction_score(np.zeros(3),np.ones(3))['r2_int'])
        self.assertFalse(a.old.classify(dict(z,b_sd=9.e-5,r2=.9))['corrected'])
        self.assertTrue(a.old.classify(dict(z,b_sd=1.e-4,r2=.9))['corrected'])
        flags = np.ones((500,240),dtype=bool)
        flags[:250,200:220] = False
        flags[250:,220:] = False
        result = a.gh.structure(flags,(20,20))
        self.assertTrue(result['all_input'] and result['no_route'])
        self.assertFalse(result['full_open'])
        self.assertEqual(result['hidden_paths'],0.)
        agg = stats.aggregate([dict(z,r2=-.2),dict(z,r2=.1),dict(z,r2=None,scorable=False)])
        self.assertAlmostEqual(agg['r2_mean'],-.05)
        self.assertEqual(agg['missing'],1)

    def test_paired_readout(self):
        raw = np.ones((64,240),np.float32)
        raw[:32,0] = .05
        x = dict(gates=raw>0,amplitudes=raw,raw_margin=raw,b=np.ones((3,1000)))
        adjusted = raw.copy()
        adjusted[:,:200] -= .05
        y = dict(x, gates=adjusted>0, amplitudes=adjusted)
        result = a.immediate(stats.selected(self.rows,group='2B')[0],{},x,y)
        self.assertEqual(result['changed_events'],32)
        self.assertEqual(result['delta_x_pip_n'],-1)
        self.assertEqual(result['pred_rmse'],0.)
        with self.assertRaises(ValueError):
            a.immediate(stats.selected(self.rows,group='2B')[0],{},x,dict(y,raw_margin=adjusted))

    def test_render_twice(self):
        pairs = stats.pair(self.rows,self.past)
        choices = [dict(r,missing=False) for r in self.rows+self.past if r['selected']]
        overview = stats.overview(self.rows+self.past,choices)
        self.assertEqual(len(overview),7)
        self.assertEqual(sum(r['pools'] for r in overview),29)
        dynamics = [dict(group='prefix',run_seed=r['run_seed'],draws=64,step=step,readout='natural',
                         corrected=r['corrected'],x_base_c=.2,x_flow_c=.15,x_c=.15,high_x_c=.18,
                         mc_gap_selected=0) for r in self.past[:25] for step in (0,225,375)]
        tables = {'reference.csv':self.past,'runs.csv':self.rows,'paired.csv':pairs,'overview.csv':overview,
                  'immediate.csv':[],'dynamics.csv.gz':dynamics,'resources.csv':[]}
        summary = dict(runs=103,history_runs=50,updates=d.UPDATES,planned_updates=d.UPDATES)
        with TemporaryDirectory() as td:
            path = Path(td)
            report.render(path,tables,summary)
            hashes = {p.name:a.protocol.sha(p) for p in path.iterdir()}
            report.render(path,tables,summary)
            self.assertEqual(hashes,{p.name:a.protocol.sha(p) for p in path.iterdir()})
            self.assertEqual(len(hashes),5)
            for p in path.glob('*.svg'):
                self.assertTrue(ET.parse(p).getroot().tag.endswith('svg'))
            self.assertIn('196,625',(path/'report.md').read_text(encoding='utf8'))
