"""Post-selection checks on a full artificial grid, including failures and empty pools."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import numpy as np
from experiments.bnn.gh175 import design as d, report, selection, stats as s
from experiments.bnn.gh500 import analysis as gh


def fake(pilot=False):
    rows=[]
    for t in d.pilots() if pilot else d.candidates():
        n,cfg=t['name'],t['config']
        i=0 if pilot else d.starts(t['data_seed']).index(t['r'])
        shifted=n=='X7'
        params=s.pick(cfg,('init_rule','offset','base_lr','made_lr','ratio','cutoff'))
        score=.8+.01*i+.03*shifted
        row=dict(s.pick(t,selection.KEYS),**params,tau0=.02,mse_a=1.+abs(i-int(shifted)),
                 mse_a_constant=2.,steps=t['endpoint'],eligible=True,a_error='',numeric_failure='',
                 r2=score,scorable=True,corrected=True,unknown=False,hidden_paths=100.+i+3*shifted,
                 hidden_sparsity=.75,fn=0,fp=0,exact=True)
        row.update(dict.fromkeys(gh.INTERACTIONS,.6))
        row.update(dict.fromkeys(('recovered_5_6','recovered_7_8','recovered_9_10'),True))
        rows.append(gh.recovery(row))
    return selection.choose(rows,'test',pilot)


class TestGH175(unittest.TestCase):
    def test_switches_and_did(self):
        runs,choices=fake()
        for r in runs:
            if r['name']=='X7' and r['data_seed']==9300 and r['selected']:
                r.update(corrected=False,full_open=True)
        tables=s.tabulate(runs,choices)
        self.assertEqual([len(tables[k+'.csv']) for k in
                          ('overview','choices','paired','by_data','paired_summary','cohorts','factorial')],
                         [12,60,775,155,186,300,42])
        self.assertFalse(s.count(tables['paired.csv'],'same_trajectory'))
        items=[v for v in tables['by_data.csv'] if (v['baseline'],v['name'])==('X2','X7')]
        self.assertEqual(len(items),5)
        self.assertFalse(items[0]['corrected'])
        self.assertTrue(items[0]['full_open'])
        for v in items:
            self.assertTrue(v['switched'])
            self.assertAlmostEqual(v['fixed_r2'],.03)
            self.assertAlmostEqual(v['switch_r2'],.01)
            self.assertAlmostEqual(v['contribution'],.008)
            self.assertEqual(v['fixed_hidden_paths'],3)
            self.assertEqual(v['switch_hidden_paths'],1)
        effects={v['effect']:v for v in tables['factorial.csv'] if v['data_seed'] is None}
        self.assertAlmostEqual(effects['init_x_gate_ratio12']['did_r2'],.04)
        self.assertAlmostEqual(effects['init_x_gate_ratio12']['did_pool_success_rate'],-.04)
        self.assertAlmostEqual(effects['init_x_ratio12_b05']['did_r2'],.04)
        self.assertAlmostEqual(effects['init_x_ratio12_b0']['did_r2'],0.)

    def test_no_censoring(self):
        runs,_=fake()
        for r in runs:
            if r['name']=='L1' and r['selected'] and r['data_seed']==9300:
                r.update(r2=-1.,corrected=False)
            if r['name']=='X7' and r['selected'] and r['data_seed']==9300:
                r.update(r2=None,scorable=False,corrected=False,unknown=True)
            if r['name']=='B3' and r['data_seed']==9320:
                r.update(mse_a=None,eligible=False,a_error='invalid')
        tables=s.tabulate(*selection.choose(runs,'test'))
        rows={r['name']:r for r in tables['overview.csv']}
        self.assertAlmostEqual(rows['L1']['chosen_r2_mean'],(-1.+4*.8)/5)
        self.assertEqual(rows['L1']['chosen_corrected'],4)
        self.assertEqual(rows['B3']['missing_pools'],1)
        self.assertEqual(rows['X7']['missing_pools'],0)
        for name in ['B3','X7']:
            self.assertIsNone(rows[name]['chosen_r2_mean'])
            self.assertEqual(rows[name]['chosen_r2_n'],4)
        pair=next(r for r in tables['paired_summary.csv']
                  if (r['baseline'],r['name'],r['data_seed'])==('X2','X7',None))
        self.assertEqual((pair['missing_pair'],pair['both'],pair['lost']),(1,24,0))
        self.assertIsNone(pair['chosen_delta_r2'])
        self.assertEqual(s.count([r for r in tables['cohorts.csv']
                                  if r['cohort_history']=='rescued' and r['name']=='A5'],'corrected'),1)
        with self.assertRaises(ValueError):
            s.tabulate(runs[:-1],tables['choices.csv'])

    def test_stable_report(self):
        for pilot in (True,False):
            tables=s.tabulate(*fake(pilot),pilot)
            tables.update({'resources.csv':[],'prefixes.csv':[]})
            summary=dict(runs=300,history_runs=125,history_decisions=25,new_runs=175,new_decisions=35,
                         missing_pools=0,planned_updates=331250,updates=331250,prefixes=125)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)
                report.render(path,tables,summary,pilot)
                self.assertEqual(len(list(path.glob('*.svg'))),2)
                for file in path.glob('*.svg'):
                    ElementTree.parse(file)
                first={p.name:p.read_bytes() for p in path.iterdir()}
                report.render(path,tables,summary,pilot)
                self.assertEqual(first,{p.name:p.read_bytes() for p in path.iterdir()})
                self.assertEqual('X7 的 B' in first['report.md'].decode(),not pilot)

    def test_structure_and_interactions(self):
        g=np.ones((500,240),dtype=bool)
        def check(sd):
            return gh.old.classify(dict(gh.structure(g,[20,20]),b_sd=sd,r2=.9))['corrected']
        self.assertFalse(check(1.))
        g[:,0]=False
        self.assertFalse(check(.9999e-4))
        self.assertTrue(check(1.e-4))
        g[:250,200:220]=False
        g[250:,220:]=False
        self.assertFalse(check(1.))
        self.assertEqual(gh.structure(g,[20,20])['hidden_paths'],0.)
        x=dict.fromkeys(gh.INTERACTIONS,.51)
        self.assertTrue(gh.recovery(dict(x,r2=.90))['joint'])
        x[gh.INTERACTIONS[0]]=.5
        self.assertEqual(gh.recovery(dict(x,r2=.9))['K'],2)
        x[gh.INTERACTIONS[2]]=None
        self.assertIsNone(gh.recovery(dict(x,r2=.9))['K'])


if __name__=='__main__':
    unittest.main()
