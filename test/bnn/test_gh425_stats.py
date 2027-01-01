"""GH425 post-selection tests exercise the full grid without reading live MSI archives."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import numpy as np

from experiments.bnn.gh425 import analysis, design as d, report, selection, stats
from experiments.bnn.gh500 import analysis as gh


def fake(pilot=False):
    runs=[]
    for t in (d.pilots() if pilot else d.candidates()):
        cfg=t['config']
        first=d.starts(t['data_seed'])[0] if not pilot else 0
        change=t['name']=='A2' and not pilot
        loss=abs(t['r']-first-(2 if change else 0))
        tau=d.original_m(t['run_seed'])
        if 'abs' in cfg['init_rule']:
            tau=abs(tau)
        record=dict(stats.pick(t,selection.KEYS),**stats.pick(cfg,stats.PARAM),tau0=tau+cfg['offset'],
                    numeric_failure='',steps=t['endpoint'],mse_a=float(loss),eligible=True,a_error='',
                    r2=.85+.01*(t['r']-first)+.02*change,scorable=True,corrected=True,fn=1,
                    K=3,k3=True,k2=True,r90=False,r80=True,joint=False,hidden_paths=250.+t['r'],
                    hidden_sparsity=.375,exact=False)
        runs.append(record)
    return selection.choose(runs,'test',pilot)


class TestStats(unittest.TestCase):
    def test_no_censoring(self):
        runs,choices=fake()
        for r in runs:
            if r['name']=='L1' and r['selected'] and r['data_seed']==9300:
                r.update(r2=-1.,corrected=False)
            if r['name']=='C2' and r['selected'] and r['data_seed']==9300:
                r.update(r2=None,scorable=False,corrected=False)
            if r['name']=='B3' and r['data_seed']==9320:
                r.update(mse_a=None,eligible=False,a_error='invalid')
        runs,choices=selection.choose(runs,'test')
        tables=stats.tabulate(runs,choices)
        rows={r['name']:r for r in tables['overview.csv']}
        self.assertAlmostEqual(rows['L1']['chosen_r2_mean'],(-1.+4*.85)/5)
        self.assertEqual(rows['L1']['chosen_corrected'],4)
        self.assertEqual(rows['B3']['missing_pools'],1)
        self.assertEqual(rows['C2']['missing_pools'],0)
        for name in ['B3','C2']:
            self.assertIsNone(rows[name]['chosen_r2_mean'])
            self.assertIsNone(rows[name]['delta_r2'])
            self.assertEqual(rows[name]['chosen_r2_n'],4)
            self.assertAlmostEqual(rows[name]['available_r2_mean'],.85)

    def test_pairs_and_figures(self):
        runs,choices=fake()
        tables=stats.tabulate(runs,choices)
        self.assertEqual(len(tables['paired.csv']),475)
        self.assertEqual(stats.count(tables['paired.csv'],'same_trajectory'),11)
        self.assertEqual(len(tables['by_data.csv']),100)
        for v in tables['by_data.csv']:
            if v['name']=='A2':
                self.assertTrue(v['switched'])
                self.assertAlmostEqual(v['fixed_r2'],.02)
                self.assertAlmostEqual(v['switch_r2'],.02)
                self.assertAlmostEqual(v['contribution'],.008)
                self.assertEqual(v['fixed_hidden_paths'],0)
                self.assertEqual(v['switch_hidden_paths'],2)
        self.assertEqual([v['positive'] for v in tables['overview.csv'][:6]],[11,25,23,24,25,25])
        tables.update({'runs.csv':runs,'dynamics.csv.gz':[],'resources.csv':[],'immediate.csv':[]})
        summary=dict(runs=500,physical_runs=489,history_runs=64,decisions=100,new_decisions=85,
                     history_decisions=10,recombined_decisions=5,missing_pools=0,new_runs=425,
                     planned_updates=793750,updates=793750,numeric_failures=0)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            report.render(path,tables,summary)
            self.assertIn('A2',(path/'report.md').read_text(encoding='utf8'))
            self.assertEqual(len(list(path.glob('*.svg'))),3)
            for file in path.glob('*.svg'):
                ElementTree.parse(file)
            first={p.name:p.read_bytes() for p in path.iterdir()}
            report.render(path,tables,summary)
            self.assertEqual(first,{p.name:p.read_bytes() for p in path.iterdir()})

    def test_pilot(self):
        runs,choices=fake(True)
        tables=stats.tabulate(runs,choices)
        tables.update({'runs.csv':runs,'dynamics.csv.gz':[]})
        with TemporaryDirectory() as tmp:
            report.render(Path(tmp),tables,dict(runs=17,numeric_failures=0),True)
            self.assertNotIn('建议',(Path(tmp)/'report.md').read_text(encoding='utf8'))
        self.assertEqual(len(tables['paired.csv']),0)
        self.assertFalse(any(r['complete'] for r in tables['overview.csv']))

    def test_classify_and_thresholds(self):
        g=np.ones((500,240),dtype=bool)
        def check(g,sd):
            return gh.old.classify(dict(gh.structure(g,[20,20]),b_sd=sd,r2=.9))['corrected']
        self.assertFalse(check(g,1.))
        g[:,0]=False
        self.assertFalse(check(g,.9999e-4))
        self.assertTrue(check(g,1.e-4))
        g[:250,200:220]=False
        g[250:,220:]=False
        self.assertFalse(check(g,1.))
        self.assertEqual(gh.structure(g,[20,20])['hidden_paths'],0.)
        x=dict.fromkeys(gh.INTERACTIONS,.51)
        self.assertTrue(gh.recovery(dict(x,r2=.90))['joint'])
        x[gh.INTERACTIONS[0]]=.5
        self.assertEqual(gh.recovery(dict(x,r2=.9))['K'],2)
        x[gh.INTERACTIONS[2]]=None
        self.assertIsNone(gh.recovery(dict(x,r2=.9))['K'])

    def test_signed_same_draw_release(self):
        raw=np.ones((64,240),dtype=np.float32)
        raw[:,:200:2]=-.01
        raw[:,1:200:2]=.01
        for offset in [-.05,.05]:
            margin=raw.copy()
            margin[:,:200]-=offset
            a=dict(probe_gates=(margin>0)[None],probe_amplitudes=margin.clip(0,1)[None],
                   probe_b=np.zeros((1,3,1000)),probe_raw_margin=raw[None],
                   original_gates=raw>0,original_amplitudes=raw.clip(0,1),original_b=np.zeros(1000))
            row=analysis.immediate(dict(group='C',cutoff=offset,source='new'),[dict(step=375)],a,375)
            self.assertEqual(row['delta_hidden_paths'],0)
            self.assertEqual(row['delta_x_pip_n'],-100 if offset>0 else 100)
            a['original_gates'][0,201]=False
            with self.assertRaises(ValueError):
                analysis.immediate(dict(group='C',cutoff=offset,source='new'),[dict(step=375)],a,375)

    def test_historical_probe_sources(self):
        """Original GH500 has no margins or latent diagnostics. Only verified prefix steps fill them."""
        b=np.linspace(-1.,1.,1000)
        data=dict(b=b,h=np.stack((b,b**2,b**3),axis=1))
        gates=np.ones((64,240),bool)
        amp=gates.astype(np.float32)
        a=dict(probe_gates=np.stack((gates,gates)),probe_amplitudes=np.stack((amp,amp)),
               probe_training=np.stack((amp,amp)),probe_b=np.tile(b,(2,3,1)))
        cp=dict(step=375,force_x=True,force_h=False,ell_per_n=-1.,kl_per_n=1.,elbo_per_n=-2.)
        other=dict(cp,step=400,force_x=False)
        x=dict(base_c=.01,flow_c=.08,flow_drift=.07,c=.08,c_se=.001,effective_c=.08,
               pip_mean=1.,amp_mean=1.,selected=200)
        archived=dict(cp,latent=dict(seed=1,draws=64,x=x),high=dict(seed=2,draws=4096,x=x))
        prefix={375:(archived,gates)}
        def trace(t,probes):
            return list(analysis._trace(t,t,{},probes,a,{},data,False,None,prefix))
        old=d.make('L1',9300,1)
        before,after=trace(old,[cp,other])
        self.assertEqual(before['high_x_flow_drift'],.07)
        self.assertTrue(before['high_source'].endswith('/prefix'))
        self.assertNotIn('high_x_flow_c',after)
        self.assertIsNone(after['made_update_rms'])
        a.update(probe_raw_margin=np.stack((amp,amp)),probe_effective_margin=np.stack((amp,amp)))
        a['probe_effective_margin'][:,:,:200]-=.05
        branch=d.make('C5',9300,1)
        before,after=trace(branch,[archived,dict(archived,step=400,force_x=False)])
        self.assertEqual(before['high_source'],branch['source_run'])
        self.assertEqual(after['high_x_flow_drift'],.07)
        a['probe_effective_margin'][0,0,1]=1.
        with self.assertRaises(ValueError):
            trace(branch,[archived])


if __name__=='__main__':
    unittest.main()
