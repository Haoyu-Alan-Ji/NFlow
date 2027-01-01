"""Exercise the lock, post-lock readouts and streamed compact tables on analytic arrays."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.bnn.gh103 import analysis as a, design as d, selection


B = np.linspace(-2,2,1000)


def analytic(root,t,rev,pilot,data):
    cfg = t['config']
    group = t['group']
    warm,switch,end = d.boundaries(cfg,pilot)
    p = 200+sum(cfg['hidden'])
    start = switch if group in d.BRANCHES else 0
    info = dict(paired=True,tau0=.1,steps=t['endpoint'],numeric_failure='',clip_count=0)
    arrays = dict(grad_norm=np.zeros(t['updates']))
    replay = dict(replay_s=0.)
    corners = {}
    points = []
    if group == '3B':
        info.update(steps=0,numeric_failure='early_failure')
        arrays.update(grad_norm=np.zeros(0))
        return info,points,arrays,replay,corners
    for step in range(start,t['endpoint']+1):
        draws = 500 if step==end else 64
        raw = np.ones((draws,p),dtype=np.float32)
        raw[:,10:200] = -.1
        m = raw.copy()
        if group == '2B':
            m[:,:200] -= .05
        latent = dict(seed=101,draws=draws)
        for label,sl in (('x',slice(0,200)),('h1',slice(200,220)),('h2',slice(220,p))):
            z = (m[:,sl]>0).mean(0)
            latent[label] = dict(pip=z.tolist(), pip_se=(z*0).tolist(), amp=z.tolist(), amp_se=(z*0).tolist(),
                                 selected=int(z.sum()), open_counts=[int(z.sum())]*draws,
                                 c=.1, effective_c=.05, amp_mean=.2, pip_mean=.1)
        cp = dict(force_x=step<=switch,force_h=step<=warm,step=step,latent=latent,
                  ell_per_n=-1.,elbo_per_n=-1.1,kl_per_n=.1)
        b = np.stack([B]*3)
        if step in d.diff(cfg,pilot):
            y = np.zeros((3,3,4,1000))
            y[:,:,0] = B
            corners[step] = y
        if step == end:
            arrays.update(gates=m>0,amplitudes=np.maximum(0.,m),raw_margin=raw,gate_margin=m,
                          final_b=b,pred_b=B,pred_train=np.zeros(4000))
            info['final_check'] = cp
        else:
            clips = np.maximum(0.,m)
            training = clips.copy()
            if step<=switch:
                training[:,:200]=1.
            for k,z in zip(('raw_margin','effective_margin','gates','amplitudes','b','training'),
                           (raw,m,m>0,clips,b,training),strict=True):
                arrays.setdefault('probe_'+k,[]).append(z)
            points.append(cp)
    return info,points,arrays,replay,corners


class Archive(unittest.TestCase):
    def test_partial_pilot_recomputed(self):
        tasks = d.pilots()
        candidates = []
        for t in tasks:
            fail = t['group']=='3B'
            c = selection.candidate(t,0 if fail else t['endpoint'],'early_failure' if fail else '',B,B,.1)
            candidates.append(dict(c,paired=True))
        data = dict(b=B,y=np.zeros(4000),replacement_sha='abc',h=np.array([B,B**2,B**3]).T,diff=[B]*3)
        with TemporaryDirectory() as td, patch.object(a.old,'_data',return_value=data), patch.object(a,'_archive',analytic):
            root = Path(td)/'pilot'
            out = root/'output'
            out.mkdir(parents=True)
            (root.parent/'calibration.json').write_text(json.dumps(dict(scenarios={d.SMOOTH:{}})))
            rows,decisions = selection.lock(root,candidates,'abc',True)
            def run():
                doc = a.summarize(root,out,tasks,rows,decisions,dict(revision='abc'),True)
                self.assertEqual(doc['numeric_failures'],1)
                self.assertEqual(doc['candidates'],4)
                self.assertEqual(doc['tables']['immediate.csv'],2)
                self.assertEqual(doc['tables']['runs.csv'],5)
                self.assertEqual(doc['overview'][0]['joint'],1)
                self.assertEqual(doc['overview'][-1]['missing'],1)
                return {f.name:a.protocol.sha(f) for f in out.iterdir()}
            self.assertEqual(run(),run())
