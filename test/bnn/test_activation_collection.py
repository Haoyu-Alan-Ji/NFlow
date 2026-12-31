"""Verify the Windows return path with synthetic formal cohorts and no MSI connection."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from experiments.bnn.activation600 import RUN, design, monitor, selection, stats, status


def _candidate(t):
    name,seed,r=t['name'],t['data_seed'],t['r']
    y=np.zeros(1000)
    if ((name,seed)==('T-C',9300) or (name,seed,t['gate'])==('G-B',9310,'GH')):
        return selection.candidate(t,224,'nonfinite',y,None,None,None,0.)
    pred=np.zeros_like(y)
    if r==1:
        pred[0]=1000.  # Exactly one paired standard error from start zero.
    elif r>=2:
        pred.fill(r+1)
    if (name,seed)==('G-A',9300) and r<5:
        pred.fill(np.nan)
    hidden=t['config']['hidden']
    events=np.zeros((500,200+sum(hidden)),dtype=bool)
    events[:,0]=True
    events[:,200:200+{0:8,1:2}.get(r,1)]=True
    events[:,200+hidden[0]]=True
    if (name,seed)==('S-A',9300):
        events.fill(True)  # Valid A, no eligible sparse candidate.
    return selection.candidate(t,2000,'',y,pred,events,events.astype(np.float32),0.)


def _csv(rows):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


class TestActivationCollection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows,choices=selection.choose(map(_candidate,design.tasks()))
        runs=[dict(c,success=False,corrected=False,unknown=bool(c['numeric_failure']),reclassified=False,
                   failure_type='numeric' if c['numeric_failure'] else 'connected_nonpositive') for c in rows]
        units,winners,candidates=stats._selection(runs,choices,rows,False)
        policy,_,_=stats._policy(units)
        cls.tables={'runs.csv':runs,'candidates.csv':candidates,'choices.csv':winners,
                    'overview.csv':stats._overview(policy,units,design.CONFIRM)}
        cls.doc=dict(run_id=RUN,revision='test',fits=600,groups=60,decisions=260,recomputed=True)
        cls.summary=dict(run_id=RUN,revision='test',device='cpu',runs=600,groups=60,
                         decisions=260,numeric_failures=15)
        cls.files={name:_csv(rows) for name,rows in cls.tables.items()}
        cls.files.update({'report.md':b'Example report','summary.json':json.dumps(cls.summary).encode()})

    def test_full_cohort(self):
        monitor.verify_tables(self.files,self.doc)
        runs=self.tables['runs.csv']
        self.assertEqual(len(runs),600)
        self.assertEqual(len({(r['name'],r['data_seed']) for r in runs}),60)
        decisions={(c['name'],c['data_seed'],c['mode']):c for c in self.tables['choices.csv']}
        self.assertEqual(len(decisions),260)
        self.assertEqual(sum(c['missing'] for c in decisions.values()),7)
        self.assertEqual(sum(c['fallback'] for c in decisions.values()),1)
        self.assertTrue(decisions['S-A',9300,'sparse10']['fallback'])
        self.assertTrue(decisions['G-B',9310,'gh5']['missing'])
        self.assertTrue(decisions['G-A',9300,'first5']['missing'])
        self.assertEqual(decisions['G-A',9300,'best10']['r'],5)
        self.assertEqual(decisions['R-B',9300,'best10']['r'],0)
        self.assertEqual(decisions['R-B',9300,'sparse10']['r'],1)
        self.assertEqual(decisions['R-B',9310,'gx5']['r'],3)
        self.assertEqual(decisions['R-B',9310,'gh5']['r'],0)

    def test_counts_and_duplicates(self):
        for name,rows in self.tables.items():
            for case,changed in [('drop',rows[:-1]),('duplicate',rows[:-1]+rows[:1])]:
                with self.subTest(name=name,case=case),self.assertRaises(ValueError):
                    monitor.verify_tables({**self.files,name:_csv(changed)},self.doc)
        for key,value in [('numeric_failures',14),('groups',59),('device','cuda'),('revision','other')]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                summary=json.dumps({**self.summary,key:value}).encode()
                monitor.verify_tables({**self.files,'summary.json':summary},self.doc)
        with self.assertRaises(ValueError):
            monitor.verify_tables(self.files,dict(self.doc,recomputed=False))

    def _reject_changes(self,name,where,**values):
        rows=self.tables[name].copy()
        i=next(i for i,r in enumerate(rows) if all(r[k]==v for k,v in where.items()))
        original=rows[i]
        for key,value in values.items():
            with self.subTest(name=name,where=where,key=key):
                self.assertNotEqual(original[key],value)
                rows[i]={**original,key:value}
                with self.assertRaises(ValueError):
                    monitor.verify_tables({**self.files,name:_csv(rows)},self.doc)

    def test_run_candidate_consistency(self):
        for name in ('runs.csv','candidates.csv'):
            self._reject_changes(name,dict(name='R-A',r=0),activation='G',recipe='B',run_seed=11,
                                 gate='GH',config_id='other',steps=1999,mse_a=1,numeric_failure='bad')
        self._reject_changes('candidates.csv',dict(name='T-C',data_seed=9300),
                             numeric_failure='',steps=225,mse_a=0)
        self._reject_changes('candidates.csv',dict(name='R-A',r=1),delta_mse=0,paired_se=-1,
                             in_band=False,structure_eligible=False)
        self._reject_changes('overview.csv',dict(name='R-A'),single_planned_n=49,best10_planned_n=4)

    def test_decision_identity_and_reasons(self):
        self._reject_changes('choices.csv',dict(name='R-B',mode='sparse10'),r=0,gate='GX',
                             run_seed=9300,config_id='other',mse_a=0,missing=True,activation='S',recipe='C')
        self._reject_changes('choices.csv',dict(name='S-A',data_seed=9300,mode='sparse10'),
                             fallback=False,reason='',missing=True)
        self._reject_changes('choices.csv',dict(name='T-C',data_seed=9300,mode='best10'),
                             reason='',fallback=True,missing=False,run_seed=9300,config_id='other',mse_a=0)

    def test_bundle_integrity_and_repeat_download(self):
        files={name:self.files.get(name,b'fixture') for name in status.REQUIRED}
        doc=dict(self.doc,files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})

        def bundle(**changes):
            buf=io.BytesIO()
            with zipfile.ZipFile(buf,'w') as z:
                z.writestr('complete.json',json.dumps(doc))
                for k,v in {**files,**changes}.items():
                    z.writestr(k,v)
            return base64.encodebytes(buf.getvalue()).splitlines()

        with tempfile.TemporaryDirectory() as tmp:
            local,result=Path(tmp)/'local',Path(tmp)/'results'
            with patch.multiple(monitor,LOCAL=local,RESULT=result):
                for name in ('report.md','arrays.npz'):
                    with self.subTest(name=name),self.assertRaises(ValueError):
                        monitor.incoming(bundle(**{name:b'tampered'}),'test')
                    self.assertFalse(result.exists())
                for _ in range(2):
                    self.assertEqual(monitor.incoming(bundle(),'test'),doc)
                self.assertEqual({p.name for p in result.iterdir()},status.REQUIRED)
                self.assertEqual((result/'report.md').read_bytes(),files['report.md'])


if __name__=='__main__':
    unittest.main()
