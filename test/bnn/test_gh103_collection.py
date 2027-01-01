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

from experiments.bnn.gh103 import RUN, PRIOR, PRIOR_REV, design, monitor, selection, status


def _csv(rows):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def _cohort():
    """Use the actual A-only selector to export tied, empty and regular pools."""
    rows = []
    for t in design.tasks():
        fail = t['pool_id']=='1-from9300-to9300'
        index = design.starts(t['source_data_seed']).index(t['source_r'])
        mse = None if fail else [1.,1.,1.0000000000000002,2.,3.][index]
        row = {k:t[k] for k in selection.KEYS}
        rows.append(dict(row,steps=100 if fail else 2000,numeric_failure='nonfinite' if fail else '',
                         mse_a=mse,eligible=not fail,a_error='numeric_failure' if fail else '',
                         selected=False,rank_a=None))
    runs,choices = selection.choose(rows,'test')
    references = []
    for t in design.prior_tasks():
        group = t['recipe']
        seed = t['data_seed']
        rank = design.starts(seed).index(t['r'])+1
        references.append(dict(group=group,recipe=group,name=t['name'],run_seed=t['run_seed'],
             source_data_seed=seed,target_data_seed=seed,data_seed=seed,config_id=t['config_id'],
             source_r=t['r'],r=t['r'],steps=2000,numeric_failure='',mse_a=float(rank),rank_a=rank,
             eligible=True,selected=rank==1))
    counts = {'1':25,'2A':25,'2B':25,'3A':20,'3B':8,'L1':25,'H2':25}
    resources = [dict(group=t['group'],source_data_seed=t['source_data_seed'],source_r=t['source_r'],
                      target_data_seed=t['target_data_seed'],run_seed=t['run_seed'],planned_updates=t['updates'],
                      updates=100 if t['pool_id']=='1-from9300-to9300' else t['updates'])
                 for t in design.tasks()+design.prefixes()]
    return {'runs.csv':runs,'candidates.csv':[dict(r) for r in reversed(runs) if r['pool_id']],
            'choices.csv':choices,'overview.csv':[dict(group=k,planned=v) for k,v in counts.items()],
            'reference.csv':references,'paired.csv':[dict(r,paired=True) for r in runs],'resources.csv':resources}


def _publish(path,tables):
    hashes = {}
    old = tables['reference.csv']
    choices = [dict(r,mode='gh5',missing=False) for r in old if r['selected']]
    for name,rows in [('runs.csv',old),('choices.csv',choices)]:
        raw = _csv(rows)
        hashes[name] = hashlib.sha256(raw).hexdigest()
        (path/name).write_bytes(raw.replace(b'\n',b'\r\n'))
    receipt = dict(run_id=PRIOR,revision=PRIOR_REV,recomputed=True,selection_sha='lock',published_tables_sha256=hashes)
    (path/'receipt.json').write_bytes(json.dumps(receipt).encode())


class TestGH103Collection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = _cohort()
        cls.doc = dict(run_id=RUN,revision='test',fits=103,groups=19,decisions=19,candidates=95,
                       recomputed=True,history_fits=50,history_decisions=10,prior_selection_sha='lock')
        cls.summary = dict(run_id=RUN,revision='test',device='cpu',runs=103,groups=19,decisions=19,candidates=95,
                           history_runs=50,history_decisions=10,numeric_failures=5,paired_rows=103,paired=103,
                           planned_updates=196625,updates=196625-5*1900)
        cls.files = {name:_csv(rows) for name,rows in cls.tables.items()}
        cls.files.update({'report.md':b'Example report','summary.json':json.dumps(cls.summary).encode()})

    def setUp(self):
        self.prior = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(monitor,'PRIOR_DIR',self.prior))
        _publish(self.prior,self.tables)

    def test_all_19_pools_and_unpooled_diagnostics(self):
        monitor.verify_tables(self.files,self.doc)
        choices = {r['pool_id']:r for r in self.tables['choices.csv']}
        self.assertEqual(len(choices),19)
        self.assertTrue(choices['1-from9300-to9300']['missing'])
        self.assertEqual(choices['3A-from9300-to9320']['source_r'],1)
        self.assertEqual(choices['3A-from9310-to9320']['source_r'],0)
        self.assertFalse(any(c['group']=='3B' for c in self.tables['candidates.csv']))
        self.assertEqual(len(self.tables['resources.csv']),128)

    def test_historical_publication_and_lock(self):
        with self.assertRaises(ValueError):
            monitor.verify_tables(self.files,dict(self.doc,prior_selection_sha='other'))
        (self.prior/'runs.csv').write_bytes(b'bad')
        with self.assertRaises(ValueError):
            monitor.verify_tables(self.files,self.doc)

    def test_counts_and_duplicates(self):
        for name,rows in self.tables.items():
            for case,changed in [('drop',rows[:-1]),('duplicate',rows[:-1]+rows[:1])]:
                with self.subTest(name=name,case=case),self.assertRaises(ValueError):
                    monitor.verify_tables({**self.files,name:_csv(changed)},self.doc)
        for key,value in [('numeric_failures',6),('runs',102),('history_decisions',11),('groups',20),
                          ('device','cuda'),('revision','other'),('planned_updates',206000)]:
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

    def test_selection_source_identity_and_empty_pools(self):
        for name in ('runs.csv','candidates.csv'):
            self._reject_changes(name,dict(group='3A',source_data_seed=9300,source_r=1),
                                 source_data_seed=9310,run_seed=9321,target_data_seed=9310,
                                 steps=1999,mse_a=1.0000000000000002,selected=False,eligible=False)
        self._reject_changes('reference.csv',dict(group='H2'),mse_a=7.,selected=False)
        self._reject_changes('runs.csv',dict(group='3B'),selected=True,pool_id='other')
        self._reject_changes('resources.csv',dict(group='prefix'),planned_updates=2000,updates=376)
        self._reject_changes('choices.csv',dict(group='3A'),source_r=3,target_data_seed=9300,pool_size=25)
        self._reject_changes('choices.csv',dict(group='1',source_data_seed=9300),
                             reason='',missing=False,run_seed=9301,mse_a=0,n_valid=1,pool_size=10)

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
