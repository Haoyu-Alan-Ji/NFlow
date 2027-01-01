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

from experiments.bnn.gh175 import RUN, SINGLE, SINGLE_REV, design as d, monitor, status
from experiments.bnn.gh175 import selection, stats


def _csv(rows):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def _cohort():
    """Include near-ties, a missing choice, and a negative but scorable winner."""
    candidates = []
    resources = []
    for t in d.candidates():
        name,seed,r = t['name'],t['data_seed'],t['r']
        fail = name=='X2' and seed==9300
        index = d.starts(seed).index(r)
        mse = None if fail else [1.,1.,1.0000000000000002,2.,3.][index]
        row = {k:v for k,v in t.items() if k!='config'}
        candidates.append(dict(row,steps=100 if fail else 2000,numeric_failure='nonfinite' if fail else '',
                   mse_a=mse,eligible=not fail,a_error='numeric_failure' if fail else '',
                   scorable=not fail,unknown=fail,r2=None if fail else -.8 if name=='X1' else .8,
                   K=None if fail else 2,corrected=not fail and name!='X1',selected=False,rank_a=None))
        if name in d.NEW:
            prefix_id=d.prefix_for(t)['physical_id']
            candidates[-1]['prefix_id']=prefix_id
            resources.append(dict(physical_id=t['physical_id'],prefix_id=prefix_id,name=name,data_seed=seed,r=r,run_seed=t['run_seed'],planned_updates=t['updates'],
                                  numeric_failure='nonfinite' if fail else '',updates=100 if fail else t['updates']))
    runs,choices = selection.choose(candidates,'test')
    tables=stats.tabulate(runs,choices)
    prefixes = [dict(name=x['name'],data_seed=x['data_seed'],r=x['r'],run_seed=x['run_seed'],
                     physical_id=x['physical_id'],planned_updates=375,updates=375,numeric_failure='',
                     reconstructed=d.MATCH.get(x['name']),
                     branches=','.join(k for k in d.NEW if d.PARENT[k]==x['name'])) for x in d.prefixes()]
    return {'runs.csv':runs,'candidates.csv':list(reversed(runs)),
            'resources.csv':resources,'prefixes.csv':prefixes,
            **{k:tables[k] for k in ('choices.csv','overview.csv','paired.csv','by_data.csv')}}


def _publish(path,tables):
    doc = dict(run_id=SINGLE,revision=SINGLE_REV,selection_sha='single',
               prior_selection_sha='prior',old_selection_sha='old')
    files = {k:[r for r in tables[k] if r['name'] in d.HISTORY] for k in ('runs.csv','choices.csv')}
    hashes = {}
    for name,rows in files.items():
        raw = _csv(rows)
        hashes[name] = hashlib.sha256(raw).hexdigest()
        (path/name).write_bytes(raw.replace(b'\n',b'\r\n'))
    receipt = dict(doc,recomputed=True,published_tables_sha256=hashes)
    (path/'receipt.json').write_bytes(json.dumps(receipt).encode())


class TestGH175Collection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = _cohort()
        common = dict(run_id=RUN,revision='test',groups=60,decisions=60,candidates=300,
                      new_decisions=35,history_decisions=25,prefixes=125)
        cls.doc = dict(common,fits=175,recomputed=True,history_fits=125,prior_selection_sha='prior',
                       old_selection_sha='old',single_selection_sha='single')
        cls.summary = dict(common,device='cpu',runs=300,physical_runs=300,new_runs=175,history_runs=125,
                           numeric_failures=5,prefix_failures=0,prefix_updates=46875,endpoint_updates=284375-5*1525,
                           planned_updates=331250,updates=331250-5*1525,missing_pools=1)
        cls.files = {name:_csv(rows) for name,rows in cls.tables.items()}
        cls.files.update({'report.md':b'Example report','summary.json':json.dumps(cls.summary).encode()})

    def setUp(self):
        self.single = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(monitor,'SINGLE_DIR',self.single))
        _publish(self.single,self.tables)

    def test_all_pools(self):
        monitor.verify_tables(self.files,self.doc)
        choices = {r['pool_id']:r for r in self.tables['choices.csv']}
        self.assertEqual(len(choices),60)
        self.assertTrue(choices['X2-9300']['missing'])
        self.assertEqual(choices['B2-9300']['r'],1)
        self.assertEqual(choices['X7-9310']['r'],0)
        self.assertEqual(len({c['physical_id'] for c in self.tables['runs.csv']}),300)
        self.assertEqual(len(self.tables['resources.csv']),175)
        self.assertEqual(len(self.tables['prefixes.csv']),125)
        self.assertEqual(len(self.tables['paired.csv']),775)
        self.assertEqual(len(self.tables['by_data.csv']),155)

    def test_historical_publication_and_lock(self):
        for k in ('prior_selection_sha','old_selection_sha','single_selection_sha'):
            with self.assertRaises(ValueError):
                monitor.verify_tables(self.files,dict(self.doc,**{k:'other'}))
        (self.single/'runs.csv').write_bytes(b'bad')
        with self.assertRaises(ValueError):
            monitor.verify_tables(self.files,self.doc)

    def test_counts_and_duplicates(self):
        for name,rows in self.tables.items():
            for case,changed in [('drop',rows[:-1]),('duplicate',rows[:-1]+rows[:1])]:
                with self.subTest(name=name,case=case),self.assertRaises(ValueError):
                    monitor.verify_tables({**self.files,name:_csv(changed)},self.doc)
        for key,value in [('numeric_failures',6),('runs',499),('history_decisions',11),('groups',99),('prefixes',124),('prefix_updates',0),('missing_pools',0),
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
            self._reject_changes(name,dict(name='B2',data_seed=9300,r=1),
                                 data_seed=9310,run_seed=9321,physical_id='other',
                                 steps=1999,mse_a=1.0000000000000002,selected=False,eligible=False)
        self._reject_changes('runs.csv',dict(name='A5'),physical_id='other',pool_id='other')
        self._reject_changes('paired.csv',dict(name='A5',run_seed=9301),same_trajectory=True,old_physical_id='other')
        self._reject_changes('paired.csv',dict(name='X2',run_seed=9301),missing_pair=False,gained=True)
        self._reject_changes('by_data.csv',dict(name='X1',data_seed=9300),pool_success=2,old_r=7)
        self._reject_changes('prefixes.csv',dict(name='P2'),planned_updates=2000,updates=374,branches='X2')
        self._reject_changes('resources.csv',dict(name='X6'),planned_updates=2000,updates=1626,prefix_id='bad')
        self._reject_changes('choices.csv',dict(name='X3'),physical_id='other',r=3,data_seed=9310,pool_size=25)
        self._reject_changes('choices.csv',dict(name='X2',data_seed=9300),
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
