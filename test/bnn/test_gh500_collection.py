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

from experiments.bnn.gh500 import RUN, PRIOR, design, monitor, selection, stats, status


def _csv(rows):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def _cohort():
    old = [design.historical(t) for t in design.prior_tasks()]
    runs, choices, overview = [], [], {}
    pools = {}
    for task in design.tasks()+old:
        name,seed,r = task['name'],task['data_seed'],task['r']
        historical = task['recipe'] in design.HISTORY
        tag = dict(name=name,activation=task['activation'],recipe=task['recipe'],
                   origin='history' if historical else 'new',batch=PRIOR if historical else RUN)
        overview[name] = dict(tag,single_planned_n=25,gh5_planned_n=5)
        failure = (name,seed)==('S-L1',9300) or (name,seed,r)==('G-W1',9310,0)
        valid = not failure and (name,seed,r)!=('G-H2',9320,1)
        # Tie the first two valid losses. The third differs below compact precision.
        index = design.starts(seed).index(r)
        mse = [1.,1.,1.0000000000000002,2.,3.][index] if valid else None
        row = dict(tag,data_seed=seed,r=r,run_seed=task['run_seed'],gate='GH',config_id=task['config_id'],
                   steps=325 if failure else 2000,numeric_failure='nonfinite' if failure else '',
                   mse_a=mse,eligible=valid,selected=False,rank_a=None)
        pools.setdefault((name,seed),[]).append(row)
        runs.append(row)
    for pool in pools.values():
        ordered = [r for r in pool if r['eligible']]
        for i,r in enumerate(ordered,1):
            r.update(rank_a=i,selected=i==1)
        if ordered:
            choice = dict(ordered[0],mode='gh5',missing=False,reason='')
        else:
            choice = dict(pool[0],r=None,run_seed=None,mse_a=None,mode='gh5',missing=True,
                          reason='no_eligible_candidate')
        choice['n_valid'] = len(ordered)
        choice['pool_size'] = len(pool)
        choices.append(choice)
    return {'runs.csv':runs,'candidates.csv':[dict(r) for r in reversed(runs)],
            'choices.csv':choices,'overview.csv':list(overview.values())}


def _prior(tables):
    # Old publication uses S-C and G-B rather than S-C-GH and G-B-GH.
    rows = {k:[dict(r,recipe=r['recipe'][0],name=r['name'][:3])
               for r in tables[k] if r['origin']=='history'] for k in ('runs.csv','choices.csv')}
    rows['choices.csv'].append(dict(rows['choices.csv'][0],mode='best10',r=0))
    rows['runs.csv'].append(dict(rows['runs.csv'][0],gate='GX',r=0))
    return rows


def _publish(path,tables):
    hashes = {}
    for name,rows in tables.items():
        raw = _csv(rows)
        hashes[name] = hashlib.sha256(raw).hexdigest()
        (path/name).write_bytes(raw)
    receipt = dict(run_id=PRIOR,recomputed=True,selection_sha='lock',published_tables_sha256=hashes)
    (path/'receipt.json').write_bytes(json.dumps(receipt).encode())


class TestGHCollection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = _cohort()
        cls.doc = dict(run_id=RUN,revision='test',fits=600,groups=120,decisions=120,recomputed=True,
                       new_fits=500,new_groups=100,new_decisions=100,history_fits=100,history_groups=20,
                       history_decisions=20,prior_selection_sha='lock')
        cls.summary = dict(run_id=RUN,revision='test',device='cpu',runs=600,groups=120,decisions=120,
                           new_runs=500,new_groups=100,new_decisions=100,history_runs=100,history_decisions=20,
                           numeric_failures=6)
        cls.files = {name:_csv(rows) for name,rows in cls.tables.items()}
        cls.files.update({'report.md':b'Example report','summary.json':json.dumps(cls.summary).encode()})

    def setUp(self):
        self.prior = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(monitor,'PRIOR_DIR',self.prior))
        _publish(self.prior,_prior(self.tables))

    def test_all_120_ordinary_gh_pools(self):
        monitor.verify_tables(self.files,self.doc)
        rows = self.tables['runs.csv']
        self.assertEqual(sum(r['origin']=='new' for r in rows),500)
        self.assertEqual(sum(r['origin']=='history' for r in rows),100)
        choices = {(c['name'],c['data_seed']):c for c in self.tables['choices.csv']}
        self.assertEqual(len(choices),120)
        self.assertEqual(sum(c['missing'] for c in choices.values()),1)
        self.assertTrue(choices['S-L1',9300]['missing'])
        self.assertEqual(choices['G-W1',9310]['r'],2)
        self.assertEqual(choices['G-H2',9320]['r'],3)
        self.assertEqual(choices['G-C-GH',9320]['r'],1)
        self.assertEqual(choices['S-L1',9310]['r'],0)

    def test_historical_publication_and_lock(self):
        with self.assertRaises(ValueError):
            monitor.verify_tables(self.files,dict(self.doc,prior_selection_sha='other'))
        (self.prior/'runs.csv').write_bytes(b'bad')
        with self.assertRaises(ValueError):
            monitor.verify_tables(self.files,self.doc)
        for name,field,value in [('choices.csv','r',3),('choices.csv','mode','first5'),
                                 ('runs.csv','mse_a',7.),('runs.csv','run_seed',9300)]:
            old = _prior(self.tables)
            old[name][0][field] = value
            _publish(self.prior,old)
            with self.subTest(name=name,field=field),self.assertRaises(ValueError):
                monitor.verify_tables(self.files,self.doc)

    def test_selection_and_report_export(self):
        runs,decisions = [],[]
        rows = {monitor._key(r):r for r in self.tables['runs.csv']}
        for tasks,history in [(design.tasks(),False),(list(map(design.historical,design.prior_tasks())),True)]:
            items = []
            for t in tasks:
                r = rows[monitor._key(t)]
                items.append(dict({k:t[k] for k in selection.KEYS},**r,a_error='' if r['eligible'] else 'bad'))
            candidates,locked = selection.choose(items,'prior' if history else 'test',history=history)
            runs.extend(candidates)
            decisions.extend(locked)
        _,winners,_ = stats._match(runs,decisions,False)
        monitor.verify_tables({**self.files,'runs.csv':_csv(runs),'candidates.csv':_csv(runs),
                               'choices.csv':_csv(winners)},self.doc)

    def test_counts_and_duplicates(self):
        for name,rows in self.tables.items():
            for case,changed in [('drop',rows[:-1]),('duplicate',rows[:-1]+rows[:1])]:
                with self.subTest(name=name,case=case),self.assertRaises(ValueError):
                    monitor.verify_tables({**self.files,name:_csv(changed)},self.doc)
        for key,value in [('numeric_failures',5),('new_runs',499),('history_decisions',21),('groups',119),('device','cuda'),('revision','other')]:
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
            self._reject_changes(name,dict(name='S-L3',r=1),activation='G',recipe='D2',run_seed=11,
                                 gate='GX',config_id='other',steps=1999,mse_a=5.,numeric_failure='bad',
                                 selected=False,origin='history',batch=PRIOR)
        self._reject_changes('candidates.csv',dict(name='S-L1',data_seed=9300),
                             numeric_failure='',steps=225,mse_a=0,rank_a=1,eligible=True)
        self._reject_changes('candidates.csv',dict(name='G-D1',r=1),rank_a=2,eligible=False)
        self._reject_changes('overview.csv',dict(name='S-L1'),single_planned_n=49,gh5_planned_n=4)

    def test_decision_identity_and_empty_pool(self):
        self._reject_changes('choices.csv',dict(name='S-L2',data_seed=9300),r=3,gate='GX',mode='best10',
                             run_seed=9300,config_id='other',mse_a=0,missing=True,activation='G',recipe='H2')
        self._reject_changes('choices.csv',dict(name='S-L1',data_seed=9300),
                             reason='',missing=False,run_seed=9300,mse_a=0,n_valid=1,pool_size=10)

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
