"""The activation comparison must select models using only A and natural gate events."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.bnn.activation600 import design as d, selection as s


def gates(width=20, x=1, h1=1, h2=1):
    events=np.zeros((500,220+width),dtype=bool)
    events[:,:x]=True
    events[:,200:200+h1]=True
    events[:,220:220+h2]=True
    return events


def pair(t,pred,events=None,*,steps=None,failure='',y=None):
    return s.candidate(t,t['endpoint'] if steps is None else steps,failure,
                       np.zeros(1000) if y is None else y,pred,events,
                       None if events is None else events.astype(np.float32),0.)


def score(pairs):
    rows=s.shortlist(pairs)
    return rows,{r['mode']:r for r in s.decisions(rows)}


class GateStructure(unittest.TestCase):
    def test_joint_paths_and_strict_pip(self):
        # Each hidden layer has ten expected open nodes, but they never coincide.
        z=gates(h1=20,h2=20)
        z[:250,200:220]=False
        z[250:,220:]=False
        record=s.structure(z,z.astype(float),[20,20])
        self.assertTrue(record['structure_valid'])
        self.assertEqual(record['hidden_density'],0.)
        self.assertEqual(record['path_rate'],0.)
        self.assertFalse(record['structure_eligible'])
        # Positive dependence, with one input on for just one of the full draws.
        z=gates(width=40,x=0,h1=20,h2=40)
        z[0,2]=True
        z[250:,200:]=False
        record=s.structure(z,z.astype(float),[20,40])
        self.assertEqual(record['hidden_paths'],400.)
        self.assertEqual(record['hidden_density'],.5)
        self.assertEqual(record['path_rate'],1/500)
        self.assertFalse(record['all_hidden'])
        self.assertTrue(record['structure_eligible'])
        z[250,200:]=True
        self.assertTrue(s.structure(z,z.astype(float),[20,40])['all_hidden'])

    def test_full_only_one_layer_and_broken_evidence(self):
        for x,h in [(200,1),(1,20),(200,20)]:
            z=gates(x=x,h1=h,h2=h)
            structure=s.structure(z,z.astype(float),[20,20])
            self.assertEqual(structure['all_input'],x==200)
            self.assertEqual(structure['all_hidden'],h==20)
            self.assertEqual(structure['structure_eligible'],not (x==200 and h==20))
        z=gates()
        bad=z.astype(float)
        bad[0,0]=np.nan
        for events,margins in [(None,None),(z,bad),(z,-z.astype(float)),(z[:499],z[:499].astype(float)),
                               (z.astype(int),z.astype(float))]:
            row=s.structure(events,margins,[20,20])
            self.assertFalse(row['structure_valid'])
            self.assertFalse(row['structure_eligible'])
            self.assertIsNone(row['hidden_density'])


class PairedRule(unittest.TestCase):
    def setUp(self):
        self.pool=[d.make('T','B',d.CONFIRM[0],r) for r in range(10)]

    def test_reference_and_inclusive_one_se(self):
        # A single nonzero row gives delta == SE for n=1000. Two exceed the band.
        inside=np.zeros(1000)
        inside[0]=1000
        outside=inside.copy()
        outside[1]=1000
        rows,modes=score([pair(self.pool[0],np.zeros(1000),gates(h1=10)),
                          pair(self.pool[1],inside,gates(h1=2)),
                          pair(self.pool[2],outside,gates(h1=1))])
        self.assertEqual((rows[0]['delta_mse'],rows[0]['paired_se']),(0.,0.))
        self.assertEqual((rows[1]['delta_mse'],rows[1]['paired_se']),(1000.,1000.))
        self.assertTrue(rows[1]['in_band'])
        self.assertGreater(rows[2]['delta_mse'],rows[2]['paired_se'])
        self.assertEqual(rows[2]['exclude_reason'],'outside_paired_se')
        self.assertEqual(modes['best10']['r'],0)
        self.assertEqual(modes['sparse10']['r'],1)
        self.assertEqual(modes['sparse10']['gate'],'GH')
        self.assertEqual(modes['sparse10']['n_eligible'],2)

    def test_paired_rows_and_float64_order(self):
        # Marginal SE would include the offset candidate. Paired SE is zero.
        y=np.resize(np.array([-1,1],dtype=np.float32),1000)
        p=np.resize(np.array([0,3],dtype=np.float32),1000)
        pairs=[pair(self.pool[0],y+p,gates(h1=9),y=y),
               pair(self.pool[1],y+np.resize(np.array([4,5],dtype=np.float32),1000),gates(),y=y)]
        rows,modes=score(pairs)
        self.assertEqual(rows[1]['paired_se'],0.)
        self.assertFalse(rows[1]['in_band'])
        self.assertEqual(modes['sparse10']['r'],0)
        # The means tie in float32, but the unrounded MSE of the second is lower.
        a=np.ones(1000,dtype=np.float32)
        a[0]=np.nextafter(a[0],np.float32(2))
        b=np.ones_like(a)
        self.assertEqual((a*a).mean(),(b*b).mean())
        rows,modes=score([pair(self.pool[0],a,gates()),pair(self.pool[1],b,gates())])
        self.assertGreater(rows[0]['mse_a'],rows[1]['mse_a'])
        self.assertEqual(modes['best10']['r'],1)

    def test_ties_and_no_validation_quality_filter(self):
        y=np.resize(np.array([-.5,.5]),1000)
        identical=[pair(self.pool[i],y+1.,gates(h1=1 if i else 2),y=y) for i in (2,1,0)]
        rows,modes=score(identical)
        self.assertTrue(all(r['a_r2']<0 and r['in_band'] and r['paired_se']==0 for r in rows))
        self.assertEqual(modes['best10']['r'],0)
        self.assertEqual(modes['sparse10']['r'],1)
        # Even an exactly constant prediction can win on A. B is scored afterwards.
        rows,modes=score([pair(self.pool[0],np.zeros(1000),gates(),y=y)])
        self.assertEqual(rows[0]['a_sd'],0.)
        self.assertEqual(modes['best10']['r'],0)

    def test_fallback_always_keeps_the_ordinary_prediction(self):
        p=np.zeros(1000)
        pairs=[pair(self.pool[0],p,gates(x=200,h1=20,h2=20)),
               pair(self.pool[1],p,gates(h1=0)),pair(self.pool[2],p,None),
               pair(self.pool[3],p+1.,gates())]
        rows,modes=score(pairs)
        self.assertEqual([r['exclude_reason'] for r in rows],
                         ['all_selected','no_route','missing_structure','outside_paired_se'])
        fallback=modes['sparse10']
        self.assertTrue(fallback['fallback'])
        self.assertEqual(fallback['reason'],'fallback_no_valid_structure')
        self.assertEqual(fallback['r'],modes['best10']['r'])
        self.assertEqual(fallback['n_eligible'],0)
        # A valid, equally predictive individual beats the invalid reference.
        _,modes=score(pairs+[pair(self.pool[4],p,gates())])
        self.assertFalse(modes['sparse10']['fallback'])
        self.assertEqual(modes['sparse10']['r'],4)

    def test_missing_and_corrupt_evidence(self):
        p=np.zeros(1000)
        rows,modes=score([pair(self.pool[0],p,gates(),failure='nonfinite'),
                          pair(self.pool[1],p,gates(),steps=1999),
                          pair(self.pool[2],p[:999],gates()),
                          pair(self.pool[3],np.full(1000,np.nan),gates())])
        self.assertEqual([r['exclude_reason'] for r in rows],
                         ['numeric_failure','incomplete','invalid_A_prediction','invalid_A_prediction'])
        for item in modes.values():
            self.assertFalse(item['fallback'])
            self.assertEqual(item['reason'],'no_valid_A')
            self.assertIsNone(item['r'])
        with self.assertRaises(ValueError):
            pair(self.pool[0],p,gates(),y=np.full(1000,np.inf))
        c,loss=pair(self.pool[0],p,gates())
        loss[0]=1.
        with self.assertRaises(ValueError):
            s.shortlist([(c,loss)])


class SelectionArchive(unittest.TestCase):
    @staticmethod
    def pairs(tasks):
        eventsets={width:gates(width) for width in (20,40)}
        return [pair(t,np.full(1000,10.-t['r']),eventsets[t['config']['hidden'][1]]) for t in tasks]

    def test_full_matrix_and_gate_assignment(self):
        pairs=self.pairs(d.tasks())
        rows,choices=s.choose(pairs)
        self.assertEqual((len(rows),len(choices)),(600,260))
        self.assertEqual(Counter(c['mode'] for c in choices),dict(first5=60,best10=60,sparse10=60,gx5=40,gh5=40))
        self.assertEqual(len({(c['name'],c['data_seed']) for c in choices}),60)
        for c in choices:
            self.assertEqual(c['pool_size'],10 if c['mode'] in ('best10','sparse10') else 5)
            if c['mode'] in ('gx5','gh5'):
                self.assertIn(c['recipe'],('B','C'))
                expected=c['mode'][:2].upper()
                self.assertEqual(c['gate'],expected)
                parity=d.CONFIRM.index(c['data_seed'])%2
                self.assertEqual(c['r'],(8+parity if expected=='GX' else 9-parity))
            else:
                self.assertEqual(c['r'],4 if c['mode']=='first5' else 9)
        with self.assertRaises(ValueError):
            s.choose(pairs[:-1])
        with self.assertRaises(ValueError):
            s.choose(pairs[:-1]+[pairs[-2]])
        with self.assertRaises(ValueError):
            s.choose([(dict(pairs[0][0],gate='GH'),pairs[0][1])]+pairs[1:])

    def test_blinded_validation_and_immutable_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pilots=d.pilots()
            src=s.data_dir(root,pilots[0])
            src.mkdir(parents=True)
            np.savez(src/'validation.npz',a=np.arange(1000),train_mean=500.)
            for t in pilots:
                dst=s.folder(root,t)
                s.write(dst/'done.json',dict(steps=12,numeric_failure=''))
                z=gates(t['config']['hidden'][1])
                np.savez(dst/'a.npz',pred=np.arange(1000)+t['r'],gates=z,gate_margin=z.astype(float))
            # Lock without any B files. Then perturb labels and support and rebuild.
            original=s.lock(root,[s.validation(root,t) for t in pilots],'rev',pilot=True)
            self.assertEqual((len(original[0]),len(original[1])),(20,52))
            frozen=s.read(root/'decisions/frozen.json')
            self.assertEqual((frozen['groups'],frozen['decisions']),(12,52))
            for shift in (0,1):
                np.savez(src/'truth.npz',b=np.full(1000,1.e8*(-1)**shift),support=np.arange(10)+100*shift)
                perturbed=[dict(t,support=[199-shift],truth=shift) for t in pilots]
                actual=s.lock(root,[s.validation(root,t) for t in perturbed],'rev',pilot=True,check=True)
                self.assertEqual(actual,original)
            with self.assertRaisesRegex(ValueError,'lock mismatch'):
                s.lock(root,[s.validation(root,t) for t in pilots],'other',pilot=True,check=True)
            first=s.folder(root,pilots[0])
            z=gates()
            np.savez(first/'a.npz',pred=np.zeros(1000),gates=z,gate_margin=z.astype(float))
            with self.assertRaisesRegex(ValueError,'decisions changed'):
                s.lock(root,[s.validation(root,t) for t in pilots],'rev',pilot=True,check=True)
