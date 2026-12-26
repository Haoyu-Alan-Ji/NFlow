"""Exercise the Windows client's verification and conflict handling offline."""
import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch
import zipfile
from experiments.bnn.ablation4 import monitor as m


def package(bad=False):
    files={k:b'example\n' for k in m.COMPACT}
    for name,field,start,n in [('runs','seed',400,100),('best5','group5',1,20),
            ('best5_selection','group5',1,20),('groups10','group10',1,10)]:
        files[name+'.csv']=('method,'+field+'\n'+''.join(f'{i},{s}\n' for i in range(1,5)
                                  for s in range(start,start+n))).encode()
    receipt=dict(run_id=m.RUN,revision='frozen',recomputed=True,fits=400,finished='2026-12-26',
                 files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    out=io.BytesIO()
    if bad:
        files['runs.csv']+=b'1,400\n'
    with zipfile.ZipFile(out,'w') as z:
        for name,content in files.items():
            z.writestr(name,content)
        z.writestr('complete.json', json.dumps(receipt))
    return base64.b64encode(out.getvalue()).decode()


class Monitor(TestCase):
    def test_idempotent_return(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for name in ('codex','state','result'):
                (p/name).mkdir()
            for k in ('STATE','REPORT','ONGOING'):
                (p/'codex'/(k+'.md')).write_bytes(b'old\n')
            with patch.multiple(m,WORK=p,LOCAL=p/'state',RESULT=p/'result'):
                with self.assertRaises(ValueError):
                    m.incoming(package(True),'frozen')
                for _ in range(2):
                    self.assertTrue(m.update_notes(m.incoming(package(),'frozen')))
                rep=p/'codex'/'REPORT.md'
                self.assertEqual(rep.read_bytes().count(b'example'),1)
                rep.write_bytes(rep.read_bytes().replace(b'example',b'manual'))
                self.assertFalse(m.update_notes(m.incoming(package(),'frozen')))
                self.assertIn(b'manual',rep.read_bytes())
                self.assertTrue((p/'state/pending-REPORT.md').exists())
                (p/'result/report.md').write_bytes(b'manual')
                with self.assertRaises(FileExistsError):
                    m.incoming(package(),'frozen')
                self.assertEqual((p/'result/report.md').read_bytes(),b'manual')
