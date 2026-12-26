"""Exercise frozen fit identities, receipt checks, failure retention and transfer."""
from pathlib import Path
import tempfile
import unittest

from experiments.bnn.finetune import bundle, pipeline as p, selection as sel, status
from experiments.bnn.msi_bnn import common as c, retrieve


def fake(t):
    steps = sorted(set(bundle.design()["observations"])|{t["cfg"]["warmup"]})
    item = dict(t,verified=True,success=True,nonfinite=False,reason="",b_error="",
                trajectory=[dict(step=i) for i in steps],steps=2000,adam_steps=2000,
                draws=500,mc=256,a_sd=.5,a_mean=.5,a_sse=1.,a_baseline=2.,q_a=.5,
                fp=1,fn=1,hidden_open=5,h1=2,h2=3,h3=1,no_path=0.,path_density=.004,
                grad_norm_q95=1.,elbo=-1.,r2=.23,mse=1.,train_s=2.,checkpoint_bytes=120)
    item["digest"]=c.ident(item)
    return item


class PipelineTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=root=Path(d.name)
        c.write(root/"protocol.json",bundle.design())
        for f in ("resources.json","source.json","activate.sh","datasets/index.json"):
            c.write(root/f,{})
        self.s1=p.manifest(root,"s1",{},create=True)

    def test_frozen_three_stages(self):
        root=self.root
        seen,decisions=set(),{}
        for i,stage in enumerate(sel.STAGES):
            doc=p.manifest(root,stage,decisions,create=True)
            self.assertEqual(len(doc["new_keys"]),[480,240,1360][i])
            self.assertEqual(set(doc["new_keys"]),{t["key"] for t in doc["tasks"]}-seen)
            seen.update(doc["new_keys"])
            rows=[{**fake(t),**t["cfg"],**t["unit"],"stage":stage} for t in doc["tasks"]]
            decisions[stage]=sel.select(stage,rows,decisions)
        self.assertEqual(len(seen),2080)
        with self.assertRaises(ValueError):
            c.write(root/"resources.json",dict(chunk=64))
            p.manifest(root,"s1",{})

    def test_validation(self):
        t=self.s1["tasks"][0]
        root=self.root
        folder=root/"fits"/t["key"]
        item=fake(t)
        path=folder/"result.json"
        c.write(path,item)
        self.assertEqual(p.outcome(root,t),item)
        for update in [dict(reason="near_constant",success=False,a_sd=0.),
                       dict(reason="nonfinite",nonfinite=True,success=False,steps=0,adam_steps=0,
                            trajectory=[],draws=0)]:
            row=dict(item,**update)
            del row["digest"]
            row["digest"]=c.ident(row)
            c.write(path,row)
            self.assertEqual(p.outcome(root,t),row)
        item["r2"]=.4
        c.write(path,item)
        self.assertIsNone(p.outcome(root,t))
        broken=dict(fake(t),trajectory=[])
        del broken["digest"]
        broken["digest"]=c.ident(broken)
        self.assertIsNone(p.checked(broken,t))
        for name in ("checkpoint.pt","checkpoint.pt.tmp","progress.json"):
            (folder/name).touch()
        p.cleanup(folder)
        self.assertEqual(list(folder.iterdir()),[path])

    def test_archive(self):
        root=self.root
        out=root/"compact"
        for name in ("report.md","summary.csv","memory.md","merge.md","runs.csv","selection_record.json"):
            c.write(out/name,[])
        c.write(root/"complete.json",p.archive(root,out,2080))
        self.assertTrue(status.artifacts(root))
        retrieve.verify(root)
        (out/"runs.csv").write_text("broken")
        self.assertFalse(status.artifacts(root))


if __name__=="__main__":
    unittest.main()
