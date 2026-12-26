"""MSI monitor fixtures. No scheduler, torch, GPU or production records required."""
import ast
import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from experiments.bnn.ablation4 import status
from experiments.bnn.finetune.status import parse_table


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(obj).encode("utf8"))


class Monitor(unittest.TestCase):
    def setUp(self):
        parent = tempfile.TemporaryDirectory()
        self.addCleanup(parent.cleanup)
        self.root = root = Path(parent.name) / "test_ab4"
        self.jobs = [dict(id="11", name="pilot0", stage="pilot", seeds=[]),
                     dict(id="15", name="w0", stage="worker", seeds=list(status.SEEDS)),
                     dict(id="17", name="f0", stage="finish", dependency="afterany:15", seeds=[])]
        save(root/"source.json", dict(run_id=root.name, revision="v"))
        save(root/"jobs.json", dict(run_id=root.name, revision="v", jobs=self.jobs))
        save(root/"pilot/accepted.json", dict(ok=True, revision="v"))
        self.meta = status.registry(root)
        data = {str(s): dict(data_hash="h"+str(s), split_hash="s") for s in status.SEEDS}
        save(root/"datasets.json", data)
        save(root/"prepared.json", dict(datasets=status.sha(root/"datasets.json")))

    def fit(self, s, m, failed=False):
        d = self.root / "fits" / f"{s}-{m}"
        d.mkdir(parents=True, exist_ok=True)
        for name in status.EVIDENCE:
            (d/name).write_bytes(b"DO NOT COLLECT")
        save(d/"done.json", dict(seed=s, method=m, data_hash="h"+str(s), split_hash="s",
                                 steps=50 if failed else 2000, revision="v",
                                 numeric_failure="nonfinite_gradient" if failed else "",
                                 files={name:status.sha(d/name) for name in status.EVIDENCE}))

    def state(self, queue="", history="", errors=None, rc=0):
        result, code = status.snapshot(self.root, self.meta, parse_table(queue),
                                       parse_table(history), errors or [], True)
        self.assertEqual(code, rc)
        self.report = result
        return json.loads(result.split("NFLOW_STATUS:", 1)[1].splitlines()[0])

    def test_queued_running_repair_and_corruption(self):
        self.fit(400, 1, True)
        self.fit(400, 2)
        save(self.root/"fits/400-3/progress.json",
             dict(seed=400, method=3, revision="v", array="15", array_task="400",
                  step=417, elapsed_s=8., peak_gpu_mb=640, updated="T1"))
        q = "15_400|w0|RUNNING|00:15|30:00|n1\n17|f0|PENDING|00:00|40:00|Dependency"
        h = "15_[400-499%20]|w0|PENDING|0|20|Resources"
        state = self.state(q, h)
        self.assertEqual((state["verified"],state["running"],state["pending"]), (2,1,397))
        self.assertEqual(state["numerical"], 1)
        self.assertEqual(state["latest"], "T1")
        self.assertIn("等资源99", self.report)
        self.assertIn("417/2000", self.report)
        self.assertIn("afterany:15", self.report)
        self.assertFalse(state["remote_complete"])
        self.assertNotIn("NFLOW_BUNDLE:", self.report)
        self.meta["jobs"].append(dict(id="21", name="w1", stage="worker", seeds=[400]))
        state = self.state("21_400|w1|PENDING|0|40|Resources", q)
        self.assertEqual(state["running"], 0)
        self.assertEqual(state["infrastructure"], 0)
        (self.root/"fits/400-2/a.npz").write_bytes(b"corrupt")
        state = self.state("21_400|w1|TIMEOUT|40|40|1:0")
        self.assertEqual((state["verified"], state["infrastructure"]), (1,3))

    def test_scheduler_outage_and_incomplete(self):
        state = self.state(errors=["sacct unavailable"], rc=2)
        self.assertFalse(state["scheduler_ok"])
        self.assertFalse(state["remote_complete"])
        self.assertFalse(self.state()["remote_complete"])
        save(self.root/"incomplete.json", dict(missing=[[400,1]]))
        state = self.state(history="17|f0|FAILED|0|1|1:0")
        self.assertIn("缺 1 项", state["summary"])
        save(self.root/"complete.json", dict(recomputed=True))
        self.assertFalse(self.state(rc=2)["remote_complete"])

    def test_collect_only_verified_compact_files(self):
        r = self.root
        for s in status.SEEDS:
            for m in range(1, 5):
                self.fit(s, m)
        save(r/"selection.json", [])
        for name in status.COMPACT:
            save(r/"compact"/name, {})
        save(r/"compact/summary.json", dict(pilot=False, runs=400, best5=80, groups10=40))
        save(r/"best5_selection.csv", {})
        save(r/"compact/private.npz", "not approved")
        files = {name:status.sha(r/"compact"/name) for name in status.COMPACT}
        receipt = dict(run_id=r.name, revision="v", fits=400, recomputed=True,
                       files=files, selection_sha=status.sha(r/"selection.json"))
        save(r/"complete.json", receipt)
        state = self.state()
        self.assertEqual(state["verified"], 400)
        self.assertTrue(state["remote_complete"])
        raw = base64.b64decode(self.report.split("NFLOW_BUNDLE:")[1], validate=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            self.assertEqual(set(z.namelist()), status.COMPACT | {"complete.json"})
            self.assertEqual(json.loads(z.read("complete.json")), receipt)
        save(r/"compact/report.md", "changed")
        self.assertFalse(self.state(rc=2)["remote_complete"])
        self.assertNotIn("NFLOW_BUNDLE:", self.report)

    def test_python36_syntax(self):
        ast.parse(Path(status.__file__).read_text(encoding="utf8"), feature_version=(3, 6))


if __name__ == "__main__":
    unittest.main()
