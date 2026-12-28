"""The Windows status command stays read-only on Slurm and preserves human edits on collection."""
import base64
import csv
from contextlib import redirect_stdout
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from experiments.bnn.depth_tuning import RUN, design as d, monitor as m, pipeline as p
from experiments.bnn.depth_tuning.selection import plan


def _csv(rows, columns):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def _archive(root):
    from experiments.bnn.depth_tuning.status import REQUIRED
    plans, rows = {}, []
    for stage in d.STAGES:
        entry = plans[stage] = plan(stage, rows)
        for task in entry["tasks"]:
            r = task["r"]
            rows.append(dict(task, stage=stage, steps=task["endpoint"], numeric_failure="",
                             mse_a=.25+r, q_a=.75-r, a_sd=.1, a_r2=.7-r, probes=[]))
    choices = p.lock_choices(root, rows)
    fields = ("scenario", "config_id", "cohort", "endpoint", "data_seed")
    data = {k: b"fixture\n" for k in REQUIRED}
    data["selection.csv"] = (root / "decisions/selection.csv").read_bytes()
    data["runs.csv"] = _csv(rows, (*fields, "stage", "r", "run_seed"))
    data["best5.csv"] = _csv(choices, (*fields, "r"))
    data["subsets.csv"] = _csv(
        (dict(c, subset=" ".join(map(str, sub))) for c in choices if c["cohort"] == "confirm"
         for n in range(1, 6) for sub in combinations(range(5), n)), (*fields, "subset"))
    data["configurations.json"] = p.encode({k: dict(refs=v["refs"], counts=v["counts"])
                                              for k, v in plans.items()})
    frozen = plans["final"]["frozen"]
    data["decisions.json"] = p.encode(dict(frozen=frozen))
    data["memory.md"] = "已复算。\n- **高维，两层调优与三层调优** 例。\n".encode()
    meta = dict(run_id=RUN, revision="test-snapshot", trajectories=len(rows))
    data["summary.json"] = p.encode(dict(meta, runs=len(rows), best5=len(choices)))
    receipt = dict(meta, fits=len(rows), groups=len(choices), recomputed=True,
                   selection_sha=m.ident(choices), frozen_sha=m.ident(frozen), finished="2027-01-08")
    return data, receipt


def _bundle(data, receipt):
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED) as out:
        for name, content in data.items():
            out.writestr(name, content)
        digests = {k: hashlib.sha256(v).hexdigest() for k, v in data.items()}
        out.writestr("complete.json", p.encode(dict(receipt, files=digests)))
    return base64.b64encode(raw.getvalue()).decode()


class LocalMonitor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as temp:
            cls.data, cls.receipt = _archive(Path(temp))
        cls.payload = _bundle(cls.data, cls.receipt)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)
        self.enterContext(patch.multiple(m, WORK=home, LOCAL=home/"data", RESULT=home/"results"))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.rev = self.receipt["revision"]
        p.write(m.LOCAL/"source.json", dict(revision=self.rev))
        (home/"codex").mkdir()
        for name in ("STATE", "REPORT", "ONGOING"):
            (home/"codex"/(name+".md")).write_bytes(b"Existing manual notes\r\n")

    def test_query_only_recovery_explicit(self):
        status = dict(run_id=RUN, revision=self.rev, scheduler_ok=True, remote_complete=False)
        with patch.object(m, "request", return_value=(0, "NFLOW_STATUS:"+json.dumps(status))) as call:
            with patch.object(sys, "argv", ["monitor", "--session"]):
                self.assertEqual(m.main(), 0)
                self.assertEqual(m.main(), 0)
            self.assertEqual([x.args for x in call.call_args_list], [("status", True)]*2)
            self.assertFalse(m.RESULT.exists())
            self.assertFalse((m.LOCAL/"received.json").exists())
            with patch.object(sys, "argv", ["monitor", "--session", "--recover"]):
                self.assertEqual(m.main(), 0)
            call.assert_called_with("recover", True)

    def test_duplicate_collection_and_manual_notes(self):
        state = dict(run_id=RUN, revision=self.rev, scheduler_ok=True, remote_complete=True)
        text = "NFLOW_STATUS:"+json.dumps(state)+"\nNFLOW_BUNDLE:"+self.payload
        with patch.object(m, "request", return_value=(0, text)), patch.object(sys, "argv", ["monitor"]):
            self.assertEqual(m.main(), 0)
            path = m.WORK/"codex/REPORT.md"
            before = path.read_bytes()
            self.assertTrue(before.startswith(b"Existing manual notes\r\n"))
            self.assertEqual(m.main(), 0)
            self.assertEqual(path.read_bytes(), before)
            edit = before.replace("已复算。".encode(), b"manually revised")
            path.write_bytes(edit)
            self.assertEqual(m.main(), 0)
            self.assertEqual(path.read_bytes(), edit)
            self.assertTrue((m.LOCAL/"pending-REPORT.md").is_file())
            self.assertEqual(m.read(m.LOCAL/"received.json")["fits"], self.receipt["fits"])

    def test_bad_receipt_missing_keys_and_existing_result(self):
        for receipt in (dict(self.receipt, recomputed=False), dict(self.receipt, selection_sha="stale")):
            with self.assertRaises(ValueError):
                m.incoming(_bundle(self.data, receipt), self.rev)
        for name in ("runs.csv", "best5.csv", "subsets.csv"):
            data = {**self.data, name: self.data[name].splitlines()[0]+b"\n"}
            with self.assertRaises(ValueError):
                m.incoming(_bundle(data, self.receipt), self.rev)
        self.assertFalse(m.RESULT.exists())
        m.RESULT.mkdir()
        manual = m.RESULT/"report.md"
        manual.write_bytes(b"human")
        with self.assertRaises(FileExistsError):
            m.incoming(self.payload, self.rev)
        self.assertEqual(manual.read_bytes(), b"human")
        self.assertFalse((m.LOCAL/"received.json").exists())
        self.assertEqual((m.LOCAL/"pending-results.zip").read_bytes(), base64.b64decode(self.payload))
