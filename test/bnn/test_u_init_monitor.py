"""Windows collection checks, with no SSH and no writes outside an isolated study."""
import base64
from contextlib import redirect_stdout
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from experiments.bnn.u_init import RUN, design as d, monitor as m, selection
from experiments.bnn.msi_bnn.common import encode, ident


def _csv(records, fields):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return stream.getvalue().encode()


def _mock_data():
    from experiments.bnn.u_init.status import REQUIRED
    records, plans, overview, budgets = [], {}, [], []
    for stage in d.STAGES:
        plan = plans[stage] = selection.plan(stage, records)
        for t in plan["tasks"]:
            # One incomplete group on confirmation, plus ties and near constants.
            bad = (stage == "confirm" and t["data_seed"] == d.CONFIRM[0]
                   and t["config"]["p"] == 200 and t["config"]["u"] == "U1")
            mse = None if bad else (.1 if t["r"] in (2, 4) else .2)
            records.append(dict(t, stage=stage, steps=235 if bad else 2000, mse_a=mse,
                                a_sd=0. if t["r"]==2 else .01, q_a=None if bad else 1-mse,
                                a_r2=None if bad else 1-mse, numeric_failure="nonfinite" if bad else ""))
        for c in plan["configs"]:
            confirm = stage == "confirm"
            base = dict(cohort="confirm" if confirm else "dev", scenario=c["scenario"], config_id=c["id"],
                        success_n=0, corrected_n=0)
            modes = dict(single=100, first5=10, best10=10, enum5=2520) if confirm else dict(single=25, first5=5)
            overview.extend(dict(base, mode=mode, planned_n=n) for mode,n in modes.items())
            if confirm:
                budgets.extend(dict(base, k=k, planned_n=10*math.comb(10,k)) for k in range(1,11))
    files = {name:b"fixture" for name in REQUIRED}
    files["configurations.json"] = encode({k: dict(configs=v["configs"], counts=v["counts"])
                                            for k,v in plans.items()})
    decisions = plans["final"]["decisions"]
    files["decisions.json"] = encode(decisions)
    files["memory.md"] = "已复算。\n候选与恢复的差异。\n".encode()
    fields = ("cohort", "scenario", "config_id", "data_seed")
    files["runs.csv"] = _csv(records, (*fields, "r", "run_seed", "stage", "endpoint", "steps",
                                       "numeric_failure", "mse_a", "q_a", "a_sd", "a_r2"))
    locks = _csv(selection.choose(records), (*fields,"mask","k","r","mse_a","q_a","a_valid"))
    files["selection.csv.gz"] = gzip.compress(locks, compresslevel=1, mtime=0)
    winners = (dict(r, mode="first5" if r["mask"] == 31 else "best10")
               for r in selection.choose(records) if r["mask"] in (31,1023))
    files["winners.csv"] = _csv(winners, (*fields,"mask","mode","r"))
    files["overview.csv"] = _csv(overview, list(overview[0]))
    files["k_summary.csv"] = _csv(budgets, list(budgets[0]))
    common = dict(run_id=RUN, revision="fixture", subsets=163680, groups=255)
    files["summary.json"] = encode(dict(common, runs=len(records), overview=overview,
                                        numeric_failures=sum(bool(r["numeric_failure"]) for r in records)))
    receipt = dict(common, fits=len(records), finished="2027-01-08", recomputed=True,
                   selection_sha=hashlib.sha256(files["selection.csv.gz"]).hexdigest(),
                   frozen_sha=ident(decisions))
    return files, receipt


def _archive(files, receipt):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, value in files.items():
            z.writestr(k, value)
        checks = {k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
        z.writestr("complete.json", encode(dict(receipt, files=checks)))
    return base64.b64encode(buf.getvalue()).decode()


class LocalMonitor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files, cls.receipt = _mock_data()
        cls.payload = _archive(cls.files, cls.receipt)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)
        self.enterContext(patch.multiple(m, WORK=home, LOCAL=home/"data", RESULT=home/"results"))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.rev = self.receipt["revision"]
        m.write(m.LOCAL/"source.json", dict(revision=self.rev))
        self.state = dict(run_id=RUN, revision=self.rev, scheduler_ok=True, remote_complete=False)
        (home/"codex").mkdir()
        for name in ("STATE", "REPORT", "ONGOING"):
            (home/"codex"/(name+".md")).write_bytes(b"Existing manual notes\r\n")

    def test_query_only_and_explicit_recovery(self):
        msg = "NFLOW_STATUS:"+json.dumps(self.state)
        with patch.object(m, "request", return_value=(0,msg)) as call:
            with patch.object(sys, "argv", ["monitor"]), patch.dict(os.environ, NFLOW_UINIT_SESSION=RUN):
                self.assertEqual(m.main(), 0)
                self.assertEqual(m.main(), 0)
            self.assertEqual([x.args for x in call.call_args_list], [("status", True)]*2)
            self.assertFalse(m.RESULT.exists())
            self.assertFalse((m.LOCAL/"received.json").exists())
            with patch.object(sys, "argv", ["monitor", "--session", "--recover"]):
                self.assertEqual(m.main(), 0)
            call.assert_called_with("recover", True)

    def test_complete_and_manual_notes(self):
        text = "NFLOW_STATUS:"+json.dumps(dict(self.state, remote_complete=True))+"\nNFLOW_BUNDLE:"+self.payload
        with patch.object(m, "request", return_value=(0,text)), patch.object(sys, "argv", ["monitor"]):
            self.assertEqual(m.main(), 0)
            path = m.WORK/"codex/REPORT.md"
            before = path.read_bytes()
            self.assertTrue(before.startswith(b"Existing manual notes\r\n"))
            self.assertEqual(m.main(), 0)
            self.assertEqual(path.read_bytes(), before)
            receipt = m.read(m.LOCAL/"received.json")
            self.assertEqual(receipt["fits"], 2075)
            self.assertTrue((m.LOCAL/"notes.json").is_file())
            edit = before.replace("已复算。".encode(), b"manually revised")
            path.write_bytes(edit)
            self.assertFalse(m.update_notes(receipt))
            self.assertEqual(path.read_bytes(), edit)
            self.assertTrue((m.LOCAL/"pending-REPORT.md").is_file())

    def test_receipt_keys_and_lock_integrity(self):
        for receipt in (dict(self.receipt,recomputed=False), dict(self.receipt,subsets=163679),
                        dict(self.receipt,selection_sha="stale")):
            with self.assertRaises(ValueError):
                m.incoming(_archive(self.files, receipt), self.rev)
        with self.assertRaises(ValueError):
            m.incoming(_archive(dict(self.files, **{"runs.csv":b"stage\n"}), self.receipt), self.rev)
        # Forge a matching archive digest with the wrong A winner for a tied subset.
        key = "selection.csv.gz"
        content = gzip.decompress(self.files[key]).decode()
        altered = content.replace(",31,5,2,0.1,0.9,False", ",31,5,4,0.1,0.9,True", 1)
        self.assertNotEqual(content, altered)
        blob = gzip.compress(altered.encode(), compresslevel=1, mtime=0)
        bad = dict(self.receipt, selection_sha=hashlib.sha256(blob).hexdigest())
        with self.assertRaisesRegex(ValueError,"最小误差"):
            m.incoming(_archive({**self.files,key:blob}, bad), self.rev)
        self.assertFalse(m.RESULT.exists())

    def test_existing_result_is_never_overwritten(self):
        m.RESULT.mkdir()
        manual = m.RESULT/"report.md"
        manual.write_bytes(b"human")
        with self.assertRaises(FileExistsError):
            m.incoming(self.payload, self.rev)
        self.assertEqual(manual.read_bytes(), b"human")
        self.assertFalse((m.LOCAL/"received.json").exists())
        self.assertEqual((m.LOCAL/"pending-results.zip").read_bytes(), base64.b64decode(self.payload))
