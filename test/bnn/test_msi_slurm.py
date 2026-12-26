"""Offline Slurm double. No tests here can submit a real job."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from experiments.bnn.msi_bnn import slurm, status


def resources():
    return dict(revision="abcd", gpu_partition="msigpu", cpu_partition="msismall",
                gpu_type="h100", account="example", max_submitted=500,
                max_array=128, concurrency=9, shards=dict.fromkeys(status.STAGES, 12),
                minutes=dict.fromkeys(status.STAGES, 120),
                retry_shards=dict.fromkeys(status.STAGES, 4))


def result(root, path, contents):
    f = root / path
    f.parent.mkdir(exist_ok=True, parents=True)
    f.write_text(json.dumps(contents), encoding="utf8")


class MockSlurm:
    def __init__(self):
        self.calls = {}
        self.released = False
        self.interrupt = 5

    def submit(self, args):
        self.assert_new(args)
        jid = str(1200 + len(self.calls))
        self.calls[jid] = dict(s[2:].split("=", 1) for s in args if s.startswith("--") and "=" in s)
        if self.interrupt and len(self.calls) == self.interrupt:
            raise subprocess.TimeoutExpired(args[0], 30)
        return jid

    def assert_new(self, args):
        names = [r["job-name"] for r in self.calls.values()]
        if any("--job-name=" + item in args for item in names):
            raise AssertionError("Duplicate submission!")
        if self.released:
            raise AssertionError("Submitted a job after releasing its predecessor")

    def answer(self, args):
        if args[0] == "squeue":
            rows = []
            for jid, job in self.calls.items():
                name = job["job-name"]
                dep = job.get("dependency")
                reason = "Dependency" if dep else "Resources" if self.released else "JobHeldUser"
                numbers = range(int(job["array"].split("%")[0].split("-")[-1]) + 1) if "array" in job else []
                for task in numbers or [None]:
                    label = "{}_{}".format(jid, task) if task is not None else jid
                    rows.append("{}|{}|PENDING|0:00|2:00:00|({})".format(label, name, reason))
            return "\n".join(rows)
        if args[0] == "sacct":
            return ""  # accounting delay
        if args[:2] == ["scontrol", "release"]:
            assert len(self.calls) == 26 and args[2] == "1200"
            self.released = True
            return ""
        if args[:4] == ["scontrol", "-o", "show", "job"]:
            jid = args[-1]
            job = self.calls[jid]
            data = "JobId={} JobName={} Dependency={}".format(
                jid, job["job-name"], job.get("dependency", "(null)"))
            if "array" in job:
                data += " ArrayJobId={} ArrayTaskId={}".format(jid, job["array"])
            return data
        raise AssertionError(args)


class Submit(unittest.TestCase):
    def test_graph_and_limits(self):
        rc = resources()
        specs = slurm.plan(rc)
        self.assertEqual(len(specs), 26)
        opts = {r["key"]: r for r in specs}
        self.assertEqual(opts["s1.a0"]["array"], "0-11%9")
        self.assertEqual(opts["s1.a1"]["array"], "0-3%4")
        self.assertEqual(opts["confirm.a0"]["array"], "0-11%5")
        self.assertEqual(opts["transfer.a0"]["array"], "0-11%4")
        for phase in ("confirm", "transfer"):
            self.assertEqual(opts[phase + ".a0"]["parents"], [("afterok", "s4.seal")])
            self.assertIn(("afterany", phase + ".a2"), opts[phase + ".seal"]["parents"])
        self.assertEqual(slurm.describe(specs)["submitted_slots"], 128)
        self.assertEqual(opts["finish"]["parents"], [("afterany", "confirm.seal"), ("afterany", "transfer.seal")])
        self.assertEqual(opts["s2.a0"]["gres"], "gpu:h100:1")
        self.assertEqual(opts["s1.seal"]["gres"], "")
        for override in [dict(max_array=11), dict(gpu_max_minutes=119), dict(max_submitted=127)]:
            with self.assertRaises(ValueError):
                slurm.plan(dict(rc, **override))
        self.assertEqual(slurm.deps("afterok:124(unfulfilled),afterany:123:125(unfulfilled)"),
                         {("afterok", "124"), ("afterany", "123"), ("afterany", "125")})

    def test_full_chain_and_interrupted_registration(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp)
            rc = resources()
            specs = slurm.plan(rc)
            registry = dict(prefix="test", job_count=len(specs), jobs={})
            client = MockSlurm()
            with mock.patch.object(slurm, "sbatch", side_effect=client.submit), \
                    mock.patch.object(status, "call", side_effect=client.answer):
                with self.assertRaises(subprocess.TimeoutExpired):
                    slurm.launch(path, registry, specs, rc)
                self.assertFalse(client.released)
                self.assertIn("--hold", registry["jobs"]["prepare"]["command"])
                saved = status.read(path / "jobs.json")
                self.assertEqual(len(saved["jobs"]), 4)
                self.assertIn("pending", saved)
                slurm.launch(path, saved, specs, rc)
                slurm.launch(path, saved, specs, rc)
                self.assertTrue(client.released)
                self.assertEqual(len(client.calls), 26)
                self.assertTrue(all(client.calls[str(job)]["kill-on-invalid-dep"] == "yes"
                                    for job in range(1201, 1226)))
                self.assertTrue(status.read(path / "jobs.json")["released"])
                self.assertEqual(len(status.read(path / "dependencies.json")["scontrol"]), 26)
                self.assertEqual(len(status.read(path / "verification.json")["jobs"]), 26)
                self.assertEqual(client.calls["1225"]["dependency"], "afterany:1220:1224")
                self.assertEqual(client.calls["1202"]["dependency"], "afterok:1200,afterany:1201")
                with mock.patch.object(status, "call", side_effect=client.answer) as lookups:
                    queue = status.query(list(client.calls))
                    self.assertEqual([c.args[0][0] for c in lookups.call_args_list], ["squeue", "sacct"])
                view = status.report(path, saved, *queue)
                self.assertIn("0/1440", view)
                self.assertIn("等上游", view)
                self.assertIn("等资源", view)
                self.assertNotIn("全部完成，可回传结果", view)

    def test_corrupt_controller_blocks_release(self):
        job = dict(id="89", name="myjob", array="0-2%2", dependency="afterok:65", count=3)
        ctrl = "JobName=myjob ArrayJobId=89 ArrayTaskId=0-2%2 Dependency=afterok:65(unfulfilled)"
        slurm.inspect(job, ctrl)
        slurm.inspect(job, ctrl.replace("65(", "65_*("))
        for broken in (ctrl.replace("65", "64"), ctrl.replace("0-2", "0-1")):
            with self.assertRaises(RuntimeError):
                slurm.inspect(job, broken)


class Status(unittest.TestCase):
    def test_failures_and_eta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = {"s2.a0": dict(id="42", name="t", count=3, log="s2.a0-%A_%a.log")}
            queue = status.parse_table("42_0|t|RUNNING|01:02|00:58|g188\n"
                                       "42_1|t|PENDING|0:00|1:00|DependencyNeverSatisfied")
            led = status.parse_table("42_2|t|OUT_OF_MEMORY|00:30|01:00|0:125\n"
                                     "42_0|t|PENDING|0:00|01:00|0:0")
            key = "a"*24
            result(root, "manifests/s1.json", dict(tasks=[dict(key=key)]))
            result(root, "fits/"+key+"/progress.json", dict(step=1000, stage="s1", elapsed_s=120, shard=1))
            result(root, "issues/s2/"+key+".0.json", dict(stage="s2", attempt=0, shard=2, error="OOM"))
            registry = dict(jobs=jobs, released=True)
            view = status.report(root, registry, queue, led, [])
            for phrase in ("s2.a0-42_2.log", "OUT_OF_MEMORY", "DependencyNeverSatisfied",
                           "约 2.0 分钟", "计算问题记录 1", "运行 1"):
                self.assertIn(phrase, view)
            self.assertNotIn("全部完成，可回传结果", view)
            self.assertIn("尚未确认完成", status.report(root, registry, [], [], []))
            self.assertIn("调度信息不全", status.report(root, registry, [], [], ["sacct failure"]))

    def test_counts_and_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, stage in enumerate(status.STAGES):
                key = "{:024x}".format(i)
                tasks = [dict(key=key)] * 2
                if i == 1:
                    tasks.append(dict(key="0"*24))
                result(root, "manifests/"+stage+".json", dict(tasks=tasks))
                result(root, "verified/"+stage+".json", dict(ok=True))
                rows = [dict(readout="forced", success=True), dict(readout="natural", success=i>0, reason="constant")]
                result(root, "fits/"+key+"/result.json", dict(key=key, rows=rows, verified=True))
            info = status.collect(root)
            self.assertEqual((info["valid"], info["total"]), (6, 6))
            self.assertEqual(info["model"], {"constant": 1})
            registry = dict(jobs={}, released=True)
            self.assertNotIn("全部完成", status.report(root, registry, [], [], []))
            (root / "compact").mkdir()
            files = {}
            for item in ("report.md", "summary.csv"):
                f = root / "compact" / item
                f.write_text("result", encoding="utf8")
                files[item] = status.sha(f)
            archive = root / "compact.tar.gz"
            archive.write_bytes(b"archive")
            result(root, "complete.json", dict(ok=True, unique=6, files=files, sha256=status.sha(archive)))
            self.assertIn("全部完成，可回传结果", status.report(root, registry, [], [], []))
            (root / "compact/report.md").write_text("changed", encoding="utf8")
            self.assertNotIn("全部完成", status.report(root, registry, [], [], []))
