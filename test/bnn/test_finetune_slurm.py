"""Offline Slurm double. No tests here can submit a real job."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from experiments.bnn.finetune import slurm, status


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
            assert len(self.calls) == 14 and args[2] == "1200"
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
        rc["gpu_mem_gb_by_stage"] = {"s3": 32}
        specs = slurm.plan(rc)
        self.assertEqual(len(specs), 14)
        opts = {r["key"]: r for r in specs}
        self.assertEqual(opts["s1.a0"]["array"], "0-11%9")
        self.assertEqual(opts["s1.a1"]["array"], "0-3%4")
        gate = "prepare"
        for phase in status.STAGES:
            deps = [("afterok", gate)]
            for a in range(3):
                key = phase + ".a" + str(a)
                self.assertEqual(opts[key]["parents"], deps)
                deps = [("afterok", gate), ("afterany", key)]
            gate = phase + ".seal"
            self.assertEqual(opts[gate]["parents"], deps)
        self.assertEqual(slurm.describe(specs)["submitted_slots"], 65)
        self.assertEqual(opts["finish"]["parents"], [("afterany", "s3.seal")])
        self.assertEqual(opts["s2.a0"]["gres"], "gpu:h100:1")
        self.assertEqual(opts["s1.seal"]["gres"], "")
        self.assertEqual(opts["s3.a2"]["mem_gb"], 32)
        self.assertEqual(opts["s1.a0"]["mem_gb"], 48)
        for override in [dict(max_array=11), dict(gpu_max_minutes=119), dict(max_submitted=64)]:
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
                self.assertEqual(len(client.calls), 14)
                self.assertTrue(all(client.calls[str(job)]["kill-on-invalid-dep"] == "yes"
                                    for job in range(1201, 1214)))
                self.assertTrue(status.read(path / "jobs.json")["released"])
                self.assertEqual(len(status.read(path / "dependencies.json")["scontrol"]), 14)
                self.assertEqual(len(status.read(path / "verification.json")["jobs"]), 14)
                self.assertEqual(client.calls["1213"]["dependency"], "afterany:1212")
                self.assertEqual(client.calls["1202"]["dependency"], "afterok:1200,afterany:1201")
                with mock.patch.object(status, "call", side_effect=client.answer) as lookups:
                    queue = status.query(list(client.calls))
                    self.assertEqual([c.args[0][0] for c in lookups.call_args_list], ["squeue", "sacct"])
                with mock.patch.object(status, "storage", return_value="usage"):
                    view = status.report(path, saved, *queue)
                self.assertIn("0/2080", view)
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



    def test_lost_receipt_cannot_produce_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(status, "query", return_value=([], [], [])), \
             mock.patch.object(slurm, "sbatch") as submit:
            with self.assertRaisesRegex(RuntimeError, "No scheduler receipt"):
                slurm.accept(Path(tmp), {"pending": "lost"}, {"name": "lost"})
            submit.assert_not_called()

    def test_explicit_rejection_can_be_retried(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
             mock.patch.object(slurm, "sbatch", side_effect=[subprocess.CalledProcessError(1, "sbatch"), "44"]):
            root = Path(tmp)
            js = {"jobs": {}}
            opts = dict(name="sample", key="prepare", array="", dependency="", command=[])
            with self.assertRaises(subprocess.CalledProcessError):
                slurm.accept(root, js, opts)
            js = status.read(root / "jobs.json")
            self.assertIsNone(js["pending"])
            slurm.accept(root, js, opts)
            self.assertEqual(js["jobs"]["prepare"]["id"], "44")


class Status(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.jobs = {"s1.a0": dict(id="42", name="t", count=3, log="s1.a0-%A_%a.log", gres="gpu:a100:1")}
        self.registry = dict(jobs=self.jobs, released="2026-12-22T00:00:00.123456+00:00")
        disk = mock.patch.object(status, "storage", return_value="usage")
        self.addCleanup(disk.stop)
        disk.start()
        self.cfg = dict(mlp=[20, 20], made=128, G=5, warmup=200, lr=3e-4)
        self.task = dict(key="a"*24, cfg=self.cfg, unit=dict(seed=101, rep=1))

    def write(self, path, obj):
        result(self.root, path, obj)

    def show(self, queue=(), ledger=(), errors=()):
        return status.report(self.root, self.registry, queue, ledger, errors)

    def test_merged_accounting_not_extra_shard(self):
        q = status.parse_table("\n".join("42_{}|t|PENDING|0|9|Dependency".format(i) for i in range(3)))
        led = status.parse_table("42_[0-2%3]|t|PENDING|0|9|0:0")
        text = self.show(q, led)
        self.assertIn("等上游 3", text)
        self.assertNotIn("等资源", text)
        self.assertEqual(len(status.normalized(q + led, self.jobs)), 3)
        led = status.parse_table("42_[0-2:2%2]|t|PENDING|0|9|0:0\n42_1|t|OUT_OF_MEMORY|5|9|1:0")
        self.assertEqual(len(status.normalized(led, self.jobs)), 3)
        text = self.show([], led)
        self.assertIn("等资源 2", text)
        self.assertIn("s1.a0-42_1.log", text)

    def test_missing_and_scheduler_failures(self):
        key = self.task["key"]
        self.write("manifests/s1.json", {"tasks": [self.task]})
        self.write("fits/"+key+"/progress.json", dict(step=1000, stage="s1", elapsed_s=120, shard=0))
        self.write("issues/s1/"+key+".0.json", dict(stage="s1", wave=0, shard=2, error="OOM"))
        q = status.parse_table("42_0|t|RUNNING|01:02|00:58|g188\n"
                               "42_1|t|PENDING|0:00|1:00|DependencyNeverSatisfied")
        led = status.parse_table("42_2|t|OUT_OF_MEMORY|00:30|01:00|0:125\n"
                                 "42_0|t|PENDING|0:00|01:00|0:0")
        text = self.show(q, led)
        for phrase in ("s1.a0-42_2.log", "OUT_OF_MEMORY", "DependencyNeverSatisfied",
                       "约 2.0 分钟", "计算问题记录 1", "运行 1", "运行分片 1"):
            self.assertIn(phrase, text)
        self.assertNotIn("全部完成，可回传结果", text)
        self.assertIn("尚未确认完成", self.show())
        self.assertIn("调度信息不全", self.show(errors=["sacct error"]))

    def example(self):
        prev = []
        for i, stage in enumerate(status.STAGES):
            cfg = dict(self.cfg, warmup=200 + 25*i)
            tasks = []
            for n in range(20):
                key = "{:024x}".format(i*20+n)
                task = dict(key=key, cfg=cfg, unit=dict(seed=1+n//4, rep=n%4+1))
                tasks.append(task)
                row = dict(task, verified=True, success=n > 0, reason="constant" if not n else "",
                           train_s=60, attempt=int(n == 0), peak_reserved_mb=1200)
                self.write("fits/"+key+"/result.json", dict(row, digest=status.signature(row)))
            self.write("manifests/"+stage+".json", dict(tasks=prev+tasks, new_keys=[t["key"] for t in tasks]))
            prev = tasks
            candidate = dict(label="两层", config=cfg, coverage=5, best_r2=.58, limited=False)
            decision = dict(selected=[candidate], blocked=[])
            self.write("verified/"+stage+".json", dict(ok=True, decision=decision))
        self.write("issues/s1/"+("0"*24)+".0.json", dict(wave=0, stage="s1", shard=2, error="time limit"))
        self.write("issues/s1.missing.json", ["0"*24])
        files = {}
        for name in ("report.md", "summary.csv", "memory.md"):
            p = self.root / "compact" / name
            p.parent.mkdir(exist_ok=True)
            p.write_text("ok", encoding="utf-8")
            files[name] = status.sha(p)
        path = self.root/"compact.tar.gz"
        path.write_bytes(b"receipt")
        self.write("complete.json", dict(ok=True, unique=60, files=files, sha256=status.sha(path),
                                        finished="2026-12-22T01:30:00Z"))

    def test_verified_receipts_no_writes(self):
        with mock.patch.dict(status.CAPACITY, s1=20, s2=20, s3=20):
            self.example()
            before = {p: p.stat().st_mtime_ns for p in self.root.rglob("*")}
            text = self.show()
            self.assertEqual(text.splitlines()[1:], self.show().splitlines()[1:])
            for phrase in ("全部完成，可回传结果", "60/60", "完整配置 3/3", "优化成功 57", "优化未成功 3",
                           "实际额外尝试 3", "对应结果已恢复 2", "已用 1:30:00", "MADE 128×128"):
                self.assertIn(phrase, text)
            self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.root.rglob("*")})
            corrupted = "fits/" + "0"*24 + "/result.json"
            row = status.read(self.root / corrupted)
            row["success"] = True
            self.write(corrupted, row)
            self.assertIn("结果校验失败", self.show())
            self.assertNotIn("全部完成，可回传结果", self.show())

    def test_partial_branch_and_artifact_checks(self):
        with mock.patch.dict(status.CAPACITY, s1=20, s2=20, s3=20):
            self.example()
            self.write("verified/s1.json", dict(ok=True, decision=dict(selected=[], blocked=["三层全失败"])))
            self.assertIn("分支受阻　三层全失败", self.show())
            self.assertIn("可执行分支", self.show())
            (self.root/"compact.tar.gz").write_bytes(b"damaged")
            self.assertNotIn("可回传结果", self.show())

    def test_fixed_reference_with_zero_successes(self):
        candidate = dict(label="两层基准", config=self.cfg, coverage=0, best_r2=None, limited=True)
        lines = status.candidates(dict(stage="s2", sealed=True, decision=dict(selected=[candidate])))
        self.assertIn("R² —（覆盖有限）", lines[0])

    def test_system_python_syntax(self):
        import ast
        ast.parse(Path(status.__file__).read_text(encoding="utf8"), feature_version=(3, 6))


if __name__ == "__main__":
    unittest.main()
