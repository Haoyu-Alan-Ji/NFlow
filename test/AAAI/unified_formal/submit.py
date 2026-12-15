"""Submit the frozen MSI rerun and record each accepted array before submitting the next."""
import argparse
import csv
import os
from pathlib import Path
import subprocess


def submit(root):
    import fcntl  # Slurm submission uses a POSIX file lock on MSI.

    os.chdir(root)
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    monitoring = root / "monitoring"
    monitoring.mkdir(exist_ok=True)
    registry = monitoring / "submissions.csv"
    job = str(root / "test/AAAI/unified_formal/job.sh")
    partitions = ("msismall", "amdsmall", "agsmall", "amd512", "msibigmem", "amd2tb", "ag2tb")
    nodes = subprocess.check_output(["sinfo", "-N", "-h", "-o", "%P|%m|%l|%a"], text=True)
    available = {}
    for line in nodes.splitlines():
        part, mem, limit, status = (v.strip() for v in line.split("|"))
        part = part.rstrip("*")
        if part not in partitions or status != "up" or not mem.rstrip("+").isdigit():
            continue
        days, _, clock = limit.rpartition("-")
        hours = 99999 if limit == "infinite" else int(days or 0)*24 + int(clock.split(":")[0])
        if hours >= 24:
            available[part] = max(available.get(part, 0), int(mem.rstrip("+")))

    def queue(kind, indices, mem_gib, parents, name):
        with registry.open(newline="") as stream:
            prev = [r for r in csv.DictReader(stream) if r["kind"] == name and r["reason"] == "initial"]
        if prev:
            return prev[0]["job_id"]
        pool = ",".join(p for p in partitions if available.get(p, 0) >= mem_gib*1024)
        if not pool:
            raise RuntimeError(f"No eligible general CPU partition for {mem_gib} GiB")
        cmd = ["sbatch", "--parsable", "--job-name=nfu-"+name, "--ntasks=1", "--cpus-per-task=1",
               "--time=24:00:00", f"--mem={mem_gib}G", "--partition="+pool, "--chdir="+str(root),
               "--output="+str(logs/"%x-%A_%a.out"), "--error="+str(logs/"%x-%A_%a.err")]
        if indices:
            cmd += ["--array="+indices]
        if parents:
            cmd += ["--kill-on-invalid-dep=yes", "--dependency=afterok:"+":".join(parents)]
        identifier = subprocess.check_output([*cmd, job, str(root), kind], text=True).strip().split(";")[0]
        if not identifier.isdigit():
            raise RuntimeError(identifier)
        with registry.open("a", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerow([identifier, name, indices or "single", "initial"])
        print(name, identifier, indices, flush=True)
        return identifier

    with (monitoring/"submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not registry.exists():
            registry.write_text("job_id,kind,indices,reason\n")
        prep = queue("prepare", "", 16, [], "prepare")
        low = queue("vi", "0-239%72", 32, [prep], "vi")
        high = queue("vi", "240-269%18", 256, [prep], "vi-hd")
        mh = queue("mh", "0-49%50", 16, [prep], "mh")
        queue("summary", "", 24, [low, high, mh], "summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    submit(parser.parse_args().root.resolve())
