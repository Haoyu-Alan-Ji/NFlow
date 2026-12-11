"""Persistent Slurm monitor for the camera-ready submission. No job resubmission."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import getpass
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time


ACCOUNT_FIELDS = "JobIDRaw,JobID,JobName,State,ExitCode,ElapsedRaw,AllocCPUS,ReqMem,MaxRSS,TotalCPU,NodeList".split(",")
SACCT_FAILURE = {"BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
                 "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "TIMEOUT"}
WAIT = {"PENDING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "RESV_DEL_HOLD", "CONFIGURING"}
MISSING_GRACE = 900
POLL_SECONDS = 180


def utc():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def write(path, content):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        f.write(content)
    os.replace(f.name, path)


def write_csv(path, fields, rows, delimiter=","):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields, delimiter=delimiter, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write(path, buf.getvalue())


def jobs(root):
    manifests = root / "manifests"
    with (manifests / "submissions.csv").open(encoding="utf-8-sig", newline="") as fp:
        submitted = list(csv.DictReader(fp))
    plan = read_json(manifests / "plan.json")["settings"]
    settings = {s["setting"]:s for s in plan}
    items = {}
    coverage = set()
    for batch in submitted:
        kind = batch["kind"]
        if kind == "final":
            continue  # the afterany sentinel must never wait for itself
        if kind not in ("simulation", "real", "mh"):
            raise ValueError(f"Unknown submission kind: {kind}")
        setting = batch["setting"]
        entries = settings[setting]["seeds"] if kind != "mh" else [400]
        if int(batch["task_count"]) != len(entries):
            raise ValueError(f"Manifest task/seed mismatch: {kind}/{setting}")
        jid = batch["job_id"]
        if not re.fullmatch(r"[0-9]+", jid):
            raise ValueError(f"Unexpected Slurm array ID {jid!r}")
        if (setting, kind) in coverage:
            raise ValueError(f"Duplicate array {setting}/{kind}")
        coverage.add((setting, kind))
        for index, seed in enumerate(entries):
            element = f"{jid}_{index}"
            if element in items:
                raise ValueError(f"Duplicate Slurm element {element}")
            items[element] = dict(job_id=jid, element=element, array_index=index, seed=int(seed),
                                  kind=kind, setting=setting, log_pattern=batch["log_pattern"])
    expected = {(setting, kind) for setting in settings
                for kind in ("mh", "real" if setting in ("boston", "gse32448") else "simulation")}
    if coverage != expected:
        raise ValueError(f"Submission coverage mismatch: missing {expected-coverage}, extra {coverage-expected}")
    return items


def command(args):
    proc = subprocess.run(args, capture_output=True, text=True, timeout=90)
    if proc.returncode:
        raise RuntimeError(f"{args[0]} ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def scheduler(items, mon):
    ids = ",".join(sorted({r["job_id"] for r in items.values()}))
    try:
        output = command(["squeue", "-r", "-h", "-j", ids, "-o", "%F|%K|%T|%R"])
    except RuntimeError as ex:
        if "invalid job id" not in str(ex).lower():
            raise
        output = command(["squeue", "-r", "-h", "-u", getpass.getuser(), "-o", "%F|%K|%T|%R"])
    queue = {}
    for line in output.splitlines():
        job, step, state, reason = [s.strip() for s in line.split("|",3)]
        key = f"{job}_{step}"
        if key in items:
            queue[key] = (state, reason)
    options = ["-j", ids, "-o", ",".join(ACCOUNT_FIELDS)]
    try:
        output = command(["sacct", "-nP", "--array", *options])
    except RuntimeError as ex:
        if not any(word in str(ex).lower() for word in ("unrecognized option", "unknown option")):
            raise
        output = command(["sacct", "-nP", *options])
    path = mon / "accounting.psv"
    accounted = {}
    if path.is_file():
        with path.open(newline="") as f:
            for row in csv.DictReader(f, delimiter="|"):
                accounted[(row["JobIDRaw"],row["JobID"])] = row
    current = {}
    for row in csv.DictReader(io.StringIO(output), fieldnames=ACCOUNT_FIELDS, delimiter="|"):
        if not row.get("JobID"):
            continue
        if None in row or any(row[k] is None for k in ACCOUNT_FIELDS):
            raise ValueError(f"Incomplete sacct record: {row}")
        accounted[(row["JobIDRaw"],row["JobID"])] = row  # includes .batch, .extern and numbered steps
        if row["JobID"] in items:
            current[row["JobID"]] = row
    write_csv(path, ACCOUNT_FIELDS, accounted.values(), "|")
    # Completed accounting can be purged while much longer MH extensions run.
    for row in accounted.values():
        if row["JobID"] in items and state_name(row["State"]) in {"COMPLETED"} | SACCT_FAILURE:
            current.setdefault(row["JobID"],row)
    return queue, current


def state_name(state):
    return state.split()[0].rstrip("+") if state.strip() else ""


def output_for(root, item):
    setting, seed = item["setting"], item["seed"]
    if item["kind"] == "mh":
        return root / "mh" / setting / f"seed_{seed}" / "summary.json"
    return root / "runs" / setting / f"seed_{seed}" / "accepted.json"


def log_file(root, item, account):
    pattern = item["log_pattern"]
    replace = {"%A":item["job_id"], "%a":str(item["array_index"]),
               "%j":(account or {}).get("JobIDRaw",item["element"]),
               "%x":(account or {}).get("JobName","%x")}
    for token, value in replace.items():
        pattern = pattern.replace(token,value)
    return str(root / pattern)


def product_ready(path, kind):
    try:
        obj = read_json(path)
    except (OSError, ValueError):
        return False
    return isinstance(obj,dict) and bool(obj) and (kind != "mh" or obj.get("converged") is True)


def classification(root, item, queued, acct, past, now):
    first_missing = past.get("first_missing", 0)
    raw, reason = "", ""
    if queued:
        raw, reason = queued
        state = state_name(raw)
        if "dependencyneversatisfied" in reason.lower():
            return "DEPENDENCY_ERROR", reason, 0
        if state in WAIT:
            return "QUEUED", reason, 0
        if state not in {"COMPLETED"} | SACCT_FAILURE:
            return "RUNNING", state, 0
    if acct:
        raw = acct["State"]
        reason = f"Slurm {raw}; ExitCode={acct['ExitCode']}"
    state = state_name(raw)
    if state in SACCT_FAILURE:
        return state, reason, 0
    if state == "COMPLETED":
        if acct and acct["ExitCode"] not in ("0:0","","0"):
            return "FAILED", reason, 0
        prod = output_for(root,item)
        if product_ready(prod, item["kind"]):
            return "COMPLETED", "", 0
        first_missing=first_missing or now
        state="MISSING_OUTPUT" if now-first_missing >= MISSING_GRACE else "WAITING_OUTPUT"
        return state, str(prod), first_missing
    if state in WAIT:
        return "QUEUED", state, 0
    if state:
        return "RUNNING", state, 0
    first_missing=first_missing or now
    return ("DISAPPEARED" if now-first_missing >= MISSING_GRACE else "WAITING_ACCOUNTING",
            "not visible in squeue or sacct", first_missing)


def events(mon, changes):
    if not changes:
        return
    path=mon/"events.csv"
    empty=not path.exists()
    with path.open("a",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=changes[0].keys())
        if empty:
            w.writeheader()
        w.writerows(changes)


def notify(root, text, subject):
    mon=root/"monitoring"
    write(mon/"notification.txt", text.rstrip()+"\n")
    with (mon/"notifications.log").open("a") as f:
        f.write(f"[{utc()}] {subject}\n{text.rstrip()}\n")
    destination=root/"manifests"/"notify_email.txt"
    address=destination.read_text().strip() if destination.is_file() else ""
    if not address:
        return
    if not re.fullmatch(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",address):
        raise ValueError("Invalid notification email in manifests/notify_email.txt")
    mail=shutil.which("mail") or shutil.which("mailx")
    if not mail:
        with (mon/"notifications.log").open("a") as f:
            f.write("mail/mailx unavailable; notice retained locally.\n")
        return
    try:
        subprocess.run([mail,"-s",subject,address],input=text,text=True,check=True,timeout=90)
    except (OSError, subprocess.SubprocessError) as ex:
        with (mon/"notifications.log").open("a") as f:
            f.write(f"mail delivery failed: {ex}\n")


def inspect_once(root, items):
    mon=root/"monitoring"
    previous=read_json(mon/"states.json",{})
    queue, accounting=scheduler(items,mon)
    now=time.time()
    stamp=utc()
    states,changes,failures,new_errors={},[],{},{}
    groups={}
    for key,item in items.items():
        old=previous.get(key,{})
        state,detail,since=classification(root,item,queue.get(key),accounting.get(key),old,now)
        logfile=log_file(root,item,accounting.get(key))
        states[key]=dict(state=state,detail=detail,first_missing=since,log=logfile)
        groups.setdefault((item["kind"],item["setting"]),Counter())[state]+=1
        if state in SACCT_FAILURE | {"DISAPPEARED","MISSING_OUTPUT","DEPENDENCY_ERROR"}:
            failures[key]=f"{key} {item['kind']} {item['setting']} seed {item['seed']} {state}: {detail}; log {logfile}"
            if old.get("state")!=state:
                new_errors[key]=failures[key]
        if state != old.get("state") or detail != old.get("detail"):
            changes.append(dict(timestamp_utc=stamp,element=key,kind=item["kind"],setting=item["setting"],
                seed=item["seed"],state=state,detail=detail,log=logfile))
    events(mon,changes)
    write(mon/"states.json",json.dumps(states,indent=2)+"\n")
    progress=[]
    for (kind,setting),counts in groups.items():
        progress.append(dict(kind=kind,setting=setting,total=sum(counts.values()),
            queued=counts["QUEUED"],running=counts["RUNNING"],completed=counts["COMPLETED"],
            failed=sum(counts[k] for k in SACCT_FAILURE | {"DISAPPEARED","MISSING_OUTPUT"}),
            dependency_error=counts["DEPENDENCY_ERROR"],waiting_accounting=counts["WAITING_ACCOUNTING"],
            waiting_output=counts["WAITING_OUTPUT"],as_of_utc=stamp))
    write_csv(mon/"progress.csv",list(progress[0]),progress)
    unfinished=any(e["state"] in ("QUEUED","RUNNING","DEPENDENCY_ERROR","WAITING_ACCOUNTING","WAITING_OUTPUT")
                   for e in states.values())
    if unfinished:
        if new_errors:
            notify(root,"\n".join(new_errors.values()),"NFlow camera-ready HPC job issue")
        return None
    if failures:
        notice="camera-ready HPC runs partially failed\n"+"\n".join(failures.values())
        status="failed"
    else:
        aggregator=[sys.executable,"-m","test.AAAI.camera_ready_hpc.summarize","--root",str(root)]
        log=mon/"summarize.log"
        with log.open("a") as fp:
            fp.write(f"[{stamp}] {aggregator!r}\n")
            fp.flush()
            code=subprocess.run(aggregator,cwd=root/"snapshot",stdout=fp,stderr=subprocess.STDOUT).returncode
        if code:
            notice=f"camera-ready HPC result verification or aggregation failed (exit {code}); log {log}"
            status="failed"
        else:
            notice="camera-ready HPC runs completed"
            status="completed"
    notify(root,notice,notice.splitlines()[0])
    write(mon/"final_status.json",json.dumps(dict(status=status,timestamp_utc=utc(),notification=notice))+"\n")
    return 0 if status=="completed" else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--final",action="store_true",help="Afterany sentinel; allow accounting to settle")
    args=parser.parse_args()
    root=args.root.resolve()
    mon=root/"monitoring"
    mon.mkdir(exist_ok=True)
    # The persistent process sleeps outside the lock; the afterany sentinel can take over.
    started=time.time()
    while True:
        with (mon/"monitor.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            final=read_json(mon/"final_status.json")
            if final:
                return 0 if final["status"]=="completed" else 1
            try:
                result=inspect_once(root,jobs(root))
            except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as ex:
                with (mon/"monitor_errors.log").open("a") as fp:
                    fp.write(f"[{utc()}] {ex}\n")
                if args.final and time.time()-started>=MISSING_GRACE:
                    notify(root,f"camera-ready HPC monitor could not verify final scheduler state: {ex}\n{mon/'monitor_errors.log'}",
                           "NFlow camera-ready HPC monitoring error")
                    return 1
            else:
                if result is not None:
                    return result
        time.sleep(30 if args.final else POLL_SECONDS)


if __name__=="__main__":
    raise SystemExit(main())
