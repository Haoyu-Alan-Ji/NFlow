"""Short-lived Windows deployment console. OpenSSH exclusively owns authentication.

Use the existing Windows terminal for password/Duo. This program does not read the
console, launch a network listener, or accept free-form shell commands. The
predefined actions end after handoff. Submitted jobs never depend on this client.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

HERE=Path(__file__).resolve().parent
ACTIONS=("inventory","upload","environment","pilot","peek","budget","submit","verify","status","close")
PATTERN=r"[A-Za-z0-9][A-Za-z0-9_.-]{0,64}"


def safe(s):
    if not re.fullmatch(PATTERN,s):
        raise ValueError(s)
    return s


def msi_user():
    """Read only the login name. Passwords and Duo stay with OpenSSH."""
    path = HERE.parents[2] / "data/bnn/msi-user.txt"
    user = os.environ.get("NFLOW_MSI_USER", "").strip()
    if not user and path.is_file():
        user = path.read_text(encoding="utf-8-sig").strip()
    if not re.fullmatch(PATTERN, user):
        raise ValueError("Set NFLOW_MSI_USER or put one MSI username in data/bnn/msi-user.txt")
    return user


def msi_host():
    return msi_user() + "@login.msi.umn.edu"


def blob(payload, dest):
    text=base64.encodebytes(payload).decode()
    digest=hashlib.sha256(payload).hexdigest()
    return f"""base64 -d > {dest} <<'NF_PAYLOAD'
{text}NF_PAYLOAD
echo '{digest}  {dest}' | sha256sum -c -
"""


def script(local,run,op):
    run=safe(run)
    if op=="inventory":
        return (HERE/"inventory.sh").read_text(encoding="utf8")
    prefix='set -eo pipefail\numask 077\nrun="$HOME/NFlow/msi_bnn/'+run+'"\n'
    if op=="upload":
        b=(local/"source.tar.gz").read_bytes()
        if len(b)>4000000:
            raise ValueError("Only a compact source bundle may be deployed")
        return prefix+'''mkdir -p "$HOME/NFlow/msi_bnn"
mkdir "$run"; cd "$run"; mkdir logs pilot
pwd -P
'''+blob(b,"source.tar.gz")+'''tar -xzf source.tar.gz
python3 - <<'PY'
import json,hashlib
from pathlib import Path
v=json.load(open('source.json'))
for name,h in list(v['sources'].items())+[('../protocol.json',v['protocol_sha256'])]:
 assert hashlib.sha256((Path('src')/name).read_bytes()).hexdigest()==h,name
print('Verified source',v['revision'],len(v['sources']))
PY
'''
    prefix+='cd "$run"\n'
    if op=="environment":
        return prefix+"bash -l src/experiments/bnn/msi_bnn/environment.sh \"$run\"\n"
    if op=="pilot":
        return prefix+blob((local/"site.json").read_bytes(),"site.json")+'''source ./activate.sh
cd src
python -B -m experiments.bnn.msi_bnn.site --root "$run" pilot
'''
    if op=="peek":
        return prefix+'''squeue -u "$USER" -h -o '%i|%j|%P|%T|%M|%L|%b|%R' | head -50 || true
if test -f pilot/jobs.txt; then
 ids=$(paste -sd, pilot/jobs.txt)
 sacct -nPX -j "$ids" -o JobID,Elapsed,Timelimit,State,ExitCode,AllocTRES || true
 for f in pilot/*.log; do echo "$f"; tail -20 "$f"; done
fi
if test -s pilot/current; then
 p=$(cat pilot/current); if test -s "$p/pilot.json"; then echo 'GPU_VALIDATED'; fi
fi
'''
    if op=="status":
        return prefix+'python3 -B "$run/src/experiments/bnn/msi_bnn/status.py" --root "$run"\n'
    prefix+='source ./activate.sh\ncd src\n'
    if op=="budget":
        return prefix+'python -B -m experiments.bnn.msi_bnn.site --root "$run" budget\n'
    if op in ("submit","verify"):
        return prefix+'python -B -m experiments.bnn.msi_bnn.slurm --root "$run" '+op+'\n'
    raise ValueError(op)


def session(local,run,host):
    if not re.fullmatch(r"[\w.-]+(@[\w.-]+)?",host):
        raise ValueError("Bad host")
    print("MSI / NFlow. Please authenticate with OpenSSH below. Keep this window open until handoff.",flush=True)
    proc=subprocess.Popen(["ssh.exe","-T","-o","StrictHostKeyChecking=yes","-o","ServerAliveInterval=45",
        "-o","ServerAliveCountMax=4","-o","ConnectTimeout=25",host,"bash -l"],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def run_step(op):
        marker="NF_"+uuid.uuid4().hex
        body=script(local,run,op)
        # The host runs each operation in its own subshell. Local stderr stays with the user.
        command=f"printf '\\n{marker}_BEGIN\\n'\n(\n{body}\n) 2>&1\nprintf '\\n{marker}_END:%d\\n' \"$?\"\n"
        import threading
        def send():
            try:
                proc.stdin.write(command.encode())
                proc.stdin.flush()
            except (BrokenPipeError,OSError):
                pass
        writer=threading.Thread(target=send,daemon=True)
        writer.start()
        started=False
        target=local/(op+".output")
        while True:
            b=proc.stdout.readline()
            if not b:
                raise ConnectionError("SSH session ended")
            line=b.decode("utf8","replace").rstrip()
            if not started:
                if line==marker+"_BEGIN":
                    started=True
                    target.write_bytes(b"")
                    print("Connected. Running",op,flush=True)
                continue
            if line.startswith(marker+"_END:"):
                rc=int(line.split(":")[-1])
                break
            with target.open("ab") as f:
                f.write(b)
        writer.join(timeout=5)
        (local/(op+".done")).write_text(str(rc),encoding="ascii")
        print(op,"exit",rc,flush=True)
    try:
        flag=local/"request"
        run_step("inventory")
        idle=time.monotonic()
        while proc.poll() is None and time.monotonic()-idle<2700:
            if flag.is_file():
                op=flag.read_text(encoding="ascii").strip()
                flag.unlink()
                if op=="close":
                    break
                if op not in ACTIONS:
                    raise ValueError("Unsupported action")
                run_step(op)
                idle=time.monotonic()
            time.sleep(1)
    finally:
        if proc.poll() is None:
            proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
        (local/"closed").write_text(str(proc.returncode))
        print("MSI deployment session closed.")


def request(local,op):
    if (local/"closed").exists():
        raise RuntimeError("No active session")
    for name in ("request","request.pending"):
        if (local/name).exists():
            raise RuntimeError("A request is already pending")
    (local/(op+".done")).unlink(missing_ok=True)
    pending=local/"request.pending"
    pending.write_text(op,encoding="ascii")
    pending.rename(local/"request")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("local",type=Path)
    parser.add_argument("action",choices=["connect",*ACTIONS])
    parser.add_argument("--run")
    parser.add_argument("--host")
    args=parser.parse_args()
    if args.action=="connect":
        if not args.run or not args.host:
            parser.error("Specify the MSI host and run id")
        for p in ("closed","request","inventory.done"):
            (args.local/p).unlink(missing_ok=True)
        session(args.local,args.run,args.host)
    else:
        request(args.local,args.action)
