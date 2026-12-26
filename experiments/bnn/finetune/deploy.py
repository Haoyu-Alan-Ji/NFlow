"""Short-lived deployment terminal. All authentication belongs to Windows OpenSSH."""
from pathlib import Path
import argparse
from experiments.bnn.msi_bnn import client

RUN = "finetune_20261222_79dd0ab_a"
OLD = "bnn_20261222_28f932d_a"
LOCAL = Path("data/bnn/finetune") / RUN
HERE = Path(__file__).resolve().parent
ACTIONS = ("inventory", "plan_old", "clean_old", "upload", "environment", "pilot",
           "peek", "budget", "submit", "verify", "status", "close")
STATUS = "python3 -B NFlow/msi_bnn/" + RUN + "/src/experiments/bnn/finetune/status.py --root NFlow/msi_bnn/" + RUN


def script(local, run, op):
    if run != RUN or op not in ACTIONS:
        raise ValueError("Wrong batch")
    p = (f'set -eo pipefail\numask 077\ntest "$(id -un)" = {client.msi_user()}\n'
         'test "$HOME" -ef "$(getent passwd "$(id -un)" | cut -d: -f6)"\n'
         'test -O "$HOME"\ncd "$HOME"\n'
         f'run="$HOME/NFlow/msi_bnn/{run}"\nold="$HOME/NFlow/msi_bnn/{OLD}"\n')
    if op == "inventory":
        return p + (HERE/"inventory.sh").read_text(encoding="utf8")
    if op in ("plan_old", "clean_old"):
        code = (local/"retire_previous.py").read_text(encoding="utf8")
        import hashlib
        if (local/"retire.sha256").read_text().strip() != hashlib.sha256(code.encode()).hexdigest():
            raise ValueError("Cleanup code changed")
        digest = "plan"
        if op == "clean_old":
            import re
            digest = (local/"approved-manifest.sha256").read_text().strip()
            if not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("Expected exact manifest digest")
        return p + f"python3 -Bu - {digest} <<'NF_RETIRE'\n" + code + "\nNF_RETIRE\n"
    if op == "status":
        return p + STATUS + "\n"
    if op == "upload":
        b = (local/"source.tar.gz").read_bytes()
        if len(b)>2500000:
            raise ValueError("Source archive too large")
        return p + 'mkdir "$run"; cd "$run"; mkdir logs pilot\n' + client.blob(b,"source.tar.gz") + """
tar -xzf source.tar.gz
python3 -B - <<'NF_HASH'
from pathlib import Path
import hashlib,json
v=json.load(open('source.json'))
for name,h in list(v['sources'].items())+[('../protocol.json',v['protocol_sha256'])]:
    assert hashlib.sha256((Path('src')/name).read_bytes()).hexdigest()==h,name
print('Verified source',v['revision'],len(v['sources']))
NF_HASH
"""
    p += 'cd "$run"\n'
    if op == "environment":
        return p + 'bash -l src/experiments/bnn/finetune/environment.sh "$run" "$old"\n'
    if op == "peek":
        return p + """
squeue -h -u "$USER" -o '%i|%j|%T|%M|%L|%R|%b' | head -25 || true
if test -s pilot/jobs.txt;then
 ids=$(paste -sd, pilot/jobs.txt)
 sacct -nP -j "$ids" -o JobID,Elapsed,MaxRSS,Timelimit,State,ExitCode,AllocTRES
 for f in pilot/*.log; do if test -f "$f";then echo "$f"; tail -25 "$f";fi;done
fi
if test -s pilot/current;then
 f=$(cat pilot/current)
 if test -s "$f/pilot.json";then echo GPU_VALIDATED;fi
fi
"""
    if op == "pilot":
        p += client.blob((local/"site.json").read_bytes(),"site.json")
    p += 'source ./activate.sh\ncd src\n'
    module = "site" if op in ("pilot", "budget") else "slurm"
    return p + f'python -Bu -m experiments.bnn.finetune.{module} --root "$run" {op}\n'


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("connect",)+ACTIONS)
    args=parser.parse_args()
    client.ACTIONS=ACTIONS
    client.script=script
    if args.action=="connect":
        LOCAL.mkdir(exist_ok=True, parents=True)
        for item in ("closed","request","inventory.done"):
            (LOCAL/item).unlink(missing_ok=True)
        client.session(LOCAL,RUN,client.msi_host())
    else:
        client.request(LOCAL,args.action)
