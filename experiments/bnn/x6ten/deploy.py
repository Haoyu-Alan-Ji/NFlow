"""Use a single user-authenticated Windows OpenSSH session during deployment."""
import argparse
from pathlib import Path
import time
from ..msi_bnn import client
from . import CPU, RUN, REMOTE, PRIOR

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[2] / 'data/bnn/x6ten' / RUN
OPS = ('inventory', 'upload', 'repilot', 'pilot', 'peek', 'submit', 'inspect', 'status', 'verify', 'recover', 'close', 'queue', 'diagnose')


def script(local, run, op):
    if run != RUN or op not in OPS:
        raise ValueError(op)
    p = (f'set -eo pipefail\numask 077\ntest "$(id -un)" = "{client.msi_user()}"\n'
         'test "$HOME" = "$(getent passwd "$(id -un)" | cut -d: -f6)"\ncd "$HOME"\n'
         f'run="$HOME/{REMOTE}"\nold="$HOME/NFlow/msi_bnn/{PRIOR}"\n')
    if CPU:
        p += 'unset NFLOW_GH175_CPU NFLOW_GH425_CPU NFLOW_GH103_CPU NFLOW_GH_CPU NFLOW_ACT_CPU NFLOW_U_CPU NFLOW_RWF_CPU\nexport NFLOW_X6TEN_CPU=1 CUDA_VISIBLE_DEVICES="" MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2\n'
    if op == 'inventory':
        return p + (HERE/'inventory.sh').read_text(encoding='utf8')
    if op == 'queue':
        return p + """cd "$run"
date -Is
squeue -h -u "$USER" -o '%i|%j|%T|%M|%l|%R|%S' | head -18 || true
squeue --start -h -u "$USER" -o '%i|%T|%S|%R' | head -10 || true
squeue -h -r -u "$USER" -o '%P|%T|%R' | sort | uniq -c | head -14 || true
python3 -c 'import json; print([(j["id"],j["role"],j["stage"], j["dependency"]) for j in json.load(open("jobs.json"))["jobs"]])'
for f in logs/handoff*.log logs/prepare*.log logs/advance*.log logs/guard*.log logs/finish*.log; do if test -f "$f"; then tail -18 "$f"; fi; done
for f in $(ls -t logs/worker*.log 2>/dev/null | head -3); do tail -8 "$f"; done
if test -s budget.json; then cat budget.json; fi
if test -e errors; then ls -t errors | head -5 || true; fi
./monitor
"""
    if op in ('upload','repilot'):
        blob = (local/'source.tar.gz').read_bytes()
        if len(blob)>3000000:
            raise ValueError('Only a compact source snapshot is allowed')
        if op=='repilot':
            # Retain failed preflight in full. No changes after a successful pilot or any production submission.
            p += """test -d "$run" && test ! -e "$run/pilot/accepted.json" || exit 1
python3 - "$run" <<'PY'
import json, pathlib, subprocess, sys
p=pathlib.Path(sys.argv[1])
if (p/'jobs.json').exists():
    x=json.loads((p/'jobs.json').read_text())
    assert not x.get('pending') and not x.get('batch')
    for j in x['jobs']:
        assert j.get('role') in ('handoff','pilot') and j['id'].isdigit()
        assert not subprocess.check_output(['squeue','-h','-u',__import__('getpass').getuser(),'-o','%A']).decode().splitlines().count(j['id'])
        state=subprocess.check_output(['sacct','-nPX','-j',j['id'],'-o','State']).decode().strip().split()[0]
        assert state in ('COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL')
assert not (p/'datasets/confirm.json').exists()
shortcut=p.parents[1]/'x6ten-status'
if shortcut.is_symlink() and shortcut.resolve()==(p/'monitor').resolve():
    shortcut.unlink()
p.rename(p.with_name('failed-pilot-'+p.name+'-'+str((p/'source.tar.gz').stat().st_mtime_ns)))
PY
"""
        return p + 'mkdir "$run"; cd "$run"; mkdir logs pilot\n' + client.blob(blob, 'source.tar.gz') + """
tar -xzf source.tar.gz
cp "$old/activate.sh" ./activate.sh
if [[ "$NFLOW_X6TEN_CPU" == 1 ]]; then
    echo >> ./activate.sh
    echo 'unset NFLOW_GH175_CPU NFLOW_GH425_CPU NFLOW_GH103_CPU NFLOW_GH_CPU NFLOW_ACT_CPU NFLOW_U_CPU NFLOW_RWF_CPU' >> ./activate.sh
    echo 'export NFLOW_X6TEN_CPU=1 CUDA_VISIBLE_DEVICES="" MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 OPENBLAS_NUM_THREADS=1' >> ./activate.sh
fi
sha256sum -c checksums.txt
source ./activate.sh
cd src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
python -B -m experiments.bnn.x6ten.schedule environment
"""
    if op == 'diagnose':
        return p + '''cd "$run"
date -Is
for f in logs/handoff*.log logs/prepare*.log logs/*guard*.log logs/freeze*.log logs/finish*.log logs/pilot*.log; do if test -f "$f"; then tail -18 "$f"; fi; done
if test -d errors; then for f in $(ls -t errors/*.json | head -4); do head -c 1400 "$f"; done; fi
if test -f complete.json; then cat complete.json; fi
if test -f decisions/frozen.json; then cat decisions/frozen.json; fi
./monitor
'''
    if op == 'peek':
        return p + """cd "$run"
squeue -u "$USER" -h -o '%i|%j|%T|%R|%M|%b' | head -20 || true
python3 -c 'import json; print([(j["id"], j["stage"], j["dependency"]) for j in json.load(open("jobs.json"))["jobs"]])'
for f in logs/prepare*.log logs/advance*.log logs/*guard*.log logs/finish*.log logs/score*.log logs/handoff*.log; do if test -f "$f"; then tail -15 "$f"; fi; done
for f in $(ls -t logs/worker*.log 2>/dev/null | head -3); do tail -8 "$f"; done
for f in logs/pilot*.log; do if test -f "$f"; then tail -45 "$f"; fi; done
if test -s pilot/receipt.json; then head -c 1000 pilot/receipt.json; fi
"""
    if op == 'inspect':
        return p + 'cd "$run"\n./monitor\n'
    if op == 'status':
        return p + 'cd "$run/src"; source ../activate.sh; python -B -m experiments.bnn.x6ten.status --collect\n'
    return p + 'cd "$run/src"\nsource ../activate.sh\npython -Bu -m experiments.bnn.x6ten.schedule ' + op + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('connect',)+OPS)
    op = parser.parse_args().action
    client.ACTIONS = OPS
    client.script = script
    LOCAL.mkdir(parents=True, exist_ok=True)
    if op == 'connect':
        for name in ('closed','request','inventory.done'):
            (LOCAL/name).unlink(missing_ok=True)
        client.session(LOCAL, RUN, client.msi_host())
        return
    if op!='close' and not (LOCAL/'inventory.done').exists():
        raise RuntimeError('Please start the MSI console first')
    client.request(LOCAL,op)
    if op == 'close':
        return
    for _ in range(2400):
        time.sleep(0.5)
        done = LOCAL/(op+'.done')
        if done.exists() and done.stat().st_size:
            with (LOCAL/(op+'.output')).open(encoding='utf8') as output:
                for line in output:
                    if line.startswith('NFLOW_BUNDLE:'):
                        break
                    print(line,end='')
            raise SystemExit(int(done.read_text()))
        if (LOCAL/'closed').exists():
            raise RuntimeError('MSI SSH closed')
    raise TimeoutError('Check operation receipt before retrying')


if __name__ == '__main__':
    main()
