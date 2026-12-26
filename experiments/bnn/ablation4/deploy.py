"""Use a single user-authenticated Windows OpenSSH session during deployment."""
import argparse
from pathlib import Path
import time
from ..msi_bnn import client
from . import RUN, REMOTE

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[2] / 'data/bnn/ablation4' / RUN
OPS = ('inventory', 'upload', 'pilot', 'peek', 'submit', 'status', 'verify', 'recover', 'close')


def script(local, run, op):
    if run != RUN or op not in OPS:
        raise ValueError(op)
    p = (f'set -eo pipefail\numask 077\ntest "$(id -un)" = "{client.msi_user()}"\n'
         'test "$HOME" = "$(getent passwd "$(id -un)" | cut -d: -f6)"\ncd "$HOME"\n'
         f'run="$HOME/{REMOTE}"\nold="$HOME/NFlow/msi_bnn/finetune_20261222_79dd0ab_a"\n')
    if op == 'inventory':
        return p + (HERE/'inventory.sh').read_text(encoding='utf8')
    if op == 'upload':
        blob = (local/'source.tar.gz').read_bytes()
        if len(blob)>3000000:
            raise ValueError('Only a compact source snapshot is allowed')
        return p + 'mkdir "$run"; cd "$run"; mkdir logs pilot\n' + client.blob(blob, 'source.tar.gz') + """
tar -xzf source.tar.gz
cp "$old/activate.sh" ./activate.sh
sha256sum -c checksums.txt
source ./activate.sh
cd src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONNOUSERSITE=1
python -B -m experiments.bnn.ablation4.schedule environment
"""
    if op == 'peek':
        return p + """cd "$run"
squeue -u "$USER" -h -o '%i|%j|%T|%R|%M|%b' | head -20 || true
cat jobs.json
for f in logs/pilot*.log; do if test -f "$f"; then tail -35 "$f"; fi; done
if test -s pilot/accepted.json; then head -c 1800 pilot/accepted.json; fi
"""
    if op == 'status':
        return p + 'python3 -B "$run/src/experiments/bnn/ablation4/status.py" --collect\n'
    return p + 'cd "$run/src"\nsource ../activate.sh\npython -Bu -m experiments.bnn.ablation4.schedule ' + op + '\n'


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
    client.request(LOCAL,op)
    if op == 'close':
        return
    for _ in range(360):
        time.sleep(0.5)
        done = LOCAL/(op+'.done')
        if done.exists() and done.stat().st_size:
            print((LOCAL/(op+'.output')).read_text(encoding='utf8').split('NFLOW_BUNDLE:')[0])
            raise SystemExit(int(done.read_text()))
        if (LOCAL/'closed').exists():
            raise RuntimeError('MSI SSH closed')
    raise TimeoutError('Check operation receipt before retrying')


if __name__ == '__main__':
    main()
