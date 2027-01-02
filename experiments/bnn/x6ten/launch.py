"""Submit this cohort from a single authenticated Windows connection."""
import argparse
import subprocess
import sys
import time

from ..msi_bnn import client
from . import bundle
from .deploy import LOCAL
from .protocol import read, sha, write

MODULE = 'experiments.bnn.x6ten.'
PYTHON = [sys.executable, '-Bu', '-X', 'utf8', '-m']


from ..activation600.launch import site_from as previous_site

def site_from(text,user):
    return dict(previous_site(text,user),high_mem_gb=32)


def wait_for_login(seconds, connection=None):
    start = time.monotonic()
    closed = LOCAL/'closed'
    prior = closed.stat().st_mtime_ns if closed.exists() else None
    while True:
        if connection is not None and connection.poll() is not None:
            raise ConnectionError('Login ended')
        done = LOCAL/'inventory.done'
        if not closed.exists() and done.exists() and done.stat().st_size:
            if done.read_text() != '0':
                raise RuntimeError('MSI inventory failed')
            return
        if (closed.exists() and closed.stat().st_mtime_ns != prior) or time.monotonic()-start >= seconds:
            raise TimeoutError('Login window closed or timed out. No submission made.')
        time.sleep(1)


def submit():
    path = LOCAL/'inventory.output'
    site = site_from(path.read_text(encoding='utf8'), client.msi_user())
    site['inventory_sha256'] = sha(path)
    write(LOCAL/'site.json',site)
    print('Verified CPU site',site,flush=True)
    bundle.build()
    subprocess.run(PYTHON+[MODULE+'bundle','--check'],cwd=LOCAL/'src',check=True)
    for action in ('upload','pilot','verify'):
        subprocess.run(PYTHON+[MODULE+'deploy',action],cwd=bundle.WORK,check=True)


def track(watch):
    failures=0
    while True:
        rc=subprocess.run(PYTHON+[MODULE+'monitor','--session'],cwd=bundle.WORK).returncode
        if rc:
            failures+=1
            if not watch or failures>=4 or (LOCAL/'closed').exists():
                raise RuntimeError('Check deployment connection and latest status')
            time.sleep(60)
            continue
        failures=0
        state = read(LOCAL/'last-status.json')
        if not watch or state['remote_complete'] or state['infrastructure'] or state['warnings']:
            return
        time.sleep(120)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--login',action='store_true')
    parser.add_argument('--wait',type=int,default=1,help='seconds to wait for the inventory receipt')
    parser.add_argument('--watch',action='store_true',help='follow the same connection through collection')
    args=parser.parse_args()
    if any((LOCAL/name).exists() for name in ('upload.done','pilot.done','submit.done')):
        raise RuntimeError('Check the registered batch with MSI-status.cmd before attempting recovery.')
    tested = {p:sha(bundle.WORK/p) for p in bundle.included()}
    client_process = None
    if args.login:
        (LOCAL/'inventory.done').unlink(missing_ok=True)
        client_process = subprocess.Popen(PYTHON+[MODULE+'deploy','connect'],cwd=bundle.WORK)
    wait_for_login(max(args.wait,600 if args.login else 1), client_process)
    if tested != {p:sha(bundle.WORK/p) for p in bundle.included()}:
        raise RuntimeError('Source changed during login. Check and repeat tests.')
    submit()
    track(args.watch)
    if (LOCAL/'received.json').exists() and not (LOCAL/'closed').exists():
        client.request(LOCAL,'close')


if __name__=='__main__':
    main()
