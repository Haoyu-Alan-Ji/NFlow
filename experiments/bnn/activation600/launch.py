"""Submit this cohort from a single authenticated Windows connection."""
import argparse
import math
import re
import subprocess
import sys
import time

from ..msi_bnn import client
from . import bundle
from .deploy import LOCAL
from .protocol import read, sha, write

MODULE = 'experiments.bnn.activation600.'
PYTHON = [sys.executable, '-Bu', '-X', 'utf8', '-m']


def site_from(text, user):
    def fields(pattern):
        match = re.search(pattern, text, re.M)
        if not match:
            raise ValueError('Check MSI inventory: '+pattern)
        return match.groups()

    def free(who, name):
        title = f"Quota for {who} '{name}'"
        if text.count(title) != 1:
            raise ValueError('Missing or ambiguous '+who+' quota')
        section = text.split(title,1)[1].split('Quota for ',1)[0]
        pairs = re.findall(r'^(Usage|Quota)[ \t]*\|[ \t]*([\d.,]+)[ \t]*(TB|GB|MB)?[ \t]*$',section,re.M)
        if (len(pairs) != 4 or [p[0] for p in pairs] != ['Usage','Quota']*2 or
                [bool(p[2]) for p in pairs] != [True,True,False,False]):
            raise ValueError('Cannot verify '+who+' storage quota')
        usage, limit, files, total = (float(x.replace(',',''))*{'TB':1000,'GB':1,'MB':.001,'':1}[unit]
                                      for _,x,unit in pairs)
        return math.floor(limit-usage), int(total-files)

    fields(r'^msismall\*?\|.*\|4-00:00:00$')
    for item in ('State=UP','MaxTime=4-00:00:00','QoS=common_agate','Project storage writable',
                 'inspection-finished'):
        if item not in text:
            raise ValueError('Missing '+item)
    account, = fields(r'^'+re.escape(user)+r'\|([\w.-]+)$')
    jobs, submitted = fields('^'+re.escape(account)+r'\|\|\|normal\|(\d+)\|(\d+)\|')
    cpus, memory = fields(r'^common_agate\|cpu=(\d+),[^|\n]*mem=(\d+)T\b')
    size, = fields(r'^MaxArraySize\s*=\s*(\d+)')
    home, home_files = free('user',user)
    shared, shared_files = free('group',account)
    if min(home,shared)<12 or min(home_files,shared_files)<10000:
        raise ValueError('Check storage before pilot')
    return dict(account=account,cpu_partition='msismall',worker_cpus=6,worker_mem_gb=16,
                cpu_cpus=6,cpu_mem_gb=64,cpu_minutes=600,cpu_max_minutes=5760,pilot_minutes=150,
                account_cpus=int(cpus),account_mem_gb=int(memory)*1000,
                max_submitted=min(int(jobs),int(submitted)),max_array=int(size)-1,
                available_gb=home,available_files=home_files,group_gb=shared,group_files=shared_files)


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
    while True:
        subprocess.run(PYTHON+[MODULE+'monitor','--session'],cwd=bundle.WORK,check=True)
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
    try:
        if tested != {p:sha(bundle.WORK/p) for p in bundle.included()}:
            raise RuntimeError('Source changed during login. Check and repeat tests.')
        submit()
        track(args.watch)
    finally:
        if (args.login or args.watch) and not (LOCAL/'closed').exists():
            client.request(LOCAL,'close')


if __name__=='__main__':
    main()
