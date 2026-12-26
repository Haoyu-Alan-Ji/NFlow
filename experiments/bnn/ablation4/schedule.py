"""MSI controller. Submit a held CPU preparation, a seed array and its afterany report."""
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

from ..finetune.status import call, query
from .protocol import ROOT, RUN, SEEDS, PILOT, write, read, now, verify, missing, sha


def budget(site, pilot):
    if not pilot['ok'] or 'A100' not in pilot['gpu'] or pilot['peak_mb']*2>pilot['total_mb']:
        raise RuntimeError('Unverified GPU or insufficient memory')
    times=pilot['p90_s']
    if len(times)!=4 or not all(t>0 and math.isfinite(t) for t in times):
        raise ValueError('Invalid timing')
    # Include all cold startup and readout from the pilot again as a conservative allowance.
    seconds=pilot['wall_s']+2000*sum(times)
    minutes=max(20,math.ceil(2.5*seconds/60))
    size=max(4,math.ceil(4*100*pilot['bytes_per_seed']/1e9))
    if (minutes>site['gpu_max_minutes'] or size>=site['available_gb'] or
            site['available_files']<20000 or site['max_submitted']<102 or site['max_array']<=max(SEEDS)):
        raise RuntimeError('Resources outside inspected limits')
    return dict(minutes=minutes,upper_seed_s=seconds,reserve_gb=size,reserve_files=20000,
                pilot=pilot,site=site)


def spec(stage,attempt,site,revision,seeds=(),dependency='',minutes=None):
    gpu=stage in ('worker','pilot')
    role='gpu' if gpu else 'cpu'
    if stage=='worker' and (not seeds or not set(seeds)<=set(SEEDS) or len(set(seeds))!=len(seeds)):
        raise ValueError('Unexpected array indices')
    array=''
    if seeds:
        indices='400-499' if list(seeds)==list(SEEDS) else ','.join(map(str,seeds))
        array=indices+'%'+str(min(site['concurrency'],len(seeds)))
    name='nf4'+revision[:8]+'-'+stage+str(attempt)
    log=str(ROOT/'logs'/(stage+str(attempt)+('-%A_%a' if seeds else '-%j')+'.log'))
    minutes=minutes or site['pilot_minutes' if gpu else 'cpu_minutes']
    args=['sbatch','--parsable','--job-name='+name,'--nodes=1','--ntasks=1','--no-requeue',
          '--account='+site['account'],'--partition='+site[role+'_partition'],
          '--chdir='+str(ROOT/'src'),'--output='+log,'--error='+log,'--time='+str(minutes),
          '--mem='+str(site[role+'_mem_gb'])+'G','--cpus-per-task='+str(site[role+'_cpus'])]
    if gpu:
        args+=['--gres=gpu:'+site['gpu_type']+':1','--tmp=4G']
    if array:
        args.append('--array='+array)
    if dependency:
        args+=['--dependency='+dependency,'--kill-on-invalid-dep=yes']
    elif stage=='prepare':
        args.append('--hold')
    args += [str(ROOT/'src/experiments/bnn/ablation4/job.sh'),str(ROOT),stage]
    return dict(name=name,stage=stage,attempt=attempt,dependency=dependency,array=array,
                seeds=list(seeds),minutes=minutes,command=args,partition=site[role+'_partition'],
                account=site['account'],log=log)


def accept(reg,job):
    path=ROOT/'jobs.json'
    for prior in reg['jobs']:
        if prior['name']==job['name']:
            if prior['command']!=job['command']:
                raise ValueError('Submission arguments changed')
            return prior
    if reg.get('pending'):
        if reg['pending']!=job:
            raise RuntimeError('Unresolved submission '+str(reg['pending']))
        q,a,errors=query([],name=job['name'])
        ids={r['id'] for r in q+a}
        if errors or len(ids)!=1:
            raise RuntimeError('Cannot reconcile sbatch response '+job['name'])
        jid=ids.pop()
    else:
        reg['pending']=job
        write(path,reg)
        try:
            answer=subprocess.check_output(job['command'],text=True,timeout=90,
                         env={k:v for k,v in os.environ.items() if not k.startswith('SBATCH_')})
        except subprocess.CalledProcessError:
            reg['pending']=None
            write(path,reg)
            raise
        jid=answer.strip().split(';')[0]
        if not jid.isdigit():
            raise RuntimeError('Unknown sbatch response '+answer)
    job=dict(job,id=jid,submitted=now())
    reg['jobs'].append(job)
    reg['pending']=None
    write(path,reg)
    print(job['stage'],jid,job['array'],job['dependency'],flush=True)
    return job


def check_held(job,controller):
    def tokens(s):
        return set(re.findall(r'(afterok|afterany):(\d+)',s))
    for k,v in [('JobName',job['name']),('Partition',job['partition']),('Account',job['account'])]:
        if k+'='+v not in controller:
            raise RuntimeError('Unrecognized '+k+' for '+job['id'])
    field=re.search(r'\bDependency=(\S+)',controller)
    if tokens(field.group(1) if field else '')!=tokens(job['dependency']):
        raise RuntimeError('Dependency mismatch for '+job['id'])
    if job['seeds']:
        seen=set()
        for span in re.findall(r'\bArrayTaskId=([\d,\-]+)',controller):
            for part in span.split(','):
                a,_,b=part.partition('-')
                seen.update(range(int(a),int(b or a)+1))
        if seen!=set(job['seeds']) or 'ArrayJobId='+job['id'] not in controller:
            raise RuntimeError('Wrong seed coverage '+str(seen))


def handoff(reg,site,meta):
    pending=reg['batch']
    n=pending['attempt']
    seeds=pending['seeds']
    rev=meta['revision']
    prep=accept(reg,spec('prepare',n,site,rev))
    if seeds:
        work=accept(reg,spec('worker',n,site,rev,seeds,'afterok:'+prep['id'],pending['minutes']))
        dep='afterany:'+work['id']
    else:
        dep='afterany:'+prep['id']
    accept(reg,spec('finish',n,site,rev,dependency=dep))
    if not pending.get('checked'):
        live={}
        for j in reg['jobs']:
            if j['attempt']==n and j['stage']!='pilot':
                snap=call(['scontrol','-o','show','job',j['id']])
                check_held(j,snap)
                live[j['id']]=snap
        write(ROOT/f'dependencies-{n}.json',live)
        pending['checked']=now()
        write(ROOT/'jobs.json',reg)
    if not pending.get('released'):
        state=call(['scontrol','-o','show','job',prep['id']])
        if 'JobHeldUser' in state or 'Priority=0 ' in state:
            call(['scontrol','release',prep['id']])
        elif not pending.get('checked'):
            raise RuntimeError('Release status unknown')
        pending['released']=now()
        write(ROOT/'jobs.json',reg)
    print('Verified and released',json.dumps(pending))


def live(reg):
    ids=[j['id'] for j in reg['jobs']]
    if not ids or len(set(ids))!=len(ids):
        raise ValueError('Empty or duplicate jobs')
    q,a,errors=query(ids)
    if errors:
        raise RuntimeError(str(errors))
    views=[]
    for job in reg['jobs']:
        records=[r for r in q+a if r['id']==job['id']]
        if not records or any(r['name']!=job['name'] for r in records):
            raise RuntimeError('Missing job in queue/accounting or name mismatch '+job['id'])
        reasons=sorted({r['reason'] for r in records if r['state']=='PENDING' and r in q})
        if {'JobHeldUser','DependencyNeverSatisfied','JobHeldAdmin'} & set(reasons):
            raise RuntimeError('Blocked job '+job['id']+str(reasons))
        view={k:job[k] for k in ('stage','id','array','dependency','minutes','attempt')}
        view.update(states=sorted({r['state'] for r in records}),reasons=reasons)
        views.append(view)
    print(json.dumps(views,indent=2))
    write(ROOT/'verified.json',dict(at=now(),jobs=views))
    return q,a


def setup(meta):
    import torch,numpy
    from . import pipeline,engine,analysis
    from .protocol import plan
    if (torch.__version__!='2.2.2+cu121' or torch.version.cuda!='12.1' or
            numpy.__version__!='1.26.4' or sys.version_info[:2]!=(3,11) or read(ROOT/'manifest.json')!=plan()):
        raise RuntimeError('Runtime or plan changed')
    env=dict(python=sys.executable,version=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
             numpy=numpy.__version__,revision=meta['revision'],activation=sha(ROOT/'activate.sh'))
    print(env)
    write(ROOT/'environment.json',env,True)


def main():
    import fcntl
    action=sys.argv[1]
    meta=verify()
    site=read(ROOT/'site.json')
    if action=='environment':
        return setup(meta)
    if sha(ROOT/'activate.sh')!=read(ROOT/'environment.json')['activation']:
        raise ValueError('Changed activation')
    with (ROOT/'submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        path=ROOT/'jobs.json'
        reg=read(path) if path.exists() else dict(run_id=RUN,revision=meta['revision'],jobs=[])
        if reg['revision']!=meta['revision'] or reg['run_id']!=RUN:
            raise ValueError('Wrong run')
        if action=='pilot':
            return accept(reg,spec('pilot',0,site,meta['revision']))
        if action=='verify':
            return live(reg)
        if action not in ('submit','recover'):
            raise ValueError(action)
        prior=reg.get('batch')
        if prior and not prior.get('released'):
            return handoff(reg,site,meta)
        if prior and action=='submit':
            return live(reg)
        if (ROOT/'complete.json').exists():
            print('Already complete. No additional training submitted.')
            return
        q,a=live(reg)
        if q or any(r['state'] in {'PENDING','RUNNING','CONFIGURING','COMPLETING'} for r in a):
            raise RuntimeError('A previous allocation is still active')
        if not set(j['id'] for j in reg['jobs'])<={r['id'] for r in a}:
            raise RuntimeError('Wait for accounting')
        pilot=read(ROOT/'pilot/accepted.json')
        if (pilot['revision']!=meta['revision'] or not any(j['id']==pilot['job'] and j['stage']=='pilot'
                for j in reg['jobs']) or not any(r['id']==pilot['job'] and r['state']=='COMPLETED' for r in a)):
            raise RuntimeError('GPU pilot not validated')
        rc=budget(site,pilot)
        write(ROOT/'budget.json',rc,True)
        gaps=missing(ROOT,meta['revision'])
        seeds=sorted({s for s,m in gaps})
        if prior is None and len(gaps)!=400:
            raise RuntimeError('Unexpected existing results before first submission')
        attempt=prior['attempt']+1 if prior else 1
        minutes=min(site['gpu_max_minutes'],rc['minutes']*(2 if prior else 1))
        reg['batch']=dict(seeds=seeds,keys=len(gaps),attempt=attempt,minutes=minutes)
        write(path,reg)
        handoff(reg,site,meta)


if __name__=='__main__':
    main()
