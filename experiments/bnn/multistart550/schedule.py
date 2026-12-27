"""MSI controller. Submit a held CPU preparation, four dimensionality arrays and its afterany report."""
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

from ..finetune.status import call, query
from .protocol import ROOT, RUN, DIMS, tasks, write, read, now, verify, missing, sha


def budget(site,pilot):
    if (not pilot['ok'] or 'A100' not in pilot['gpu'] or
        not 0<pilot['peak_mb']<.86*pilot['total_mb']):
        raise RuntimeError('GPU pilot lacks memory headroom')
    if [(r['p'],r['method']) for r in pilot['runs']]!=[(t['p'],t['method']) for t in tasks(True)]:
        raise ValueError('Incomplete preflight')
    reserve=max(10,math.ceil(4*(550*pilot['max_fit_bytes']+2.5e9)/1e9))
    if (min(site['available_gb'],site['group_gb'])<reserve or site['available_files']<20000
            or site['max_submitted']<552 or site['max_array']<550):
        raise RuntimeError('Insufficient site limits')
    limits={}
    for p in DIMS:
        runs=[r for r in pilot['runs'] if r['p']==p]
        if not all(math.isfinite(r['steady_p90_s']) and r['steady_p90_s']>0 for r in runs):
            raise ValueError('Invalid pilot timing')
        # One fit per task. Include full startup and extrapolate 4 to 14 diagnostic calls.
        forecast=max(60+2000*r['steady_p90_s']+4*r['diag_s']+r['score_s']+r['wall_s'] for r in runs)
        minutes=max(10,math.ceil(2.5*forecast/60))
        if minutes>site['gpu_max_minutes']:
            raise ValueError('Would exceed GPU wall clock')
        limits[str(p)]=dict(minutes=minutes,forecast_s=forecast,peak_mb=max(r['peak_gpu_mb'] for r in runs))
    return dict(by_p=limits,reserve_gb=reserve,reserve_files=20000,pilot=pilot,site=site)


def spec(stage,attempt,site,revision,indices=(),dependency='',minutes=None,p=0):
    gpu=stage in ('worker','pilot')
    role='gpu' if gpu else 'cpu'
    array=''
    if stage=='worker':
        allowed={i for i,t in enumerate(tasks()) if t['p']==p}
        if not indices or not set(indices)<=allowed or len(indices)!=len(set(indices)):
            raise ValueError('Unknown worker keys')
        span=(f'{min(indices)}-{max(indices)}' if len(indices)>1 and max(indices)-min(indices)+1==len(indices)
              else ','.join(map(str,sorted(indices))))
        # The partition also caps the entire account across the four arrays.
        array=span+'%'+str(min(site['concurrency'],len(indices)))
    label=stage+(str(p) if p else '')+'-'+str(attempt)
    name='ms5'+revision[:8]+'-'+label
    log=str(ROOT/'logs'/(label+('-%A_%a' if indices else '-%j')+'.log'))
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
    args += [str(ROOT/'src/experiments/bnn/multistart550/job.sh'),str(ROOT),stage,str(p)]
    return dict(name=name,stage=stage,attempt=attempt,dependency=dependency,array=array,p=p,
                indices=list(indices),minutes=minutes,command=args,partition=site[role+'_partition'],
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
        return {(kind,jid) for kind,ids in re.findall(r'(afterok|afterany):([0-9:]+)',s)
                for jid in ids.split(':') if jid}
    for k,v in [('JobName',job['name']),('Partition',job['partition']),('Account',job['account'])]:
        if k+'='+v not in controller:
            raise RuntimeError('Unrecognized '+k+' for '+job['id'])
    field=re.search(r'\bDependency=(\S+)',controller)
    if tokens(field.group(1) if field else '')!=tokens(job['dependency']):
        raise RuntimeError('Dependency mismatch for '+job['id'])
    if job['indices']:
        seen=set()
        for span in re.findall(r'\bArrayTaskId=([\d,\-]+)',controller):
            for part in span.split(','):
                a,_,b=part.partition('-')
                seen.update(range(int(a),int(b or a)+1))
        if seen!=set(job['indices']) or 'ArrayJobId='+job['id'] not in controller:
            raise RuntimeError('Wrong array coverage '+str(seen))


def handoff(reg,site,meta):
    pending=reg['batch']
    n=pending['attempt']
    indices=pending['indices']
    rev=meta['revision']
    prep=accept(reg,spec('prepare',n,site,rev))
    workers=[]
    for p in DIMS:
        group=[i for i,t in enumerate(tasks()) if i in indices and t['p']==p]
        if group:
            workers.append(accept(reg,spec('worker',n,site,rev,group,'afterok:'+prep['id'],
                                           pending['minutes'][str(p)],p)))
    dep='afterany:'+':'.join(j['id'] for j in workers or [prep])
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
    print('Verified and released',pending['keys'],'fit(s)',pending['released'])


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
    import torch,numpy,scipy
    from . import pipeline,engine,analysis,datasets
    from .protocol import plan
    if (torch.__version__!='2.2.2+cu121' or torch.version.cuda!='12.1' or
            numpy.__version__!='1.26.4' or sys.version_info[:2]!=(3,11) or read(ROOT/'manifest.json')!=plan()):
        raise RuntimeError('Runtime or plan changed')
    env=dict(python=sys.executable,version=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
             numpy=numpy.__version__,scipy=scipy.__version__,revision=meta['revision'],activation=sha(ROOT/'activate.sh'))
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
        if prior is None and len(gaps)!=550:
            raise RuntimeError('Unexpected existing results before first submission')
        attempt=prior['attempt']+1 if prior else 1
        minutes={p:min(site['gpu_max_minutes'],entry['minutes']*(2 if prior else 1)) for p,entry in rc['by_p'].items()}
        reg['batch']=dict(indices=gaps,keys=len(gaps),attempt=attempt,minutes=minutes)
        write(path,reg)
        handoff(reg,site,meta)


if __name__=='__main__':
    main()
