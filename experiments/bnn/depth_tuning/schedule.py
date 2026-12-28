"""MSI stage controller. Release only validated arrays. One process and one A100 per key."""
import math
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from collections import defaultdict

from ..finetune.status import call,query
from . import design as d
from .protocol import ROOT,RUN,read,write,now,sha,ident,verify,plans,valid,pilots,LIMITS


def band(cfg):
    if cfg['p']==4000:
        return 'transfer-max' if max(cfg['hidden'])>20 or cfg['made']>64 else 'transfer-base'
    if cfg['p']==1000:
        return 'high-max' if cfg['made']>64 else 'high-wide' if cfg['hidden'][0]>=40 else 'high-base'
    return 'osc-max' if cfg['made']>64 or max(cfg['hidden'])>40 else 'osc-base'


def budget(site,receipt):
    if not receipt['ok'] or len(receipt['rows'])!=len(pilots()):
        raise ValueError('Incomplete GPU preflight')
    cost={}
    cap=receipt['total_mb']
    for t,obs in zip(pilots(),receipt['rows'],strict=True):
        cfg=t['config']
        if (not 0<obs['peak_gpu_mb']<cap*.95 or 'A100' not in obs['gpu']
                or (obs['p'],obs['hidden'],obs['made'])!=(cfg['p'],cfg['hidden'],cfg['made'])
                or not 0<obs['steady_p90_s']<60 or not obs['checkpoint_bytes']>0):
            raise ValueError('Invalid or unsafe GPU preflight')
        k=band(cfg)
        unit=dict(step=obs['steady_p90_s'],probe=obs['diag_s']/obs['probes'],
                  overhead=15+obs['score_s'],peak=obs['peak_gpu_mb'])
        cost[k]={x:max(v,cost.get(k,{}).get(x,0.)) for x,v in unit.items()}
    # Enforce a monotone time floor over larger envelopes.
    for group in [('osc-base','osc-max'),('high-base','high-wide','high-max'),('transfer-base','transfer-max')]:
        for lower,upper in zip(group,group[1:]):
            for x,v in cost[lower].items():
                cost[upper][x]=max(v,cost[upper][x])
    # Bounds include replaying prefixes. s2a <=270 high +330 oscillatory,
    # s2b <=180 high +30 oscillatory, 4 possible confirm branches plus 6 fixed rows.
    s1=sum(estimate(cost,band(c),2000) for c in d.s1())*15
    dev=(270*estimate(cost,'high-wide',2000)+330*estimate(cost,'osc-max',2000)
        +180*estimate(cost,'high-max',2000)+30*estimate(cost,'osc-max',2000))
    extra=sum(30*(estimate(cost,k,4000)+estimate(cost,k,8000))+
              350*estimate(cost,k,2000)+100*estimate(cost,k,8000) for k in ('high-max','osc-max'))
    transfer=20*(estimate(cost,'transfer-base',300)+estimate(cost,'transfer-max',2000))
    gb=math.ceil(6+3685*receipt['max_fit_bytes']*12/1e9)
    if (min(site['available_gb'],site['group_gb'])<gb or site['available_files']<85000 or
        site['max_submitted']<1820 or site['max_array']<1815):
        raise RuntimeError('Insufficient storage, array size or job limit')
    return dict(cost=cost,reserve_gb=gb,reserve_files=85000,s1_gpu_hours=s1/3600,
                max_plan_gpu_hours=(s1+dev+extra+transfer)/3600,
                largest_checkpoint_bytes=max(r['checkpoint_bytes'] for r in receipt['rows']),
                upper_complete=3345,probes=20,extension_trajectories=260)


def estimate(cost,k,end):
    row=cost[k]
    return row['overhead']+row['step']*end+row['probe']*(23+3*(end>=4000)+3*(end>=8000))


def ranges(indices):
    runs=[]
    for i in sorted(indices):
        if runs and runs[-1][1]+1==i:
            runs[-1][1]=i
        else:
            runs.append([i,i])
    return ','.join(str(a) if a==b else f'{a}-{b}' for a,b in runs)


def spec(role,stage,attempt,site,revision,dep='',indices=(),band_id='',minutes=None,plan_sha=''):
    gpu=role in ('worker','pilot')
    kind='gpu' if gpu else 'cpu'
    array=''
    if role=='worker':
        if not indices or min(indices)<0 or max(indices)>=LIMITS[stage] or len(set(indices))!=len(indices):
            raise ValueError('Array bounds')
        array=ranges(indices)+'%'+str(min(len(indices),site['concurrency']))
    label=f'{role}-{stage}-{attempt}'+('-'+band_id if band_id else '')
    name='nfd'+revision[:7]+'-'+label
    log=str(ROOT/'logs'/(label+('-%A_%a' if array else '-%j')+'.log'))
    minutes=minutes or (60 if role in ('prepare','advance') else site['pilot_minutes' if gpu else 'cpu_minutes'])
    args=['sbatch','--parsable','--job-name='+name,'--nodes=1','--ntasks=1','--no-requeue',
          '--account='+site['account'],'--partition='+site[kind+'_partition'],
          '--chdir='+str(ROOT/'src'),'--output='+log,'--error='+log,'--time='+str(minutes),
          '--mem='+str(20 if role in ('prepare','advance') else site[kind+'_mem_gb'])+'G','--cpus-per-task='+str(site[kind+'_cpus'])]
    if gpu:
        args+=['--gres=gpu:'+site['gpu_type']+':1','--tmp=4G']
    if array:
        args.append('--array='+array)
    if dep:
        args+=['--dependency='+dep,'--kill-on-invalid-dep=yes']
    elif role=='prepare':
        args.append('--hold')
    args += [str(ROOT/'src/experiments/bnn/depth_tuning/job.sh'),str(ROOT),role,stage,plan_sha or '-']
    return dict(name=name,role=role,stage=stage,attempt=attempt,dependency=dep,array=array,
                band=band_id,indices=list(indices),minutes=minutes,command=args,
                partition=site[kind+'_partition'],account=site['account'],log=log)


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
    print(job['role'],job['stage'],jid,job['array'],job['minutes'],job['dependency'],flush=True)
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
        view={k:job[k] for k in ('role','stage','id','array','dependency','minutes','attempt')}
        view.update(states=sorted({r['state'] for r in records}),reasons=reasons)
        views.append(view)
    print(json.dumps(views,indent=2))
    write(ROOT/'verified.json',dict(at=now(),jobs=views))
    return q,a



def setup(meta):
    import torch,numpy,scipy
    from . import pipeline,engine,analysis,report,status
    from .protocol import source_plan
    if (torch.__version__!='2.2.2+cu121' or torch.version.cuda!='12.1' or
            numpy.__version__!='1.26.4' or sys.version_info[:2]!=(3,11) or
            ident(read(ROOT/'manifest.json'))!=ident(source_plan())):
        raise RuntimeError('Runtime or plan changed')
    env=dict(python=sys.executable,version=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
             numpy=numpy.__version__,scipy=scipy.__version__,revision=meta['revision'],activation=sha(ROOT/'activate.sh'))
    print(env)
    write(ROOT/'environment.json',env,True)
    monitor=ROOT/'monitor'
    monitor.chmod(0o700)
    shortcut=ROOT.parents[1]/'depth-status'
    if not os.path.lexists(shortcut):
        shortcut.symlink_to(monitor)
    print('Monitor',shortcut if shortcut.resolve()==monitor else monitor)


def partitions(plan,indices):
    workers=defaultdict(list)
    for i in indices:
        t=plan['tasks'][i]
        workers[band(t['config']),t['endpoint']].append(i)
    return workers


def launch(reg,site,plan,indices,parent):
    stage=plan['stage']
    n=reg['batch']['attempt']
    rev=reg['revision']
    digest=ident(plan)
    cost=read(ROOT/'budget.json')['cost']
    jobs=[]
    for (k,end),group in sorted(partitions(plan,indices).items()):
        minutes=max(10,math.ceil(5+estimate(cost,k,end)*(2.5 if n==1 else 4)/60))
        minutes=min(site['gpu_max_minutes'],minutes)
        jobs.append(accept(reg,spec('worker',stage,n,site,rev,'afterok:'+parent,group,
                                    k+'-'+str(end),minutes,digest)))
    if sorted(x for j in jobs for x in j['indices'])!=sorted(set(indices)):
        raise ValueError('Incorrect allocation')
    dep='afterany:'+':'.join(j['id'] for j in jobs) if jobs else 'afterok:'+parent
    jobs.append(accept(reg,spec('finish' if stage=='final' else 'advance',stage,n,site,rev,dep,
                                plan_sha=digest)))
    if reg['batch']['stage']==stage:
        jobs+=[next(j for j in reg['jobs'] if j['id']==parent)]
    snapshots={}
    for j in jobs:
        snap=call(['scontrol','-o','show','job',j['id']])
        check_held(j,snap)
        snapshots[j['id']]=snap
    write(ROOT/f'dependencies-{n}-{stage}.json',snapshots)
    reg['checked'][stage]=dict(plan=digest,attempt=n,at=now(),keys=len(indices),ids=list(snapshots))
    write(ROOT/'jobs.json',reg)


def handoff(reg,site):
    batch=reg['batch']
    stage=batch['stage']
    plan=read(ROOT/'plans'/(stage+'.json'))
    prep=accept(reg,spec('prepare',stage,batch['attempt'],site,reg['revision'],plan_sha=ident(plan)))
    if not batch.get('checked'):
        launch(reg,site,plan,batch['indices'],prep['id'])
        batch['checked']=now()
        write(ROOT/'jobs.json',reg)
    if not batch.get('released'):
        state=call(['scontrol','-o','show','job',prep['id']])
        if 'JobHeldUser' in state or 'Priority=0 ' in state:
            call(['scontrol','release',prep['id']])
        batch['released']=now()
        write(ROOT/'jobs.json',reg)
    print('Released',stage,batch['keys'],'endpoints',batch['released'])


def missing(root,plan,rev):
    return [i for i,t in enumerate(plan['tasks']) if not valid(root,t,rev)]


def prep_data(plan):
    from .pipeline import prepare
    if plan['stage']=='confirm':
        write(ROOT/'decisions/frozen.json',plan['frozen'],True)
    for cohort in sorted({t['cohort'] for t in plan['tasks']}):
        prepare(ROOT,cohort)


def advance(reg,site,stage,plan,parent):
    from . import pipeline,selection
    rev=reg['revision']
    rows=[]
    for s in d.STAGES:
        if s==stage:
            break
        seal=read(ROOT/'seals'/(s+'.json'))
        data=read(ROOT/'rows'/(s+'.json'))
        if (seal['revision']!=rev or seal['rows']!=ident(data) or
                seal['plan']!=ident(read(ROOT/'plans'/(s+'.json')))):
            raise ValueError('Predecessor changed '+s)
        rows.extend(data)
    while True:
        if ident(selection.plan(stage,rows))!=ident(plan):
            raise ValueError('Invalid stage '+stage)
        current=pipeline.verify_stage(ROOT,stage,plan,rev)
        write(ROOT/'rows'/(stage+'.json'),current,True)
        rows.extend(current)
        print('Verified',stage,len(current),flush=True)
        stage=d.STAGES[d.STAGES.index(stage)+1]
        plan=selection.plan(stage,rows)
        if plan['counts']['unique']>LIMITS[stage]:
            raise ValueError('Budget exceeded')
        write(ROOT/'plans'/(stage+'.json'),plan,True)
        print(stage,plan['counts'],flush=True)
        prep_data(plan)
        indices=missing(ROOT,plan,rev)
        if stage=='final' or indices:
            launch(reg,site,plan,indices,parent)
            return


def restart_point(root,revision):
    registered=plans(root)
    for stage,plan in registered.items():
        gaps=missing(root,plan,revision)
        if gaps or not (root/'seals'/(stage+'.json')).is_file() or not (root/'rows'/(stage+'.json')).is_file():
            return stage,gaps
    return next(reversed(registered)),[]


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
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=ROOT/'jobs.json'
        rev=meta['revision']
        reg=read(path) if path.exists() else dict(run_id=RUN,revision=rev,jobs=[],checked={})
        if reg['revision']!=rev or reg['run_id']!=RUN:
            raise ValueError('Wrong run')
        if action=='pilot':
            return accept(reg,spec('pilot','pilot',0,site,rev))
        if action=='verify':
            live(reg)
            return subprocess.run([str(ROOT/'monitor')],check=True)
        if action in ('prepare','advance','finish'):
            stage=sys.argv[2]
            plan=read(ROOT/'plans'/(stage+'.json'))
            jid=os.environ['SLURM_JOB_ID']
            if ident(plan)!=sys.argv[3] or not any(j['id']==jid and j['role']==action and
                   j['stage']==stage and j['attempt']==reg['batch']['attempt'] for j in reg['jobs']):
                raise ValueError('Unregistered CPU job')
            if action=='prepare':
                return prep_data(plan)
            if action=='advance':
                return advance(reg,site,stage,plan,jid)
            from .pipeline import finish
            return finish(ROOT,meta)
        if action not in ('submit','recover'):
            raise ValueError(action)
        prior=reg.get('batch')
        if prior and not prior.get('released'):
            return handoff(reg,site)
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
        if (pilot['revision']!=rev or not any(j['id']==pilot['job'] and j['stage']=='pilot'
                for j in reg['jobs']) or not any(r['id']==pilot['job'] and r['state']=='COMPLETED' for r in a)):
            raise RuntimeError('GPU pilot not validated')
        rc=budget(site,pilot)
        write(ROOT/'budget.json',rc,True)
        if prior is None:
            if action!='submit':
                raise RuntimeError('No study to recover')
            write(ROOT/'plans/s1.json',read(ROOT/'manifest.json')['s1'],True)
            reg['workflow']=list(d.STAGES)
        stage,gaps=restart_point(ROOT,rev)
        if prior is None and (stage!='s1' or len(gaps)!=1815):
            raise RuntimeError('Unexpected results before first submission')
        reg['batch']=dict(stage=stage,indices=gaps,keys=len(gaps),attempt=prior['attempt']+1 if prior else 1)
        write(path,reg)
        handoff(reg,site)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if os.getenv('SLURM_JOB_ID'):
            write(ROOT/'errors'/(sys.argv[1]+'-'+os.environ['SLURM_JOB_ID']+'.json'),
                  dict(stage=sys.argv[2],job=os.environ['SLURM_JOB_ID'],updated=now(),error=repr(exc)[:1200]))
        raise
