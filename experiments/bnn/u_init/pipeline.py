"""Scheduled training and sealed CPU-only replay. No selections use B."""
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

from . import CPU,design as d,selection,scoring
import math
from .protocol import (RUN,ROOT,FILES,LIMITS,read,write,ident,now,sha,encode,verify,folder,
                       data_dir,valid,plans,pilots)
from ..multistart550.pipeline import save

MOD='experiments.bnn.u_init.pipeline'


def scores(root,seed):
    return root/'scores'/str(seed)


def prepare(root,cohort):
    """CPU only. Make a primary training graph once per dataset, after required decisions."""
    from ..multistart550.datasets import generate_group,seed_map
    if cohort=='confirm':
        lock=read(root/'decisions/frozen.json')
        if not lock['confirmation'] or lock!=read(root/'plans/confirm.json')['decisions']:
            raise ValueError('No development lock')
    seeds={'pilot':(d.PILOT,), 'confirm':d.CONFIRM, 'dev':d.DEV}[cohort]
    names=(d.OSC,) if cohort=='dev' else (d.OSC,d.HIGH)
    cal=read(ROOT/'calibration.json')
    records={}
    for s in seeds:
        group=generate_group(s,cal)
        for name in names:
            raw=group[name]
            dest=data_dir(root,dict(scenario=name,data_seed=s))
            score_hash=''
            if name==d.OSC:
                start=time.perf_counter()
                info=scoring.estimate(raw['x'],raw['y'],s,scores(root,s))
                score_hash=ident(info)
                timing=scores(root,s)/'timing.json'
                if not timing.exists():
                    write(timing,dict(seconds=time.perf_counter()-start,at=now(),score_hash=score_hash),True)
                print('Training scores',s,score_hash,time.perf_counter()-start,flush=True)
            # Exactly the same archive members, order and fingerprints as multistart550.
            parts={'fit':{k:raw[k] for k in ('x','y','xa','ya','xb')},
                   'validation':dict(a=raw['ya'],train_mean=raw['y'].mean(dtype=np.float64)),
                   'truth':dict(b=raw['b']),'split':{k:raw[k] for k in ('train_idx','test_idx')}}
            saved=read(dest/'data.json') if (dest/'data.json').exists() else {}
            files={}
            for part,arrays in parts.items():
                path=dest/(part+'.npz')
                if not path.exists() or sha(path)!=saved.get('files',{}).get(path.name):
                    save(path,**arrays)
                files[path.name]=sha(path)
            record=dict(data_hash=ident(files),split_hash=files['split.npz'],files=files,
                        streams=seed_map(s),scenario=name,data_seed=s,cohort=cohort,score_hash=score_hash)
            write(dest/'data.json',record,True)
            records[dest.name]=record
        del group
    if (len({x['data_hash'] for x in records.values()})!=len(seeds)*len(names)
        or len({x['split_hash'] for x in records.values()})!=len(seeds)):
        raise ValueError('Duplicate data or broken paired split')
    write(root/'datasets'/(cohort+'.json'),records,True)
    print('Verified',cohort,len(records),'datasets',flush=True)


def data_ref(root,t,deep=False):
    dest=data_dir(root,t)
    ref=read(dest/'data.json')
    if (ref!=read(root/'datasets'/(t['cohort']+'.json'))[dest.name] or
        ref['scenario']!=t['scenario'] or ref['data_seed']!=t['data_seed'] or
        ident(ref['files'])!=ref['data_hash']):
        raise ValueError('Dataset mapping changed')
    if deep and any(sha(dest/name)!=digest for name,digest in ref['files'].items()):
        raise ValueError('Dataset checksum mismatch '+dest.name)
    if t['scenario']==d.OSC and ident(scoring.verify(scores(root,t['data_seed']),t['data_seed'],deep))!=ref['score_hash']:
        raise ValueError('Training scores changed')
    return ref


def fit_one(root,t,stage,meta,pilot=False):
    import torch
    from . import engine
    import fcntl
    if 'SLURM_JOB_ID' not in os.environ or (not CPU and not torch.cuda.is_available()):
        raise RuntimeError('Missing Slurm allocation or requested training device')
    if CPU:
        site=read(ROOT/'site.json')
        if (os.getenv('SLURM_JOB_PARTITION')!=site['cpu_partition']
                or int(os.environ['SLURM_CPUS_PER_TASK'])!=site['worker_cpus']
                or os.getenv('MKL_CBWR')!='AVX2' or os.getenv('ATEN_CPU_CAPABILITY')!='avx2'):
            raise ValueError('Incorrect CPU training environment')
    start=time.perf_counter()
    rev=meta['revision']
    path=folder(root,t)
    job=os.environ['SLURM_JOB_ID']
    (root/'locks').mkdir(exist_ok=True,parents=True)
    with (root/'locks'/d.key(t)).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if valid(root,t,rev):
            return
        if (path/'done.json').exists():
            path.rename(path.with_name(path.name+'.corrupt-'+job))
        path.mkdir(parents=True,exist_ok=True)
        ds=data_ref(root,t)
        src=data_dir(root,t)/'fit.npz'
        if sha(src)!=ds['files']['fit.npz']:
            raise ValueError('Training inputs changed')
        with np.load(src,allow_pickle=False) as z:
            data={k:torch.from_numpy(z[k]) for k in ('x','y','xa','ya','xb')}
        cfg=t['config']
        graph=scoring.load(scores(root,t['data_seed'])) if cfg['p']==200 else None
        info=dict(task=t,revision=rev,score_hash=ds['score_hash'],job_id=job,stage=stage,host=os.uname().nodename,
                  array=os.getenv('SLURM_ARRAY_JOB_ID'),array_task=os.getenv('SLURM_ARRAY_TASK_ID'),
                  data_hash=ds['data_hash'],split_hash=ds['split_hash'])
        attempt=path/('attempt-'+job+'.json')
        old=list(path.glob('attempt-*.json'))
        def beat(msg):
            state={**info,**msg,'updated':now()}
            write(path/'progress.json',state)
            write(attempt,state)
        beat(dict(step=0,elapsed_s=0.,peak_gpu_mb=0.))
        result,arrays=engine.fit(cfg,t['run_seed'],data,beat,graph,pilot)
        checks=result.pop('diagnostics')
        audit=result.pop('audit')
        if not result['numeric_failure']:
            if (result['steps']!=t['endpoint'] or [q['step'] for q in checks]!=engine.checkpoints(cfg,t['endpoint'],pilot)
                or any(np.shape(arrays[k])!=(1000,) for k in ('pred_a','pred_b'))
                or arrays['gates'].dtype!=np.bool_ or arrays['gates'].shape!=(500,cfg['p']+sum(cfg['hidden']))
                or arrays['amplitudes'].shape!=(500,cfg['p'])):
                raise ValueError('Incomplete readout')
        for role in ('a','b'):
            save(path/(role+'.npz'),pred=arrays.get('pred_'+role,np.array([])))
        g=arrays.get('gates')
        save(path/'events.npz',**({} if g is None else dict(bits=np.packbits(g,axis=1),pip=g.mean(0),
                                                            amplitudes=arrays['amplitudes'])))
        write(path/'audit.json',audit)
        save(path/'probe.npz',**{k:v for k,v in arrays.items() if k.startswith('probe_')})
        tmp=path/'diagnostics.tmp'
        tmp.write_bytes(gzip.compress(encode(checks),compresslevel=3,mtime=0))
        tmp.replace(path/'diagnostics.json.gz')
        partial=sum(float(read(x).get('elapsed_s',0)) for x in old if x!=attempt)
        wall=time.perf_counter()-start
        record={**result,**info,'finished':now(),'wall_s':wall,'prior_attempts':len(old),
                'attempt_s':wall+partial,'prior_heartbeat_s':partial,
                'files':{k:sha(path/k) for k in FILES}}
        write(path/'done.json',record)
        print('Sealed',d.key(t),record['steps'],record['numeric_failure'],wall,flush=True)


def validation(root,t):
    """Whitelist for selection. No gate events, support, B outcomes or timing."""
    dst=folder(root,t)
    r=read(dst/'done.json')
    a=dict(t,steps=r['steps'],numeric_failure=r['numeric_failure'],mse_a=None,q_a=None,
           a_r2=None,a_sd=None)
    if r['numeric_failure'] or r['steps']!=t['endpoint']:
        return a
    with np.load(data_dir(root,t)/'validation.npz',allow_pickle=False) as z:
        y=z['a'].astype(np.float64)
        center=float(z['train_mean'])
    with np.load(dst/'a.npz',allow_pickle=False) as z:
        p=z['pred'].astype(np.float64)
    if p.shape!=y.shape or not np.isfinite(p).all():
        return a
    sse=float(np.square(y-p).sum())
    def score(c):
        v=float(np.square(y-c).sum())
        return 1-sse/v if v>0 else None
    a.update(mse_a=sse/len(y),q_a=score(center),a_r2=score(y.mean()),a_sd=float(p.std()))
    return a


def evaluate(root,a,stage,meta):
    if not (root/'decisions'/'locked.json').is_file() or not (root/'decisions'/'selection.csv.gz').is_file():
        raise ValueError('B evaluation before selection')
    dest=folder(root,a)
    result=read(dest/'done.json')
    if result['stage']!=stage or result['revision']!=meta['revision']:
        raise ValueError('Stage or revision mismatch')
    cfg=a['config']
    with np.load(data_dir(root,a)/'truth.npz',allow_pickle=False) as z:
        b=z['b']
    with np.load(data_dir(root,a)/'fit.npz',allow_pickle=False) as z:
        x=z['xb'][:,4:10].astype(np.float64)
    cal=read(ROOT/'calibration.json')['scenarios'][a['scenario']]
    components=cal['scale']*np.sin(cal['omega']*(x[:,::2]+x[:,1::2]))
    with np.load(dest/'b.npz',allow_pickle=False) as z:
        pred=z['pred']
    with np.load(dest/'events.npz',allow_pickle=False) as z:
        g=amp=None
        if 'bits' in z:
            amp=z['amplitudes']
            g=np.unpackbits(z['bits'],axis=1,count=cfg['p']+sum(cfg['hidden'])).astype(bool)
            if g.shape!=(500,cfg['p']+sum(cfg['hidden'])) or amp.shape!=(500,cfg['p']) or not np.array_equal(g.mean(0),z['pip']):
                raise ValueError('Unaligned event archive')
    checks=json.loads(gzip.decompress((dest/'diagnostics.json.gz').read_bytes()))
    with np.load(dest/'probe.npz',allow_pickle=False) as z:
        probes={k:z[k] for k in z.files}
    if (any(len(v)!=len(checks) for v in probes.values()) or not len(checks)
            or probes['probe_gates'].shape!=(len(checks),64,cfg['p']+sum(cfg['hidden']))
            or probes['probe_amplitudes'].shape!=(len(checks),64,cfg['p'])):
        raise ValueError('Probe archive mismatch')
    return {**result,**a,'b':b,'pred_b':pred if pred.size else None,'gates':g,'amplitudes':amp,
            'components':components,'diagnostics':checks,'run_id':RUN,'audit':read(dest/'audit.json'),**probes}


def verify_stage(root,stage,plan,rev,deep=True):
    ts=plan['tasks']
    if len({d.key(t) for t in ts})!=len(ts) or len(ts)!=(len(pilots()) if stage=='pilot' else LIMITS[stage]):
        raise ValueError('Stage keys or count '+stage)
    for t in {data_dir(root,t):t for t in ts}.values():
        data_ref(root,t,deep)
    gaps=[i for i,t in enumerate(ts) if not valid(root,t,rev)]
    if not gaps and stage!='pilot':
        prior=[t for k,v in plans(root).items() if d.STAGES.index(k)<d.STAGES.index(stage) for t in v['tasks']]
        check_pairing(root,prior+ts)
    if gaps:
        write(root/'gaps'/f'{stage}.json',dict(at=now(),stage=stage,indices=gaps,
              keys=[d.key(ts[i]) for i in gaps]))
        raise ValueError(f'{stage}: {len(gaps)} missing or corrupted endpoint(s)')
    rows=[validation(root,t) for t in ts]
    record=dict(stage=stage,revision=rev,plan=ident(plan),rows=ident(rows),n=len(ts),
                numeric=sum(bool(r['numeric_failure']) for r in rows))
    write(root/'seals'/f'{stage}.json',record,True)
    return rows


def check_pairing(root,ts):
    """Recheck template, first-layer-only invariants, direction slots and shared prefixes."""
    checks={}
    def same(key,value):
        if checks.setdefault(key,value)!=value:
            raise ValueError('Unpaired starts '+str(key))
    for t in ts:
        c=t['config']
        loc=folder(root,t)
        audit=read(loc/'audit.json')
        r=read(loc/'done.json')
        if CPU and (r.get('device')!='cpu' or r['cpu_threads']!=read(ROOT/'site.json')['worker_cpus']
                    or r['mkl_cbwr']!='AVX2' or not r['deterministic']):
            raise ValueError('Inconsistent CPU environment')
        if (r['task']!=t or not audit['identity'] or not math.isclose(audit['baseline_kl'],audit['initial_kl'],
                abs_tol=1e-6,rel_tol=1e-10) or (c['u']=='U0' and audit['template_sha256']!=audit['init_sha256'])):
            raise ValueError('Initial KL, flow or reference mismatch')
        pair=(c['base_id'],t['run_seed'])
        same((pair,'base'),tuple(audit[x] for x in ('template_sha256','untouched_sha256','buffers_sha256')))
        same((pair,'streams'),ident(r['streams']))
        if c['p']!=200:
            if audit['initialization']:
                raise ValueError('High-dimensional start was modified')
            continue
        info=audit['initialization']
        same((pair,'pairing'),ident([info[k] for k in ('rows','signs','edges','weights','shuffled','random')]))
        same((pair,c['u'],'init'),audit['init_sha256'])
        if (info['alpha']!=c['alpha'] or info['u']!=c['u'] or info['row_error']>1e-6 or
                (c['alpha']>0 and info['energy_error']>1e-6) or (not c['alpha'] and
                (info['gram_error']>1e-10 or info['sv_error']>1e-10 or sorted(info['permutation'])!=list(range(200))))):
            raise ValueError('U initialization mismatch')
        if c['u'] in ('U5','U7') and info['applied_edges']!=info['shuffled']:
            raise ValueError('Mismatched negative control')
        boundary=6 if t['cohort']=='pilot' else 575
        if r['steps']>=boundary:
            if not r['prefix_sha'] or r['prefix_sha']!=r['prefix_hashes'][str(boundary)]:
                raise ValueError('Missing prefix fingerprint')
            state=r['prefix_sha']
        else:
            state=(r['steps'],r['numeric_failure'])
        same((pair,c['u'],'prefix'),state)


def lock_choices(root,rows,pilot=False):
    dest=root/'decisions'
    choices=list(selection.choose(rows))
    if not pilot:
        if (len(choices)!=163775 or sum(t['cohort']=='confirm' for t in choices)!=163680 or
            sum(t['cohort']=='confirm' and t['mask']==1023 for t in choices)!=160):
            raise ValueError('Choice budget')
    import io
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(choices[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(choices)
    packed=gzip.compress(buf.getvalue().encode(),compresslevel=5,mtime=0)
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/'selection.csv.gz'
    with tempfile.NamedTemporaryFile(dir=dest,delete=False) as f:
        f.write(packed)
    tmp=Path(f.name)
    try:
        os.link(tmp,path)
    except FileExistsError:
        if sha(tmp)!=sha(path):
            raise ValueError('A selection changed')
    finally:
        tmp.unlink(missing_ok=True)
    write(dest/'locked.json',dict(n=len(choices),sha256=sha(path)),True)
    return choices


def render(root,meta,out,pilot=False):
    from . import analysis
    if pilot:
        registered={'pilot':dict(stage='pilot',tasks=pilots(),configs=[t['config'] for t in pilots()],
                     counts=dict(unique=len(pilots()),reused=0,logical=len(pilots())),decisions={})}
        check_pairing(root,pilots())
    else:
        registered=plans(root)
        if list(registered)!=list(d.STAGES):
            raise ValueError('Unfinished study')
    rows=[]
    stages={}
    for stage,plan in registered.items():
        if not pilot and ident(selection.plan(stage,rows))!=ident(plan):
            raise ValueError('Development replay '+stage)
        rows.extend(verify_stage(root,stage,plan,meta['revision']))
        stages.update({d.key(t):stage for t in plan['tasks']})
    decisions={} if pilot else registered['final']['decisions']
    if not pilot and (len(rows)!=2075 or len(stages)!=2075 or decisions!=read(root/'decisions/frozen.json')):
        raise ValueError('Stage count, uniqueness or lock')
    choices=lock_choices(root,rows,pilot)
    shutil.copyfile(root/'decisions/selection.csv.gz',out/'selection.csv.gz')
    write(out/'configurations.json',{k:dict(configs=p['configs'],counts=p['counts']) for k,p in registered.items()})
    write(out/'decisions.json',decisions)
    # First access to true support and held-out outcomes is below the development and A locks.
    items=sorted({(t['cohort'],t['data_seed'],scores(root,t['data_seed'])) for t in rows if t['scenario']==d.OSC})
    summary=scoring.summarize(items,out)
    enriched=(evaluate(root,r,stages[d.key(r)],meta) for r in rows)
    result=analysis.summarize(enriched,choices,registered,out,summary)
    if result['runs']!=len(rows) or (not pilot and (result['groups']!=255 or result['subsets']!=163680)):
        raise ValueError('Summary denominators')
    if not pilot:
        cpu=sum(read(path/'timing.json')['seconds'] for _,_,path in items)
        with (out/'report.md').open('a',encoding='utf8',newline='\n') as f:
            f.write(f"\n## 来源与复算\n\n批次 {RUN}，基于 main@{meta['head']} 和冻结源码 {meta['revision']}。"
                    f"本地测试 {meta['tests']} 项通过。CPU 为 15 份训练数据估计候选关系共用时 {cpu:.1f} 秒。"
                    "独立运行各调度，共同前缀用第 575 步模型、Adam 与随机流指纹核对。"
                    "配置、开发选择与全部 A 决定分别见 [配置](configurations.json)、[开发选择](decisions.json)"
                    "和 [A 锁定表](selection.csv.gz)。子集掩码的第 r 位对应启动 r。"
                    "在 MSI 已获分配的 CPU 节点运行以下命令，可从完整档案复算并逐文件核对，无需重训。\n\n"
                    f"~~~bash\ncd ~/NFlow/msi_bnn/{RUN}/src\nsource ../activate.sh\n"
                    f"python -B -m {MOD} recompute\n~~~\n")
    return {p.name:sha(p) for p in sorted(out.iterdir())}


def finish(root,meta,recompute=False):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path=Path(tmp)
        hashes=render(root,meta,path)
        target=root/'compact'
        if recompute or (root/'complete.json').exists():
            if (read(root/'complete.json')['files']!=hashes or
                any(sha(target/k)!=v for k,v in hashes.items())):
                raise ValueError('Independent reconstruction mismatch')
            print('Verified',len(hashes),'files')
            return
        with tempfile.TemporaryDirectory(dir=root) as replay:
            subprocess.run([sys.executable,'-Bu','-m',MOD,'replay',replay],check=True)
            rebuilt={p.name:sha(p) for p in Path(replay).iterdir()}
            if hashes!=rebuilt:
                raise ValueError('Independent reconstruction mismatch '+str(
                    [k for k in hashes if hashes[k]!=rebuilt.get(k)]))
        target.mkdir(exist_ok=True)
        for name in hashes:
            (path/name).replace(target/name)
        summary=read(target/'summary.json')
        rec=dict(run_id=RUN,revision=meta['revision'],files=hashes,recomputed=True,finished=now(),
                 selection_sha=sha(root/'decisions/selection.csv.gz'),frozen_sha=sha(root/'decisions/frozen.json'),
                 fits=summary['runs'],groups=summary['groups'],subsets=summary['subsets'])
        write(root/'complete.json',rec,True)
        print('Recomputed',rec['fits'],'endpoints',rec['groups'],'choices')
        print((target/'memory.md').read_text(encoding='utf8'))


def cpu_trials(site):
    """Partition one allocation across disjoint four-core preflight workers."""
    from concurrent.futures import ThreadPoolExecutor
    slots,threads=site['pilot_slots'],site['worker_cpus']
    affinity=sorted(os.sched_getaffinity(0))
    if slots*threads>min(len(affinity),int(os.environ['SLURM_CPUS_PER_TASK'])):
        raise RuntimeError('Insufficient cores for parallel CPU preflight')
    env=dict(os.environ,SLURM_CPUS_PER_TASK=str(threads),OMP_NUM_THREADS=str(threads),
             MKL_NUM_THREADS=str(threads),NUMEXPR_NUM_THREADS=str(threads))
    def work(slot):
        cores=affinity[slot*threads:(slot+1)*threads]
        for i in range(slot,len(pilots()),slots):
            print('CPU preflight',i,'cores',cores,flush=True)
            subprocess.run(['taskset','-c',','.join(map(str,cores)),sys.executable,
                            '-Bu','-m',MOD,'trial',str(i)],env=env,check=True)
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(work,range(slots)))


def pilot_run(meta):
    root=ROOT/'pilot'
    prepare(root,'pilot')
    rows=[]
    maxbytes=0
    prior=time.perf_counter()
    site=read(ROOT/'site.json')
    if CPU:
        cpu_trials(site)
    for i,t in enumerate(pilots()):
        if not CPU:
            print('Preflight',i,t,flush=True)
            subprocess.run([sys.executable,'-Bu','-m',MOD,'trial',str(i)],check=True)
        if not valid(root,t,meta['revision']):
            raise ValueError('Pilot receipt invalid')
        path=folder(root,t)
        r=read(path/'done.json')
        q=json.loads(gzip.decompress((path/'diagnostics.json.gz').read_bytes()))
        if (r['numeric_failure'] or r['draws']!=500 or r['steps']!=12
            or not all(0<=c['grad_check_rel']<1.e-3 for c in q)
            or not any(c['probe_forced'] for c in q) or q[-1]['probe_forced']):
            raise ValueError('Switch, derivative or readout failed')
        for part in ('a','b'):
            with np.load(path/(part+'.npz'),allow_pickle=False) as z:
                if not np.isfinite(z['pred']).all():
                    raise ValueError('Nonfinite pilot')
        with np.load(path/'events.npz',allow_pickle=False) as z:
            gates=np.unpackbits(z['bits'],axis=1,count=len(z['pip'])).astype(bool)
        from ..depth_tuning.analysis import structure
        c=t['config']
        if not structure(gates,c['p'],c['hidden'])['structure_valid']:
            raise ValueError('Pilot event archive invalid')
        row={k:r[k] for k in ('gpu','train_s','diag_s','wall_s','score_s','peak_gpu_mb',
                              'peak_reserved_mb','train_block','checkpoint_bytes','steady_p90_s')}
        if c['schedule'] in ('H0','L0') and c['u']=='U0' and read(path/'audit.json')['previous_prefix']!=r['prefix_hashes']['6']:
            raise ValueError('Full reference mismatch')
        if CPU:
            row.update({k:r[k] for k in ('device','cpu_model','cpu_threads','peak_rss_mb','mkl_cbwr')})
        row.update(u=c['u'],schedule=c['schedule'],p=c['p'],hidden=c['hidden'],made=c['made'],probes=len(q),
                   max_grad_error=max(c['grad_check_rel'] for c in q))
        maxbytes=max(maxbytes,sum(f.stat().st_size for f in path.iterdir()))
        rows.append(row)
        print(row,flush=True)
    out=root/'compact'
    out.mkdir(exist_ok=True)
    render(root,meta,out,True)
    import torch
    receipt=dict(job=os.environ['SLURM_JOB_ID'],at=now(),revision=meta['revision'],rows=rows,
                 max_fit_bytes=maxbytes,total_mb=(site['worker_mem_gb']*1024 if CPU else
                 torch.cuda.get_device_properties(0).total_memory/2**20),
                 wall_s=time.perf_counter()-prior,ok=True)
    # Slurm submission from compute nodes is needed by the conditional controller.
    from .schedule import budget,spec
    budget(site,receipt)
    args=spec('advance','dev1',1,site,meta['revision'])['command']
    subprocess.run(['sbatch','--test-only',*args[2:]],check=True,timeout=90)
    write(root/'accepted.json',receipt,True)
    print('Accepted',receipt['job'],receipt['wall_s'],flush=True)


def main():
    meta=verify()
    action=sys.argv[1]
    if action=='pilot':
        pilot_run(meta)
    elif action=='trial':
        fit_one(ROOT/'pilot',pilots()[int(sys.argv[2])],'pilot',meta,True)
    elif action=='worker':
        s=sys.argv[2]
        p=read(ROOT/'plans'/(s+'.json'))
        if ident(p)!=sys.argv[3] or not read(ROOT/'pilot/accepted.json')['ok']:
            raise ValueError('Wrong stage plan')
        task=p['tasks'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
        fit_one(ROOT,task,s,meta)
    elif action=='replay':
        render(ROOT,meta,Path(sys.argv[2]))
    elif action=='recompute':
        finish(ROOT,meta,True)
    else:
        raise ValueError(action)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if 'SLURM_JOB_ID' in os.environ and sys.argv[1] not in ('recompute','replay'):
            write(ROOT/'errors'/(sys.argv[1]+'-'+os.environ['SLURM_JOB_ID']+'.json'),
                  dict(stage=sys.argv[1],job=os.environ['SLURM_JOB_ID'],array=os.getenv('SLURM_ARRAY_JOB_ID'),
                       task=os.getenv('SLURM_ARRAY_TASK_ID'),updated=now(),error=repr(exc)[:1200]))
        raise
