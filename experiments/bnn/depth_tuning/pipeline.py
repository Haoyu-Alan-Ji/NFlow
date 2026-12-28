"""Scheduled GPU workers and sealed CPU-only replay. No selections use B."""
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

from . import design as d
from .protocol import (RUN,ROOT,FILES,LIMITS,read,write,ident,now,sha,encode,verify,folder,
                       data_dir,valid,plans,pilots)
from ..multistart550.pipeline import save

MOD='experiments.bnn.depth_tuning.pipeline'


def prepare(root,cohort):
    """Only materialize confirmation and transfer inputs after the dev lock."""
    from ..multistart550.datasets import generate_group,seed_map
    if cohort in ('confirm','short','transfer'):
        lock=read(root/'decisions'/'frozen.json')
        if not lock or lock!=read(root/'plans/confirm.json')['frozen']:
            raise ValueError('No valid development lock')
    seeds=(d.PILOT,) if cohort=='pilot' else d.SEEDS[cohort]
    names=(d.HIGH,d.OSC,d.SCALE) if cohort=='pilot' else (
        (d.HIGH,d.OSC) if cohort in ('dev','confirm') else (d.SCALE,))
    cal=read(ROOT/'calibration.json')
    records={}
    for s in seeds:
        group=generate_group(s,cal)
        for name in names:
            raw=group[name]
            dest=data_dir(root,dict(scenario=name,data_seed=s))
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
                        streams=seed_map(s),scenario=name,data_seed=s,cohort=cohort)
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
    return ref


def previous(root,t):
    if t['endpoint']<=2000:
        return None
    for end in ([4000] if t['endpoint']==8000 and t['cohort']=='dev' else [2000]):
        prev={**t,'endpoint':end}
        path=folder(root,prev)/'done.json'
        if path.is_file():
            record=read(path)
            if record['task']!=prev or record['data_hash']!=data_ref(root,t)['data_hash']:
                raise ValueError('Invalid continuation key')
            return record
    raise ValueError('No prefix for continuation')


def fit_one(root,t,stage,meta,pilot=False):
    import torch
    from . import engine
    import fcntl
    if not torch.cuda.is_available() or 'SLURM_JOB_ID' not in os.environ:
        raise RuntimeError('Slurm GPU required')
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
        prev=previous(root,t)
        if prev and (prev['revision']!=rev or (not prev['numeric_failure'] and
                  not prev['prefix_hashes'].get(str(prev['task']['endpoint'])))):
            raise ValueError('Missing or incorrect continuation state fingerprint')
        info=dict(task=t,revision=rev,job_id=job,stage=stage,host=os.uname().nodename,
                  array=os.getenv('SLURM_ARRAY_JOB_ID'),array_task=os.getenv('SLURM_ARRAY_TASK_ID'),
                  data_hash=ds['data_hash'],split_hash=ds['split_hash'])
        attempt=path/('attempt-'+job+'.json')
        old=list(path.glob('attempt-*.json'))
        def beat(msg):
            state={**info,**msg,'updated':now()}
            write(path/'progress.json',state)
            write(attempt,state)
        beat(dict(step=0,elapsed_s=0.,peak_gpu_mb=0.))
        if prev and prev['numeric_failure']:
            # A terminal numerical failure cannot be replaced by restarting the same seed.
            result={**prev,'train_s':0.,'score_s':0.,'diag_s':0.,'replay_s':0.,
                    'inherited_failure':True,'audit':read(folder(root,prev['task'])/'audit.json'),
                    'diagnostics':json.loads(gzip.decompress((folder(root,prev['task'])/'diagnostics.json.gz').read_bytes()))}
            arrays={}
        else:
            result,arrays=engine.fit(cfg,t['run_seed'],data,beat,t['endpoint'],pilot=pilot,
                                    prefixes=prev['prefix_hashes'] if prev else None)
        checks=result.pop('diagnostics')
        audit=result.pop('audit')
        if not result['numeric_failure']:
            if (result['steps']!=t['endpoint'] or [q['step'] for q in checks]!=list(engine.checkpoints(cfg,t['endpoint'],pilot))
                or any(np.shape(arrays[k])!=(1000,) for k in ('pred_a','pred_b'))
                or arrays['gates'].dtype!=np.bool_ or arrays['gates'].shape!=(500,cfg['p']+sum(cfg['hidden']))):
                raise ValueError('Incomplete endpoint')
        for role in ('a','b'):
            a=arrays.get('pred_'+role)
            save(path/(role+'.npz'),pred=np.array([]) if a is None else a)
        g=arrays.get('gates')
        save(path/'events.npz',**({} if g is None else dict(bits=np.packbits(g,axis=1),pip=g.mean(0))))
        write(path/'audit.json',audit)
        write(path/'probe.json',[{k:q[k] for k in ('step','train_mse','a_mse')} for q in checks])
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
           a_r2=None,a_sd=None,probes=read(dst/'probe.json'))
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
    if not (root/'decisions'/'choices.json').is_file() or not (root/'decisions'/'selection.csv').is_file():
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
        g=None
        if 'bits' in z:
            g=np.unpackbits(z['bits'],axis=1,count=cfg['p']+sum(cfg['hidden'])).astype(bool)
            if g.shape!=(500,cfg['p']+sum(cfg['hidden'])) or not np.array_equal(g.mean(0),z['pip']):
                raise ValueError('Unaligned event archive')
    checks=json.loads(gzip.decompress((dest/'diagnostics.json.gz').read_bytes()))
    if [{k:q[k] for k in ('step','train_mse','a_mse')} for q in checks]!=a['probes']:
        raise ValueError('Development probes differ from raw archive')
    return {**result,**a,'b':b,'pred_b':pred if pred.size else None,'gates':g,'components':components,
            'diagnostics':checks,'run_id':RUN,'audit':read(dest/'audit.json')}


def verify_stage(root,stage,plan,rev,deep=True):
    ts=plan['tasks']
    if len({d.key(t) for t in ts})!=len(ts) or len(ts)>LIMITS[stage]:
        raise ValueError('Stage keys or count '+stage)
    for t in {data_dir(root,t):t for t in ts}.values():
        data_ref(root,t,deep)
    gaps=[i for i,t in enumerate(ts) if not valid(root,t,rev)]
    if gaps:
        write(root/'gaps'/f'{stage}.json',dict(at=now(),stage=stage,indices=gaps,
              keys=[d.key(ts[i]) for i in gaps]))
        raise ValueError(f'{stage}: {len(gaps)} missing or corrupted endpoint(s)')
    rows=[validation(root,t) for t in ts]
    record=dict(stage=stage,revision=rev,plan=ident(plan),rows=ident(rows),n=len(ts),
                numeric=sum(bool(r['numeric_failure']) for r in rows))
    write(root/'seals'/f'{stage}.json',record,True)
    return rows


def lock_choices(root,rows):
    from .selection import choose
    choices=choose(rows)
    loc=root/'decisions'
    write(loc/'choices.json',choices,True)
    dest=loc/'selection.csv'
    with tempfile.NamedTemporaryFile(dir=loc,mode='w',encoding='utf8',newline='',delete=False) as f:
        w=csv.DictWriter(f,fieldnames=list(choices[0]),lineterminator='\n')
        w.writeheader()
        for c in choices:
            w.writerow(dict(c,starts=encode(c['starts']).decode().strip()))
    tmp=Path(f.name)
    try:
        os.link(tmp,dest)
    except FileExistsError:
        if sha(tmp)!=sha(dest):
            raise ValueError('Changed A selection')
    finally:
        tmp.unlink(missing_ok=True)
    return choices


def render(root,meta,out):
    from . import analysis,selection
    registered=plans(root)
    if list(registered)!=list(d.STAGES):
        raise ValueError('Unfinished study')
    rows=[]
    by_key={}
    for s,plan in registered.items():
        if encode(selection.plan(s,rows))!=encode(plan):
            raise ValueError('Development decision mismatch '+s)
        rows.extend(verify_stage(root,s,plan,meta['revision']))
        for t in plan['tasks']:
            by_key[d.key(t)]=s
    if (len(rows)!=len(by_key) or len([t for t in rows if t['endpoint']==2000])>3345
        or registered['final']['frozen']!=read(root/'decisions/frozen.json')):
        raise ValueError('Wrong budget, repeated key or changed confirmation list')
    choices=lock_choices(root,rows)
    shutil.copyfile(root/'decisions/selection.csv',out/'selection.csv')
    write(out/'configurations.json',{s:dict(refs=v['refs'],counts=v['counts']) for s,v in registered.items()})
    write(out/'decisions.json',{k:v for k,v in registered['final'].items()
                               if k in ('ranking','length','blocked','frozen')})
    # All A-only plans were just independently reconstructed, and both locks exist.
    for i,row in enumerate(rows):
        rows[i]=evaluate(root,row,by_key[d.key(row)],meta)
    result=analysis.summarize(rows,choices,registered,out)
    if result['runs']!=len(rows) or result['best5']!=len(choices) or 5*len(choices)!=len(rows):
        raise ValueError('Endpoint/choice coverage')
    with (out/'report.md').open('a',encoding='utf8',newline='\n') as f:
        f.write(f"\n## 运行与复算\n\n{RUN}，main@{meta['head']} 加本地实现，源码摘要 {meta['revision']}。"
                f"本机 {meta['tests']} 项测试通过。各阶段复用、物理配置见 [configurations.json](configurations.json)，"
                "开发集覆盖、排名和延长判据见 [decisions.json](decisions.json)，"
                "逐组五次 A 结果与选择见 [selection.csv](selection.csv)。确认集只在配置内选择。"
                "从原始记录复算时先检查全部阶段、数据指纹和 A 锁定，再读取 B 与门事件。"
                "在 MSI 已分配的 CPU 节点上执行以下命令，无需重训。\n\n"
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
                 selection_sha=sha(root/'decisions/choices.json'),frozen_sha=sha(root/'decisions/frozen.json'),
                 fits=summary['runs'],groups=summary['best5'],trajectories=summary['trajectories'])
        write(root/'complete.json',rec,True)
        print('Recomputed',rec['fits'],'endpoints',rec['groups'],'choices')
        print((target/'memory.md').read_text(encoding='utf8'))


def pilot_run(meta):
    root=ROOT/'pilot'
    prepare(root,'pilot')
    rows=[]
    maxbytes=0
    prior=time.perf_counter()
    for i,t in enumerate(pilots()):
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
        from .analysis import structure
        c=t['config']
        if not structure(gates,c['p'],c['hidden'])['structure_valid']:
            raise ValueError('Pilot event archive invalid')
        row={k:r[k] for k in ('gpu','train_s','diag_s','wall_s','score_s','peak_gpu_mb',
                              'peak_reserved_mb','train_block','checkpoint_bytes','steady_p90_s')}
        row.update(p=c['p'],hidden=c['hidden'],made=c['made'],probes=len(q),
                   max_grad_error=max(c['grad_check_rel'] for c in q))
        maxbytes=max(maxbytes,sum(f.stat().st_size for f in path.iterdir()))
        rows.append(row)
        print(row,flush=True)
    import torch
    receipt=dict(job=os.environ['SLURM_JOB_ID'],at=now(),revision=meta['revision'],rows=rows,
                 max_fit_bytes=maxbytes,total_mb=torch.cuda.get_device_properties(0).total_memory/2**20,
                 wall_s=time.perf_counter()-prior,ok=True)
    # Slurm submission from compute nodes is needed by the conditional controller.
    from .schedule import budget,spec
    site=read(ROOT/'site.json')
    budget(site,receipt)
    args=spec('advance','s1',1,site,meta['revision'])['command']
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
