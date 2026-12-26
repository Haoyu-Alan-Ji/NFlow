"""One immutable paired dataset per seed, one CUDA process per fresh fit."""
from pathlib import Path
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from .protocol import (ROOT, SEEDS, METHODS, PILOT, RUN, base, valid, missing,
                       now, sha, read, write, signature, dataset, verify, order, plan)

MOD='experiments.bnn.ablation4.pipeline'


def save(path, **arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f,**arrays)
    Path(f.name).replace(path)


def prepare(root,seeds):
    records={}
    for s in seeds:
        p=root/'data'/str(s)
        if not (p/'data.json').is_file():
            raw=dataset(s)
            if (raw['x'].shape!=(4000,200) or raw['ax'].shape!=raw['bx'].shape or
                    raw['bx'].shape!=(1000,200) or not np.array_equal(np.sort(np.r_[
                    raw['train_idx'],raw['test_idx']]),np.arange(5000))):
                raise ValueError('Unexpected split')
            # Only the separate B evaluator opens truth.npz. No truth is supplied to fit.
            info=signature(raw)
            save(p/'fit.npz',**{k:raw[k] for k in ('x','y','ax','bx')})
            save(p/'validation.npz',a=raw['ay'],train_mean=np.mean(raw['y'],dtype=np.float64))
            save(p/'truth.npz',b=raw['bf'])
            save(p/'split.npz',**{k:raw[k] for k in ('train_idx','test_idx','scale')})
            files={f.name:sha(f) for f in p.glob('*.npz')}
            write(p/'data.json',dict(info,seed=s,files=files),True)
        d=read(p/'data.json')
        if d['seed']!=s or any(sha(p/name)!=digest for name,digest in d['files'].items()):
            raise ValueError('Data checksum mismatch for seed '+str(s))
        records[str(s)]=d
    if len({r['data_hash'] for r in records.values()})!=len(seeds):
        raise ValueError('Repeated datasets')
    write(root/'datasets.json',records,True)


def fit_one(root,s,m,meta):
    import torch
    from .engine import fit
    if not torch.cuda.is_available() or 'SLURM_JOB_ID' not in os.environ:
        raise RuntimeError('MSI GPU allocation required')
    pilot=s==PILOT
    if (not pilot and s not in SEEDS) or m not in METHODS:
        raise ValueError('Unknown key')
    p=base(root,s,m)
    if valid(root,s,m,meta['revision']):
        return
    p.mkdir(parents=True,exist_ok=True)
    record=read(root/'datasets.json')[str(s)]
    file=root/'data'/str(s)/'fit.npz'
    if sha(file)!=record['files']['fit.npz']:
        raise ValueError('Training data changed')
    with np.load(file,allow_pickle=False) as f:
        data={key:torch.from_numpy(f[k]) for k,key in zip(('x','y','ax','bx'),('x','y','xa','xb'))}
    job=os.environ['SLURM_JOB_ID']
    info=dict(seed=s,method=m,revision=meta['revision'],job_id=job,
              array=os.getenv('SLURM_ARRAY_JOB_ID'),array_task=os.getenv('SLURM_ARRAY_TASK_ID'),
              host=os.uname().nodename,data_hash=record['data_hash'],split_hash=record['split_hash'])
    old=sorted(p.glob('attempt-*.json'))
    attempt=p/('attempt-'+job+'.json')
    def heartbeat(msg):
        st=dict(info,**msg,updated=now())
        write(p/'progress.json',st)
        write(attempt,st)
    heartbeat(dict(step=0,elapsed_s=0.,peak_gpu_mb=0.))
    start=time.perf_counter()
    result,a=fit(m,s,data,heartbeat,pilot=pilot)
    if not result['numeric_failure']:
        if result['steps']!=(16 if pilot else 2000) or any(
                np.shape(a[k])!=(1000,) for k in ('pred_a','pred_b')):
            raise ValueError('Incomplete fit')
        if m!=1 and ('gates' not in a or a['gates'].dtype!=np.bool_ or a['gates'].shape!=(500,240)):
            raise ValueError('Missing terminal joint events')
    payload={}
    if 'gates' in a:
        gates=a['gates']
        x,h1,h2=[v.sum(1).astype(np.int16) for v in np.split(gates,[200,220],axis=1)]
        payload.update(gates=gates,pip=gates.mean(0),x=x,h1=h1,h2=h2)
    for role in ('a','b'):
        v=a.get('pred_'+role)
        save(p/(role+'.npz'),pred=np.array([]) if v is None else v)
    save(p/'structure.npz',**payload)
    wall=time.perf_counter()-start
    partial=sum(float(read(x).get('elapsed_s',0)) for x in old if x!=attempt)
    files={k:sha(p/k) for k in ('a.npz','b.npz','structure.npz')}
    record=dict(info,**result)
    record.update(finished=now(),wall_s=wall,files=files,attempt_s=result['train_s']+partial,
                  prior_attempts=len(old),prior_heartbeat_s=partial)
    write(p/'done.json',record)
    print('Sealed',s,m,result['steps'],result['train_s'],result['numeric_failure'],flush=True)


def worker(root,s,meta):
    import fcntl
    if s!=PILOT:
        if not (ROOT/'pilot/accepted.json').exists() or not (root/'prepared.json').exists():
            raise RuntimeError('Pilot or data preparation has not passed')
    (root/'locks').mkdir(exist_ok=True,parents=True)
    with (root/'locks'/str(s)).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures=[]
        for m in order(s):
            if valid(root,s,m,meta['revision']):
                continue
            p=base(root,s,m)
            if (p/'done.json').exists():
                # Preserve corrupt or incomplete records in a distinct directory before retry.
                p.rename(p.with_name(p.name+'-invalid-'+os.environ['SLURM_JOB_ID']))
            before=time.perf_counter()
            proc=subprocess.run([sys.executable,'-Bu','-m',MOD,'fit',str(s),str(m)])
            if proc.returncode or not valid(root,s,m,meta['revision']):
                failures.append(m)
                write(root/'errors'/f"{s}-{m}-{os.environ['SLURM_JOB_ID']}.json",
                      dict(method=m,seed=s,job=os.environ['SLURM_JOB_ID'],exit=proc.returncode,
                           updated=now(),wall_s=time.perf_counter()-before))
        if failures:
            raise RuntimeError('Failed worker processes for methods '+str(failures))


def load_rows(root, seeds, score):
    data=read(root/'datasets.json')
    rows=[]
    for s in seeds:
        p=root/'data'/str(s)
        d=data[str(s)]
        target='truth.npz' if score else 'validation.npz'
        if sha(p/target)!=d['files'][target]:
            raise ValueError('Data drift')
        with np.load(p/target,allow_pickle=False) as f:
            truth={k:f[k] for k in f.files}
        if not score:
            truth['train_mean']=float(truth['train_mean'])
        for m in METHODS:
            path=base(root,s,m)
            fit=read(path/'done.json')
            if fit['data_hash']!=d['data_hash'] or fit['split_hash']!=d['split_hash']:
                raise ValueError('Paired data lost')
            role='b' if score else 'a'
            with np.load(path/(role+'.npz'),allow_pickle=False) as z:
                pred=z['pred']
            if not score:
                row={k:fit[k] for k in ('seed','method','steps','numeric_failure','train_s')}
                rows.append(dict(row,**truth,pred_a=pred if pred.size else None))
                continue
            with np.load(path/'structure.npz',allow_pickle=False) as z:
                gates=z['gates'] if 'gates' in z else None
                if gates is not None:
                    counts=[v.sum(1) for v in np.split(gates,[200,220],axis=1)]
                    if (gates.shape!=(500,240) or not np.array_equal(gates.mean(0),z['pip'])
                            or any(not np.array_equal(c,z[k]) for c,k in zip(counts,['x','h1','h2']))):
                        raise ValueError('Unaligned structural evidence')
            rows.append(dict(fit,**truth,pred_b=pred if pred.size else None,gates=gates))
    return rows


def render(root,out,pilot):
    from .analysis import select,summarize
    seeds=[PILOT] if pilot else SEEDS
    a_rows=load_rows(root,seeds,False)
    selection=select(a_rows,pilot=pilot)
    lock=root/'selection.json'
    write(lock,selection,True)
    with (out/'best5_selection.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(selection[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(selection)
    # Frozen selection file must be written before the B evaluator receives data.
    frozen=root/'best5_selection.csv'
    if not frozen.exists():
        temp=root/'selection.csv.new'
        shutil.copyfile(out/'best5_selection.csv',temp)
        temp.replace(frozen)
    if sha(frozen)!=sha(out/'best5_selection.csv'):
        raise ValueError('A decision changed')
    rows=[]
    for a,b in zip(a_rows,load_rows(root,seeds,True),strict=True):
        if (a['seed'],a['method'])!=(b['seed'],b['method']):
            raise ValueError('Misaligned A and B')
        rows.append({**a,**b})
    summarize(rows,read(lock),out,pilot=pilot)
    for name,num in [('runs',400),('best5',80),('groups10',40),('best5_selection',80)]:
        with (out/(name+'.csv')).open(encoding='utf8',newline='') as f:
            if len(list(csv.DictReader(f)))!=(4 if pilot else num):
                raise ValueError('Wrong table size '+name)
    return {f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()}


def finish(root,meta,pilot=False,check_only=False):
    if not pilot:
        gaps=missing(root,meta['revision'])
        if gaps:
            write(root/'incomplete.json',dict(missing=gaps,at=now(),status='incomplete'))
            raise RuntimeError('Missing keys: '+str(len(gaps)))
        data=read(root/'datasets.json')
        if len(data)!=100 or len({d['data_hash'] for d in data.values()})!=100:
            raise ValueError('Incomplete datasets')
    with tempfile.TemporaryDirectory(dir=root) as temp:
        path=Path(temp)
        hashes=render(root,path,pilot)
        if check_only or (root/'complete.json').is_file():
            record=read(root/'complete.json')
            if hashes!=record['files'] or any(sha(root/'compact'/k)!=v for k,v in hashes.items()):
                raise ValueError('Independent reconstruction differs')
            print('Recomputed and verified',len(hashes),'files')
            return
        with tempfile.TemporaryDirectory(dir=root) as replay:
            if render(root,Path(replay),pilot)!=hashes:
                raise ValueError('Reconstruction differs')
        target=root/'compact'
        target.mkdir(exist_ok=True)
        for name in hashes:
            (path/name).replace(target/name)
        write(root/'complete.json',dict(run_id=RUN,revision=meta['revision'],files=hashes,
              fits=4 if pilot else 400,recomputed=True,finished=now(),selection_sha=sha(root/'selection.json')),True)


def pilot_run(meta):
    import torch
    from .engine import audit
    root=ROOT/'pilot'
    if not torch.cuda.is_available():
        raise RuntimeError('Pilot requires CUDA')
    write(root/'audit.json',audit(PILOT))
    prepare(root,[PILOT])
    start=time.perf_counter()
    worker(root,PILOT,meta)
    wall=time.perf_counter()-start
    fits=[read(base(root,PILOT,m)/'done.json') for m in METHODS]
    if any(t['numeric_failure'] for t in fits):
        raise FloatingPointError('Pilot numerical failure')
    finish(root,meta,pilot=True)
    for role in (False,True):
        for r in load_rows(root,[PILOT],role):
            if not np.isfinite(r['pred_b' if role else 'pred_a']).all():
                raise ValueError('Pilot nonfinite prediction')
    peak=max(t['peak_gpu_mb'] for t in fits)
    cap=torch.cuda.get_device_properties(0).total_memory/2**20
    if peak*2 > cap:
        raise RuntimeError('GPU safety margin insufficient')
    receipt=dict(gpu=torch.cuda.get_device_name(),peak_mb=peak,total_mb=cap,wall_s=wall,
                 revision=meta['revision'],job=os.environ['SLURM_JOB_ID'],at=now(),ok=True,
                 p90_s=[t['steady_p90_s'] for t in fits],train_s=[t['train_s'] for t in fits],
                 score_s=[t['score_s'] for t in fits],
                 bytes_per_seed=sum(p.stat().st_size for p in root.rglob('*') if p.is_file()))
    write(root/'accepted.json',receipt,True)
    print(receipt)


def main():
    meta=verify()
    action=sys.argv[1]
    if action=='pilot':
        pilot_run(meta)
    elif action=='prepare':
        if not read(ROOT/'pilot/accepted.json')['ok'] or read(ROOT/'manifest.json')!=plan():
            raise ValueError('Manifest or pilot mismatch')
        prepare(ROOT,SEEDS)
        write(ROOT/'prepared.json',dict(revision=meta['revision'],datasets=sha(ROOT/'datasets.json')),True)
    elif action=='worker':
        if sha(ROOT/'datasets.json')!=read(ROOT/'prepared.json')['datasets']:
            raise ValueError('Unverified datasets')
        worker(ROOT,int(os.environ['SLURM_ARRAY_TASK_ID']),meta)
    elif action=='fit':
        s,m=map(int,sys.argv[2:])
        fit_one(ROOT/'pilot' if s==PILOT else ROOT,s,m,meta)
    elif action in ('finish','recompute'):
        finish(ROOT,meta,check_only=action=='recompute')
    else:
        raise ValueError(action)


if __name__=='__main__':
    main()
