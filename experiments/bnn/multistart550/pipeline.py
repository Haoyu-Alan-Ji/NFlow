"""MSI jobs. Keep B targets out of training and the full A-only selection pass."""
from collections import Counter
from pathlib import Path
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from .protocol import (ROOT, RUN, PILOT, STEPS, EVIDENCE, key, data_key, tasks,
                       valid, missing, now, sha, read, write, ident, verify, plan)

MOD='experiments.bnn.multistart550.pipeline'


def save(path, **arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f,**arrays)
    Path(f.name).replace(path)


def check_data(root,pilot=False,deep=False):
    data=read(root/'datasets.json')
    counts=Counter(data_key(t) for t in tasks(pilot))
    if (data.keys()!=counts.keys() or len({r['data_hash'] for r in data.values()})!=len(counts)
            or len({r['split_hash'] for r in data.values()})!=(1 if pilot else 10)):
        raise ValueError('Missing or duplicate datasets')
    for d in {t['d'] for t in tasks(pilot)}:
        if len({data[data_key(t)]['split_hash'] for t in tasks(pilot) if t['d']==d})!=1:
            raise ValueError('Unpaired row split')
    for name,r in data.items():
        if r['uses']!=counts[name] or r['data_hash']!=ident(r['files']):
            raise ValueError('Dataset mapping drift')
        if deep and any(sha(root/'data'/name/k)!=v for k,v in r['files'].items()):
            raise ValueError('Data corruption '+name)
    return data


def prepare(root,pilot=False):
    from .datasets import generate_group,seed_map
    calibration=read(ROOT/'calibration.json')
    grid=tasks(pilot)
    counts=Counter(data_key(t) for t in grid)
    records={}
    for d in sorted({t['d'] for t in grid}):
        s=6100+10*d
        group=generate_group(s,calibration)
        for name,t in {data_key(t):t for t in grid if t['d']==d}.items():
            raw=group[t['scenario']]
            folder=root/'data'/name
            parts={'fit':{k:raw[k] for k in ('x','y','xa','ya','xb')},
                   'validation':dict(a=raw['ya'],train_mean=raw['y'].mean(dtype=np.float64)),
                   'truth':dict(b=raw['b']),'split':{k:raw[k] for k in ('train_idx','test_idx')}}
            # Recreate only missing/damaged artifacts. Never change a sealed dataset fingerprint.
            saved=read(folder/'data.json') if (folder/'data.json').exists() else {}
            files={}
            for part,arrays in parts.items():
                path=folder/(part+'.npz')
                if not path.exists() or sha(path)!=saved.get('files',{}).get(path.name):
                    save(path,**arrays)
                files[path.name]=sha(path)
            records[name]=dict(data_hash=ident(files),split_hash=files['split.npz'],files=files,
                               streams=seed_map(s),uses=counts[name],scenario=t['scenario'],d=d)
            write(folder/'data.json',records[name],True)
        del group
    write(root/'datasets.json',records,True)
    check_data(root,pilot,deep=True)
    write(root/'prepared.json',dict(revision=read(ROOT/'source.json')['revision'],
          datasets=sha(root/'datasets.json'),n=len(records)),True)
    print('Verified datasets, distinct splits and fit references',len(records),sum(counts.values()))


def fit_one(root,t,meta,pilot):
    import torch
    from .engine import fit
    if not torch.cuda.is_available() or 'SLURM_JOB_ID' not in os.environ:
        raise RuntimeError('MSI GPU allocation required')
    if sha(root/'datasets.json')!=read(root/'prepared.json')['datasets']:
        raise RuntimeError('Unverified datasets')
    folder=root/'fits'/key(t)
    folder.mkdir(parents=True,exist_ok=True)
    ds=read(root/'datasets.json')[data_key(t)]
    path=root/'data'/data_key(t)/'fit.npz'
    if sha(path)!=ds['files']['fit.npz']:
        raise ValueError('Training data changed')
    with np.load(path,allow_pickle=False) as f:
        data={k:torch.from_numpy(f[k]) for k in ('x','y','xa','ya','xb')}
    job=os.environ['SLURM_JOB_ID']
    info=dict(t,revision=meta['revision'],job_id=job,array=os.getenv('SLURM_ARRAY_JOB_ID'),
              array_task=os.getenv('SLURM_ARRAY_TASK_ID'),host=os.uname().nodename,
              data_hash=ds['data_hash'],split_hash=ds['split_hash'])
    old=list(folder.glob('attempt-*.json'))
    attempt=folder/('attempt-'+job+'.json')
    def heartbeat(msg):
        state=dict(info,**msg,updated=now())
        write(folder/'progress.json',state)
        write(attempt,state)
    heartbeat(dict(step=0,elapsed_s=0.,peak_gpu_mb=0.))
    start=time.perf_counter()
    result,a=fit(t['method'],t['run_seed'],data,heartbeat,pilot=pilot)
    diag=result.pop('diagnostics')
    audit=result.pop('audit')
    if not result['numeric_failure']:
        if (result['steps']!=(16 if pilot else 2000) or any(
                np.shape(a[k])!=(1000,) or (pilot and not np.isfinite(a[k]).all()) for k in ('pred_a','pred_b'))
                or [u['step'] for u in diag]!=([0,8,9,16] if pilot else list(STEPS))):
            raise ValueError('Incomplete fit/readout/trajectory')
        if t['method']!=1 and ('gates' not in a or a['gates'].dtype!=np.bool_
                                 or a['gates'].shape!=(500,t['p']+40)):
            raise ValueError('Missing terminal joint events')
    payload={}
    if a.get('gates') is not None:
        events=a['gates']
        payload=dict(bits=np.packbits(events,axis=1),pip=events.mean(axis=0))
    for part in ('a','b'):
        pred=a.get('pred_'+part)
        save(folder/(part+'.npz'),pred=np.array([]) if pred is None else pred)
    save(folder/'structure.npz',**payload)
    write(folder/'audit.json',audit)
    write(folder/'diagnostics.json',diag)
    wall=time.perf_counter()-start
    partial=sum(float(read(x).get('elapsed_s',0)) for x in old if x!=attempt)
    record={**info,**result,'finished':now(),'files':{k:sha(folder/k) for k in EVIDENCE},
            'wall_s':wall,'prior_attempts':len(old),'prior_heartbeat_s':partial}
    write(folder/'done.json',record)
    print('Sealed',key(t),result['steps'],result['train_s'],result['numeric_failure'],flush=True)


def worker(root,i,meta,pilot):
    import fcntl
    t=tasks(pilot)[i]
    if not pilot and (not read(ROOT/'pilot/accepted.json')['ok'] or t['p']!=int(sys.argv[2])):
        raise RuntimeError('Unverified pilot or wrong dimension')
    (root/'locks').mkdir(exist_ok=True,parents=True)
    with (root/'locks'/key(t)).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if valid(root,t,meta['revision']):
            return
        folder=root/'fits'/key(t)
        if (folder/'done.json').exists():
            folder.rename(folder.with_name(folder.name+'-invalid-'+os.environ['SLURM_JOB_ID']))
        print('Starting',key(t),flush=True)
        subprocess.run([sys.executable,'-Bu','-m',MOD,'fit',str(i),'pilot' if pilot else 'formal'],check=True)
        if not valid(root,t,meta['revision']):
            raise ValueError('Invalid fit receipt')


def load_rows(root,pilot,score):
    data=read(root/'datasets.json')
    if score and not all((root/f'selection.{ext}').is_file() for ext in ('json','csv')):
        raise ValueError('B is locked')
    part='b' if score else 'a'
    target='truth.npz' if score else 'validation.npz'
    rows=[]
    for t in tasks(pilot):
        name=data_key(t)
        path=root/'data'/name/target
        if sha(path)!=data[name]['files'][target]:
            raise ValueError('Truth drift')
        with np.load(path,allow_pickle=False) as z:
            truth={k:z[k] for k in z.files}
        folder=root/'fits'/key(t)
        done=read(folder/'done.json')
        with np.load(folder/(part+'.npz'),allow_pickle=False) as z:
            pred=z['pred']
        if not score:
            rows.append(dict(t,a=truth['a'],train_mean=float(truth['train_mean']),
                        pred_a=pred if pred.size else None,steps=done['steps'],
                        numeric_failure=done['numeric_failure'],train_s=done['train_s']))
            continue
        with np.load(folder/'structure.npz',allow_pickle=False) as z:
            gates=None
            if 'bits' in z:
                gates=np.unpackbits(z['bits'],axis=1,count=t['p']+40).astype(bool)
                if gates.shape!=(500,t['p']+40) or not np.array_equal(gates.mean(0),z['pip']):
                    raise ValueError('Unaligned gates')
        rows.append(dict(done,**truth,pred_b=pred if pred.size else None,gates=gates,
                         diagnostics=read(folder/'diagnostics.json')))
    return rows


def render(root,out,pilot,meta):
    from .analysis import select,summarize
    a=load_rows(root,pilot,False)
    choices=select(a,pilot=pilot)
    write(root/'selection.json',choices,True)
    with (out/'selection.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(choices[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(choices)
    lock=root/'selection.csv'
    if not lock.exists():
        tmp=root/'selection.new'
        shutil.copyfile(out/'selection.csv',tmp)
        tmp.rename(lock)
    if sha(lock)!=sha(out/'selection.csv'):
        raise ValueError('A decisions changed')
    # No B outcomes or structural information are decoded until both locks exist.
    rows=[]
    for left,right in zip(a,load_rows(root,pilot,True),strict=True):
        if key(left)!=key(right):
            raise ValueError('Unpaired predictions')
        rows.append({**left,**right})
    summarize(rows,read(root/'selection.json'),out,pilot=pilot)
    for name,count in [('runs',550),('selection',3410),('best5',110),('best_of_k',3410),
                       ('initialization',550),('checkpoints',7700)]:
        with (out/(name+'.csv')).open(encoding='utf8',newline='') as f:
            if sum(1 for row in csv.DictReader(f))!=((28 if name=='checkpoints' else 7) if pilot else count):
                raise ValueError('Wrong table size '+name)
    shutil.copyfile(ROOT/'calibration.json',out/'calibration.json')
    env=read(ROOT/'environment.json')
    with (out/'report.md').open('a',encoding='utf8',newline='\n') as f:
        f.write(f"\n## 运行依据及复算\n\n代码基于 {meta['branch']}@{meta['head']}，含本地修改。"
                f"运行快照 SHA-256 为 {meta['revision']}。本机通过 {meta['tests']} 项测试，"
                "包括旧四行逐值对照、抽样分块、数据配对、选择隔离与恢复。"
                f"MSI 使用 Torch {env['torch']}、CUDA {env['cuda']}、NumPy {env['numpy']}、"
                f"SciPy {env['scipy']}。校准与独立检验见 [calibration.json](calibration.json)。\n\n"
                f"原始档案在 MSI 的 ~/NFlow/msi_bnn/{RUN}，包括 data、fits 和各次诊断。"
                f"本机轻量结果目录为 results/bnn/multistart550/{RUN}。"
                "完整复算会重新锁定并核验 A、评分所有启动、重建表图并逐份校验。"
                "在 MSI 已分配的 CPU 节点上执行以下命令。\n\n"
                f"~~~bash\ncd ~/NFlow/msi_bnn/{RUN}/src\nsource ../activate.sh\n"
                f"python -B -m {MOD} recompute\n~~~\n")
    return {f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()}


def finish(root,meta,pilot=False,check_only=False):
    grid=tasks(pilot)
    gaps=[i for i,t in enumerate(grid) if not valid(root,t,meta['revision'])] if pilot else missing(root,meta['revision'])
    if gaps:
        write(root/'incomplete.json',dict(missing=[key(grid[i]) for i in gaps],at=now()))
        raise RuntimeError('Infrastructure gaps: '+str(len(gaps)))
    if sha(root/'datasets.json')!=read(root/'prepared.json')['datasets']:
        raise ValueError('Dataset registry mismatch')
    check_data(root,pilot,deep=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        path=Path(temp)
        hashes=render(root,path,pilot,meta)
        if check_only or (root/'complete.json').is_file():
            record=read(root/'complete.json')
            if hashes!=record['files'] or any(sha(root/'compact'/k)!=v for k,v in hashes.items()):
                raise ValueError('Independent reconstruction differs')
            print('Recomputed and verified',len(hashes),'files')
            return
        # A second Python process rebuilds every file directly from frozen inputs.
        with tempfile.TemporaryDirectory(dir=root) as replay:
            subprocess.run([sys.executable,'-Bu','-m',MOD,'replay','pilot' if pilot else 'formal',replay],check=True)
            if {p.name:sha(p) for p in Path(replay).iterdir()}!=hashes:
                raise ValueError('Independent replay mismatch')
        target=root/'compact'
        target.mkdir(exist_ok=True)
        for name in hashes:
            (path/name).replace(target/name)
        write(root/'complete.json',dict(run_id=RUN,revision=meta['revision'],files=hashes,
              fits=len(grid),recomputed=True,finished=now(),selection_sha=sha(root/'selection.json')),True)
        print('Independent replay verified',len(grid),len(hashes))


def pilot_run(meta):
    root=ROOT/'pilot'
    prepare(root,True)
    start=time.perf_counter()
    rows=[]
    for i,t in enumerate(tasks(True)):
        worker(root,i,meta,True)
        folder=root/'fits'/key(t)
        r=read(folder/'done.json')
        checks=read(folder/'diagnostics.json')
        if (r['numeric_failure'] or not r['deterministic'] or r['tf32'] or r['cudnn_tf32']
                or r['draws']!=500 or r['mc']!=256 or
                any(not 0<=c['grad_check_rel']<1.e-3 for c in checks)
                or [c['probe_forced'] for c in checks]!=[t['method']!=1]*2+[False]*2):
            raise ValueError('Pilot failed '+key(t))
        rows.append({k:r[k] for k in ('p','method','train_s','score_s','diag_s','wall_s',
                    'steady_p90_s','peak_gpu_mb','peak_reserved_mb','train_block','dim')})
        rows[-1]['max_grad_error']=max(c['grad_check_rel'] for c in checks)
        print(rows[-1],flush=True)
    finish(root,meta,pilot=True)
    import torch
    cap=torch.cuda.get_device_properties(0).total_memory/2**20
    receipt=dict(gpu=torch.cuda.get_device_name(),peak_mb=max(r['peak_gpu_mb'] for r in rows),
                 total_mb=cap,wall_s=time.perf_counter()-start,runs=rows,revision=meta['revision'],
                 job=os.environ['SLURM_JOB_ID'],at=now(),ok=True,
                 max_fit_bytes=max(sum(f.stat().st_size for f in p.iterdir()) for p in (root/'fits').iterdir()))
    write(root/'accepted.json',receipt,True)
    print('Accepted',receipt['job'],receipt['gpu'],receipt['peak_mb'],cap)


def main():
    action=sys.argv[1]
    meta=verify()
    if action=='pilot':
        pilot_run(meta)
    elif action=='prepare':
        if not read(ROOT/'pilot/accepted.json')['ok'] or read(ROOT/'manifest.json')!=plan():
            raise ValueError('Manifest or pilot mismatch')
        prepare(ROOT)
    elif action=='worker':
        worker(ROOT,int(os.environ['SLURM_ARRAY_TASK_ID']),meta,False)
    elif action=='fit':
        pilot=sys.argv[3]=='pilot'
        i=int(sys.argv[2])
        fit_one(ROOT/'pilot' if pilot else ROOT,tasks(pilot)[i],meta,pilot)
    elif action=='replay':
        pilot=sys.argv[2]=='pilot'
        render(ROOT/'pilot' if pilot else ROOT,Path(sys.argv[3]),pilot,meta)
    elif action in ('finish','recompute'):
        finish(ROOT,meta,check_only=action=='recompute')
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
