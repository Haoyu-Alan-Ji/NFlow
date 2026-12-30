"""MSI pipeline. The training and selection stages never open the B truth file."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np

from ..multistart550.pipeline import save
from . import CPU, design as d, selection
from .protocol import (RUN, ROOT, FILES, read, write, ident, now, sha, encode, verify, folder,
                       data_dir, valid, replay_dir, replay_valid)

MOD='experiments.bnn.rwf_gating.pipeline'


def prepare(root,pilot=False):
    """Generate the paired X/noise once. Physically isolate A responses and B truth."""
    from ..multistart550.datasets import generate_group,seed_map
    cohort='pilot' if pilot else 'confirm'
    seeds=(d.PILOT,) if pilot else d.CONFIRM
    cal=read((root.parent if pilot else root)/'calibration.json')
    records={}
    for s in seeds:
        group=generate_group(s,cal)
        for name in (d.OSC,d.HIGH):
            raw=group[name]
            dest=data_dir(root,dict(scenario=name,data_seed=s))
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
    if (len({x['data_hash'] for x in records.values()})!=2*len(seeds)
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


def _check_worker():
    import torch
    if 'SLURM_JOB_ID' not in os.environ:
        raise RuntimeError('An allocated Slurm worker is required')
    if CPU:
        site=read(ROOT/'site.json')
        threads=str(site['worker_cpus'])
        expected=dict(SLURM_JOB_PARTITION=site['cpu_partition'],SLURM_CPUS_PER_TASK=threads,
                      OMP_NUM_THREADS=threads,MKL_NUM_THREADS=threads,OPENBLAS_NUM_THREADS='1',
                      MKL_CBWR='AVX2',ATEN_CPU_CAPABILITY='avx2',CUDA_VISIBLE_DEVICES='')
        wrong=[k for k,v in expected.items() if os.getenv(k)!=v]
        if wrong:
            raise ValueError('Incorrect CPU training environment '+str(wrong))
    elif not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():
        raise RuntimeError('Unexpected device')


def _worker(root,t,meta,replay):
    import torch
    import fcntl
    _check_worker()
    start=time.perf_counter()
    rev=meta['revision']
    path=(replay_dir if replay else folder)(root,t)
    job=os.environ['SLURM_JOB_ID']
    (root/'locks').mkdir(exist_ok=True,parents=True)
    key=('post-' if replay else '')+d.key(t)
    with (root/'locks'/key).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (replay_valid if replay else valid)(root,t,rev):
            return
        if (path/'done.json').exists():
            if not replay and read(path/'done.json').get('numeric_failure'):
                raise ValueError('Do not replace a numerical failure')
            path.rename(path.with_name(path.name+'.corrupt-'+job))
        path.mkdir(parents=True,exist_ok=True)
        ds=data_ref(root,t)
        src=data_dir(root,t)/'fit.npz'
        if sha(src)!=ds['files']['fit.npz']:
            raise ValueError('Training inputs changed')
        info=dict(task=t,revision=rev,job_id=job,stage=t['cohort'],host=os.uname().nodename,
                  array=os.getenv('SLURM_ARRAY_JOB_ID'),array_task=os.getenv('SLURM_ARRAY_TASK_ID'),
                  data_hash=ds['data_hash'],split_hash=ds['split_hash'])
        attempt=path/('attempt-'+job+'.json')
        old=list(path.glob('attempt-*.json'))
        def beat(msg):
            state={**info,**msg,'updated':now()}
            write(path/'progress.json',state)
            write(attempt,state)
        beat(dict(step=0,elapsed_s=0.,peak_gpu_mb=0.))
        if replay:
            result=_replay(root,t,rev,path,src)
            files=('corners.npz',)
        else:
            from . import engine
            with np.load(src,allow_pickle=False) as z:
                data={k:torch.from_numpy(z[k]) for k in ('x','y','xa','ya','xb')}
            result,arrays=engine.fit(t['config'],t['run_seed'],data,beat,pilot=t['cohort']=='pilot')
            store_fit(path,t,result,arrays)
            files=FILES
        partial=sum(float(read(x).get('elapsed_s',0)) for x in old if x!=attempt)
        wall=time.perf_counter()-start
        record={**result,**info,'finished':now(),'wall_s':wall,'prior_attempts':len(old),
                'attempt_s':wall+partial,'prior_heartbeat_s':partial,
                'files':{k:sha(path/k) for k in files}}
        write(path/'done.json',record)
        print('Sealed',key,record.get('numeric_failure'),wall,flush=True)


def fit_one(root,t,meta):
    _worker(root,t,meta,False)


def store_fit(path,t,result,arrays):
    from . import engine
    cfg=t['config']
    pilot=t['cohort']=='pilot'
    checks=result.pop('diagnostics')
    audit=result.pop('audit')
    reached=[c['step'] for c in checks]
    if reached!=[s for s in engine.checkpoints(cfg,t['endpoint'],pilot) if s<=result['steps']]:
        raise ValueError('Probe sequence changed')
    if not result['numeric_failure']:
        if (result['steps']!=t['endpoint'] or any(np.shape(arrays[k])!=(1000,) for k in ('pred_a','pred_b'))
            or arrays['gates'].dtype!=np.bool_ or arrays['gates'].shape!=(500,cfg['p']+sum(cfg['hidden']))
            or arrays['amplitudes'].shape!=arrays['gates'].shape
            or not np.array_equal(arrays['final_b'][2],arrays['pred_b'],equal_nan=True)):
            raise ValueError('Incomplete readout')
    xi={k:arrays.pop(k) for k in list(arrays) if k.startswith('xi_')}
    expected=set(d.PILOT_DIFF if pilot else d.DIFF).intersection(reached) if cfg['p']==200 else set()
    if result['numeric_failure']:
        expected.discard(t['endpoint'])
        xi.pop('xi_'+str(t['endpoint']),None)
    if set(xi)!={f'xi_{k}' for k in expected} or any(len(xi[f'xi_{k}'])!=(500 if k==t['endpoint'] else 64)
                                                     for k in expected):
        raise ValueError('Wrong joint draws for later factorial intervention')
    save(path/'xi.npz',**xi)
    save(path/'a.npz',pred=arrays.pop('pred_a',np.array([])))
    save(path/'arrays.npz',**arrays)
    write(path/'audit.json',audit)
    tmp=path/'probes.tmp'
    tmp.write_bytes(gzip.compress(encode(checks),compresslevel=3,mtime=0))
    tmp.replace(path/'probes.json.gz')


def pairing(root,tasks,rev,check=False):
    from ..depth_tuning.models import streams
    pilot=tasks[0]['cohort']=='pilot'
    threads=read(ROOT/'site.json')['worker_cpus'] if CPU else None
    prefixes,templates,seen={},{},set()
    rows=[]
    for t in tasks:
        cfg=t['config']
        if not valid(root,t,rev):
            raise ValueError('Missing or damaged fit '+d.key(t))
        dst=folder(root,t)
        f=read(dst/'done.json')
        if CPU and (f.get('device')!='cpu' or f['cpu_threads']!=threads or f['mkl_cbwr']!='AVX2'
                    or not f['deterministic'] or f['tf32'] or f['cudnn_tf32']):
            raise ValueError('Inconsistent CPU environment '+d.key(t))
        a=read(dst/'audit.json')
        if f['data_hash'] not in seen:
            data_ref(root,t,deep=True)
            seen.add(f['data_hash'])
        rs=t['run_seed']
        if f['streams']!=streams(rs,cfg['p']):
            raise ValueError('Unpaired MC')
        expected=(1+.1*np.random.default_rng(3_600_000_000+rs).standard_normal(20)
                  if cfg['rwf'] in ('R2','R3') else np.zeros(20))
        np.testing.assert_allclose(a['s0'],expected,rtol=2e-7,atol=1e-7)
        k=(rs,cfg['base_id'])
        template=(a['template_sha256'],a['buffers_sha256'])
        if templates.setdefault(k,template)!=template:
            raise ValueError('Template or permutation mismatch')
        if f['steps']>=(3 if pilot else cfg['warmup']):
            key=(*k,cfg['rwf'])
            if not f['prefix_sha'] or prefixes.setdefault(key,f['prefix_sha'])!=f['prefix_sha']:
                raise ValueError('Before the first restoration, gate arms diverged '+d.key(t))
        rows.append(selection.validation(root,t))
    if len(seen)!=(2 if pilot else 20):
        raise ValueError('Data coverage')
    return rows,selection.lock(root,rows,rev,pilot,check)


def freeze(root,meta,pilot=False):
    _,choices=pairing(root,d.pilots() if pilot else d.tasks(),meta['revision'])
    print('All A decisions frozen',len(choices),flush=True)


def replay_one(root,t,meta):
    _worker(root,t,meta,True)


def _replay(root,t,rev,path,src):
    import torch
    from . import engine,analysis
    pilot=t['cohort']=='pilot'
    frozen=root/'decisions/frozen.json'
    lock=read(frozen)
    if (lock['revision']!=rev or lock['subsets']!=(24 if pilot else 245520)
        or sha(root/'decisions/choices.json.gz')!=lock['choices_sha256']
        or t['scenario']!=d.OSC or not valid(root,t,rev)):
        raise ValueError('Cannot compute a four-corner intervention before the complete A lock')
    dst=folder(root,t)
    with np.load(src,allow_pickle=False) as z:
        x=z['xb']
    with np.load(dst/'xi.npz',allow_pickle=False) as z:
        draws={k:z[k] for k in z.files}
    start=time.perf_counter()
    xp=analysis.replacements(t['data_seed'],len(x))
    inputs=dict(draws)
    with np.load(dst/'arrays.npz',allow_pickle=False) as z:
        inputs.update({k:z[k] for k in ('probe_b','final_b') if k in z})
    corners=engine.interactions(t['config'],inputs,x,xp,pilot=pilot)
    if {f'xi_{s}' for s in corners}!=set(draws):
        raise ValueError('Missing four-corner readout')
    save(path/'corners.npz',**{str(step):arr for step,arr in corners.items()})
    return dict(lock_sha=sha(frozen),fit_sha=sha(dst/'done.json'),replay_s=time.perf_counter()-start,
                points=sorted(corners),peak_gpu_mb=0. if CPU else torch.cuda.max_memory_allocated()/2**20,
                replacement_sha=hashlib.sha256(xp.tobytes()).hexdigest(),
                **(engine.cpu_observation() if CPU else {}))


def render(root,meta,out,pilot=False):
    from . import analysis
    tasks=d.pilots() if pilot else d.tasks()
    rows,choices=pairing(root,tasks,meta['revision'],check=True)
    summary=analysis.summarize(root,out,tasks,rows,choices,meta,pilot)
    summary.update(run_id=RUN,revision=meta['revision'],head=meta['head'])
    if CPU:
        summary.update(device='cpu',cpu_threads=read(ROOT/'site.json')['worker_cpus'],mkl_cbwr='AVX2')
    write(out/'summary.json',summary)
    if not pilot:
        env='CUDA_VISIBLE_DEVICES="" MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 ' if CPU else ''
        with (out/'report.md').open('a',encoding='utf8',newline='\n') as f:
            f.write(f"\n## 来源与复算\n\n批次 {RUN}，基于 main@{meta['head']}，运行源码摘要 {meta['revision']}。"
                    "预检独立使用 9250，正式启动 9100 至 9199。按启动生成的随机尺度用 PCG64，"
                    "种子 3600000000 加启动种子。替代输入种子 3700000000 加数据种子。"
                    "在 MSI 已分配的计算节点上运行下列命令，从存档原始预测、同抽门与四角预测独立复核全部表格。\n\n"
                    f"~~~bash\ncd ~/NFlow/msi_bnn/{RUN}/src\nsource ../activate.sh\n"
                    f"{env}OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m {MOD} recompute\n~~~\n")
    return {p.name:sha(p) for p in sorted(out.iterdir())}


def finish(root,meta,recompute=False):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path=Path(tmp)
        hashes=render(root,meta,path)
        target=root/'compact'
        if recompute or (root/'complete.json').exists():
            if (read(root/'complete.json')['files']!=hashes or any(sha(target/k)!=v for k,v in hashes.items())):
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
        if (summary['runs'],summary['groups'],summary['subsets'])!=(2400,240,245520):
            raise ValueError('Invalid final counts')
        rec=dict(run_id=RUN,revision=meta['revision'],files=hashes,recomputed=True,finished=now(),
                 selection_sha=sha(root/'decisions/choices.json.gz'),frozen_sha=sha(root/'decisions/frozen.json'),
                 fits=summary['runs'],groups=summary['groups'],subsets=summary['subsets'])
        write(root/'complete.json',rec,True)
        print('Recomputed',rec['fits'],'endpoints',rec['groups'],'groups',rec['subsets'],'choices')


def pilot_run(meta):
    import torch
    from .schedule import budget
    root=ROOT/'pilot'
    site=read(ROOT/'site.json')
    prepare(root,True)
    tasks=d.pilots()
    rows=[]
    start=time.perf_counter()
    for t in tasks:
        fit_one(root,t,meta)
        dest=folder(root,t)
        r=read(dest/'done.json')
        cfg=t['config']
        audit=read(dest/'audit.json')
        if (r['numeric_failure'] or r['draws']!=500 or r['steps']!=12 or r['probe_count']!=13
            or r['a_invalid'] or r['b_invalid'] or r['tf32'] or r['cudnn_tf32'] or not r['deterministic']
            or (cfg['gate']=='G0' and cfg['rwf']=='R0' and not audit['final_reference'])
            or (cfg['rwf']!='R0' and not audit['verified_reload'])):
            raise ValueError('Reference or endpoint validation failed: '+d.key(t))
        row={k:r[k] for k in ('gpu','train_s','diag_s','wall_s','score_s','peak_gpu_mb',
                              'peak_reserved_mb','train_block','fit_wall_s','steady_p90_s')}
        if CPU:
            row.update({k:r[k] for k in ('device','cpu_model','cpu_threads','peak_rss_mb','cpu_capability','mkl_cbwr')})
        row.update(cfg,probes=r['probe_count'],replay_s=0,replay_bytes=0,
                   fit_bytes=sum(p.stat().st_size for p in dest.iterdir()))
        rows.append(row)
    freeze(root,meta,True)
    for t,row in zip(tasks,rows,strict=True):
        if t['scenario']==d.OSC:
            replay_one(root,t,meta)
            dest=replay_dir(root,t)
            rec=read(dest/'done.json')
            if rec['points']!=list(d.PILOT_DIFF):
                raise ValueError('Wrong interaction probes')
            row.update(replay_s=rec['replay_s'],replay_bytes=sum(p.stat().st_size for p in dest.iterdir()),
                       peak_gpu_mb=max(row['peak_gpu_mb'],rec['peak_gpu_mb']))
            if CPU:
                row['peak_rss_mb']=max(row['peak_rss_mb'],rec['peak_rss_mb'])
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        hashes=render(root,meta,Path(tmp),True)
        if not {'report.md','overview.csv','runs.csv','interactions.csv.gz'}<=set(hashes):
            raise ValueError('Missing preflight results')
        with tempfile.TemporaryDirectory(dir=root) as check:
            if hashes!=render(root,meta,Path(check),True):
                raise ValueError('Preflight replay discrepancy')
    rec=dict(ok=True,job=os.environ['SLURM_JOB_ID'],revision=meta['revision'],rows=rows,
             total_mb=site['worker_mem_gb']*1024 if CPU else torch.cuda.get_device_properties(0).total_memory/2**20,
             wall_s=time.perf_counter()-start,at=now(),pilot_hashes=hashes)
    print('Pilot measured budget',budget(site,rec),flush=True)
    write(root/'receipt.json',rec,True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('replay','recompute'))
    parser.add_argument('path',nargs='?',type=Path)
    args=parser.parse_args()
    meta=verify()
    if 'SLURM_JOB_ID' not in os.environ:
        raise RuntimeError('Use a compute allocation to rebuild the tables')
    if args.action=='recompute':
        finish(ROOT,meta,recompute=True)
    elif args.path and args.path.resolve().parent==ROOT and not any(args.path.iterdir()):
        render(ROOT,meta,args.path)
    else:
        raise ValueError('Need an empty reconstruction directory within the batch')
