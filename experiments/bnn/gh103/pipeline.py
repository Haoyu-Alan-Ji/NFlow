"""Data, fit, immutable A decisions, post-lock replay and independent reconstruction."""
import argparse
import gzip
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import numpy as np

from ..multistart550.pipeline import save
from ..rwf_gating.pipeline import data_ref
from . import design as d, selection
from .protocol import (RUN, ROOT, files_for, read, write, ident, now, sha, encode, verify, folder,
                       data_dir, valid, replay_dir, replay_valid)

from ..activation600.pipeline import smooth
from ..activation600.analysis import replacements

MOD='experiments.bnn.gh103.pipeline'


def prepare(root,pilot=False):
    from ..multistart550.datasets import seed_map
    cohort='pilot' if pilot else 'confirm'

    records={}
    if pilot:
        cal=read(root.parent/'calibration.json')
        for seed in (d.PILOT,d.PILOT_OTHER):
            dest=data_dir(root,dict(scenario=d.SMOOTH,data_seed=seed))
            raw=smooth(seed,cal)
            parts={'fit':{k:raw[k] for k in ('x','y','xa','ya','xb')},
                   'validation':dict(a=raw['ya'],train_mean=raw['y'].mean(dtype=np.float64)),
                   'truth':dict(b=raw['b']),'split':{k:raw[k] for k in ('train_idx','test_idx')}}
            files={}
            for part,arrays in parts.items():
                path=dest/(part+'.npz')
                if not path.exists():
                    save(path,**arrays)
                with np.load(path,allow_pickle=False) as archive:
                    for name,v in arrays.items():
                        np.testing.assert_array_equal(archive[name],v)
                files[path.name]=sha(path)
            record=dict(data_hash=ident(files),split_hash=files['split.npz'],files=files,
                        streams={k:seed_map(seed)[k] for k in ('base','split','a')},
                        scenario=d.SMOOTH,data_seed=seed,cohort=cohort)
            write(dest/'data.json',record,True)
            records[dest.name]=record
    else:
        import shutil
        from . import PRIOR,history
        old=root.parent/PRIOR
        if sha(root/'pilot/templates.json')!=read(root/'pilot/accepted.json')['templates_sha']:
            raise ValueError('Changed original training templates')
        history.verify_data(root,read(old/'datasets/confirm.json'))
        if sha(root/'calibration.json')!=sha(old/'calibration.json'):
            raise ValueError('Changed population calibration')
        for seed in d.CONFIRM:
            t=dict(scenario=d.SMOOTH,data_seed=seed,cohort=cohort)
            record=data_ref(old,t,deep=True)
            dest=data_dir(root,t)
            dest.mkdir(parents=True,exist_ok=True)
            for name,digest in record['files'].items():
                path=dest/name
                if not path.exists() or sha(path)!=digest:
                    shutil.copyfile(data_dir(old,t)/name,path)
                if sha(path)!=digest:
                    raise ValueError('Original split did not copy intact')
            write(dest/'data.json',record,True)
            records[dest.name]=record
        history.verify_data(root,records)
    if len({r['data_hash'] for r in records.values()})!=len(records):
        raise ValueError('Duplicated dataset')
    write(root/'datasets'/(cohort+'.json'),records,True)
    print('Verified',cohort,len(records),'Smooth datasets',flush=True)


def _check_worker():
    site=read(ROOT/'site.json')
    threads=str(site['worker_cpus'])
    expected=dict(SLURM_JOB_PARTITION=site['cpu_partition'],SLURM_CPUS_PER_TASK=threads,
                  OMP_NUM_THREADS=threads,MKL_NUM_THREADS=threads,OPENBLAS_NUM_THREADS='1',
                  MKL_CBWR='AVX2',ATEN_CPU_CAPABILITY='avx2',CUDA_VISIBLE_DEVICES='')
    wrong=[k for k,v in expected.items() if os.getenv(k)!=v]
    if wrong or not os.getenv('SLURM_JOB_ID'):
        raise ValueError('An allocated CPU worker is required '+str(wrong))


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
        info=dict(task=t,revision=rev,job_id=job,stage=t['cohort'],host=socket.gethostname(),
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

            pilot=t['cohort']=='pilot'
            branch=t['group'] in d.BRANCHES
            parent=folder(root,d.prefix_for(t)) if branch else path
            prev=None
            if branch:
                if not valid(root,d.prefix_for(t),rev):
                    raise RuntimeError('Missing immutable prefix')
                prev=read(parent/'done.json')
                info['prefix_receipt']=sha(parent/'done.json')
            if prev and prev['numeric_failure']:
                result,arrays=failed_branch(t,parent,prev,pilot)
            else:
                result,arrays=engine.fit(t,data,beat,pilot=pilot,checkpoint=parent/'prefix.pt',
                                         branch_path=path/'branch.pt' if branch else None)
            pair_check(root,t,result,arrays,prev,pilot)
            store_fit(path,t,result,arrays)
            files=files_for(t,result['numeric_failure'])
        partial=sum(float(read(x).get('elapsed_s',0)) for x in old if x!=attempt)
        wall=time.perf_counter()-start
        record={**result,**info,'finished':now(),'wall_s':wall,'prior_attempts':len(old),
                'attempt_s':wall+partial,'prior_heartbeat_s':partial,
                'files':{k:sha(path/k) for k in files}}
        write(path/'done.json',record)
        print('Sealed',key,record.get('numeric_failure'),wall,flush=True)


def fit_one(root,t,meta):
    _worker(root,t,meta,False)



def failed_branch(t,parent,prev,pilot):
    anchor=d.boundaries(t['config'],pilot)[1]
    copy=('gpu','peak_gpu_mb','peak_reserved_mb','device','cpu_threads','cpu_model','cpu_capability',
          'mkl_cbwr','cpu_threads','peak_rss_mb','dim','streams','tau0','tf32','cudnn_tf32','deterministic',
          'mc','warmup','gh_last_step','train_block','read_block','prefix_hashes','extra_seeds')
    row={k:prev[k] for k in copy}
    row.update(tau0=prev['tau0'],steps=anchor,start_step=anchor,updates=0,numeric_failure='prefix_numeric_failure',
               failure_step=prev['failure_step'],train_s=0.,score_s=0.,diag_s=0.,fit_wall_s=0.,clip_count=0,
               draws=0,probe_count=0,probe_steps=[],replay_steps=[],shift={},diagnostics=[],
               intervention_s=0.,snapshot_s=0.,a_invalid=True,b_invalid=True,audit=read(parent/'audit.json'),
               cutoff=.05 if t['group']=='2B' else 0.)
    return row,dict(activation_id=np.asarray('S'),config_id=np.asarray(t['config_id']),
                    group=np.asarray(t['group']),probe_steps=np.empty(0,np.int32),grad_norm=np.empty(0,np.float32))


def pair_check(root,t,result,arrays,prev,pilot):
    from . import PRIOR
    from ..gh500 import design as old
    from ..gh500.diagnostics import ARCHIVE
    audit=result['audit']
    group=t['group']
    diff=[]
    if not pilot:
        orig=d.original(t)
        archive=folder(root.parent/PRIOR,orig)
        template=read(root/'pilot/templates.json')[d.key(orig)]
        changed={'effective_init_sha256'} if group=='1' else set()
        # X and y themselves are buffers and change in both transfer directions.
        if t['target_data_seed']!=t['source_data_seed']:
            changed.add('buffers_sha256')
        diff.extend(k for k,v in template.items() if k not in changed and audit[k]!=v)
        if group=='prefix':
            ref=read(archive/'done.json')
            for step in ('225','300','375'):
                if result['prefix_hashes'].get(step)!=ref['prefix_hashes'][step]:
                    diff.append('fingerprint_'+step)
            with np.load(archive/'xi.npz',allow_pickle=False) as z:
                for name in ('xi_225','xi_375'):
                    if name not in arrays or not np.array_equal(arrays[name],z[name]):
                        diff.append(name)
            with np.load(archive/'arrays.npz',allow_pickle=False) as z:
                points=old.checkpoints(t['config'])
                common=[(i,points.index(step)) for i,step in enumerate(result['probe_steps']) if step in points]
                for name in ARCHIVE:
                    if any(not np.array_equal(arrays[name][i],z[name][j],equal_nan=True) for i,j in common):
                        diff.append(name)
    if prev:
        if not prev['paired']:
            diff.append(prev['prefix_issue'])
        if prev['prefix_hashes']!=result['prefix_hashes']:
            raise ValueError('Branch did not load its own original state')
    if group=='prefix' and result['numeric_failure']:
        diff.append('prefix_numeric_failure')
    if result['tau0']!=(-1 if group=='1' else 1)*audit['tau0_original']:
        raise ValueError('Unexpected initial input threshold')
    result.update(paired=not diff,prefix_issue=','.join(diff))
    if diff:
        print('Not a strict pair',d.key(t),diff,flush=True)


def store_fit(path,t,result,arrays):
    cfg=t['config']
    pilot=t['cohort']=='pilot'
    prefix=t['group']=='prefix'
    if any(arrays[k].item()!=t[field] for k,field in
           [('activation_id','activation'),('config_id','config_id'),('group','group')]):
        raise ValueError('Incorrect trajectory tags')
    checks=result.pop('diagnostics')
    audit=result.pop('audit')
    reached=[c['step'] for c in checks]
    points=[s for s in d.checkpoints(cfg,pilot) if result['start_step']<=s<=result['steps']]
    if reached!=points and not (result['numeric_failure'] and reached==points[:-1]):
        raise ValueError('Probe sequence changed')
    if not result['numeric_failure'] and not prefix:
        if (result['steps']!=t['endpoint'] or any(np.shape(arrays[k])!=(1000,) for k in ('pred_a','pred_b'))
            or arrays['gates'].dtype!=np.bool_ or arrays['gates'].shape!=(500,cfg['p']+sum(cfg['hidden']))
            or arrays['amplitudes'].shape!=arrays['gates'].shape
            or not np.array_equal(arrays['final_b'][2],arrays['pred_b'],equal_nan=True)):
            raise ValueError('Incomplete readout')
    xi={k:arrays.pop(k) for k in list(arrays) if k.startswith('xi_')}

    expected=set(d.diff(cfg,pilot)).union((3,4,5) if pilot else (225,300,375)).intersection(reached)
    if result['numeric_failure'] and not prefix:
        expected.discard(t['endpoint'])
        xi.pop('xi_'+str(t['endpoint']),None)
    if set(xi)!={f'xi_{k}' for k in expected} or any(len(xi[f'xi_{k}'])!=(500 if k==t['endpoint'] and not prefix else 64)
                                                     for k in expected):
        raise ValueError('Wrong joint draws for later intervention')
    save(path/'xi.npz',**xi)
    save(path/'a.npz',pred=arrays.pop('pred_a',np.array([])))
    save(path/'arrays.npz',**arrays)
    write(path/'audit.json',audit)
    tmp=path/'probes.tmp'
    tmp.write_bytes(gzip.compress(encode(checks),compresslevel=3,mtime=0))
    tmp.replace(path/'probes.json.gz')


def pairing(root,tasks,rev,check=False):
    """Recompute decisions from A only. Verify gate events separately after locking."""
    from ..depth_tuning.models import streams
    pilot=tasks[0]['cohort']=='pilot'
    threads=read(ROOT/'site.json')['worker_cpus']

    seen=set()
    pairs=[]
    for t in [*d.prefixes(pilot),*tasks]:
        cfg=t['config']
        if not valid(root,t,rev):
            raise ValueError('Missing or damaged fit '+d.key(t))
        dst=folder(root,t)
        f=read(dst/'done.json')
        if (f.get('device')!='cpu' or f['cpu_threads']!=threads or f['mkl_cbwr']!='AVX2'
                or not f['deterministic'] or f['tf32'] or f['cudnn_tf32']):
            raise ValueError('Inconsistent CPU environment '+d.key(t))
        a=read(dst/'audit.json')
        if (a['activation']!=t['activation'] or a['activation_probe_indices']!=[i*4000//128 for i in range(128)]):
            raise ValueError('Prediction activation or fixed probe rows changed')
        if f['data_hash'] not in seen:
            data_ref(root,t,deep=check)
            seen.add(f['data_hash'])
        rs=t['run_seed']
        if f['streams']!=streams(rs,200):
            raise ValueError('Unpaired MC')

        if t['group']=='prefix':
            continue
        if check and not f['numeric_failure']:
            with np.load(dst/'xi.npz',allow_pickle=False) as z, np.load(dst/'arrays.npz',allow_pickle=False) as av:
                xi=z['xi_'+str(t['endpoint'])]
                ng=200+sum(cfg['hidden'])
                raw=xi[:,-ng-2:-2]-xi[:,[-2]*200+[-1]*(ng-200)]
                effective=raw.copy()
                effective[:,:200]-=.05 if t['group']=='2B' else 0.
                if (not np.array_equal(raw,av['raw_margin']) or
                        not np.array_equal(effective,av['effective_margin']) or
                        not np.array_equal(effective>0,av['gates'])):
                    raise ValueError('Endpoint events disagree with archived joint draws')
        pairs.append(selection.validation(root,t))
    if len(seen)!=(2 if pilot else 5):
        raise ValueError('Incorrect target data coverage')
    return selection.lock(root,pairs,rev,pilot,check)


def freeze(root,meta,pilot=False):
    _,choices=pairing(root,d.pilots() if pilot else d.tasks(),meta['revision'])
    print('All A decisions frozen',len(choices),flush=True)


def replay_one(root,t,meta):
    _worker(root,t,meta,True)


def _replay(root,t,rev,path,src):
    import torch
    from . import engine
    pilot=t['cohort']=='pilot'
    frozen=root/'decisions/frozen.json'
    lock=read(frozen)
    if (lock['revision']!=rev or lock['decisions']!=(4 if pilot else 19)
        or sha(root/'decisions/choices.json.gz')!=lock['choices_sha256']
        or t['scenario']!=d.SMOOTH or not valid(root,t,rev)):
        raise ValueError('Cannot compute a four-corner intervention before the complete A lock')
    dst=folder(root,t)

    start=time.perf_counter()
    with np.load(src,allow_pickle=False) as z:
        data={k:z[k] for k in ('x','xa','xb')}
    x=data['xb']
    xp=replacements(t['target_data_seed'],len(x))
    inputs={}
    for fname in ('xi.npz','arrays.npz','a.npz'):
        with np.load(dst/fname,allow_pickle=False) as z:
            inputs.update({('pred_a' if k=='pred' else k):z[k] for k in z.files})
    f=read(dst/'done.json')
    if not f['numeric_failure']:
        engine.replay(t,inputs,data,pilot=pilot)
    corners=engine.interactions(t,inputs,x,xp,pilot=pilot) if f['replay_steps'] else {}
    if sorted(corners)!=f['replay_steps']:
        raise ValueError('Missing four-corner readout')
    save(path/'corners.npz',**{str(step):arr for step,arr in corners.items()})
    return dict(lock_sha=sha(frozen),fit_sha=sha(dst/'done.json'),replay_s=time.perf_counter()-start,
                points=sorted(corners),peak_gpu_mb=0.,activation=t['activation'],
                replacement_sha=hashlib.sha256(xp.tobytes()).hexdigest(),
                **engine.cpu_observation())


def render(root,meta,out,pilot=False):
    from . import analysis
    tasks=d.pilots() if pilot else d.tasks()
    rows,choices=pairing(root,tasks,meta['revision'],check=True)
    summary=analysis.summarize(root,out,tasks,rows,choices,meta,pilot)
    summary.update(run_id=RUN,revision=meta['revision'],head=meta['head'])
    summary.update(device='cpu',cpu_threads=read(ROOT/'site.json')['worker_cpus'],mkl_cbwr='AVX2')
    write(out/'summary.json',summary)
    if not pilot:
        env='PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 '
        preflight=read(root/'pilot/accepted.json')
        with (out/'report.md').open('a',encoding='utf8',newline='\n') as f:
            f.write(f"\n## 来源与复算\n\n批次 {RUN}，基于 main@{meta['head']}，运行源码摘要 {meta['revision']}。"
                    f"预检用 9470、9480，压缩训练与重放 {preflight['wall_s']:.1f} 秒，核对历史档案和真实初始化 {preflight['reference_s']:.1f} 秒。"
                    "正式使用五份数据与各自原 GH 编号。"
                    "替代输入种子 3700000000 加数据种子。"
                    "在 MSI 已分配的计算节点上运行下列命令，从存档原始预测、同抽门与四角预测独立复核全部表格。\n\n"
                    f"~~~bash\ncd ~/NFlow/msi_bnn/{RUN}/src\nsource ../activate.sh\n"
                    f"{env}OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m {MOD} recompute\n~~~\n")
    from .status import check_files
    hashes={p.name:sha(p) for p in sorted(out.iterdir())}
    check_files(hashes)
    return hashes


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
        if (summary['runs'],summary['groups'],summary['decisions'])!=(103,19,19):
            raise ValueError('Invalid final counts')

        if (summary['candidates'],summary['history_runs'],summary['history_decisions'],
                summary['paired_rows'],summary['planned_updates'])!=(95,50,10,103,d.UPDATES):
            raise ValueError('Invalid historical or paired counts')
        rec=dict(run_id=RUN,revision=meta['revision'],files=hashes,recomputed=True,finished=now(),
                 selection_sha=sha(root/'decisions/choices.json.gz'),frozen_sha=sha(root/'decisions/frozen.json'),
                 history_fits=summary['history_runs'],history_decisions=summary['history_decisions'],
                 candidates=summary['candidates'],prior_selection_sha=read(root/'prior.json')['selection_sha'],
                 fits=summary['runs'],groups=summary['groups'],decisions=summary['decisions'])
        write(root/'complete.json',rec,True)
        print('Recomputed',rec['fits'],'endpoints',rec['groups'],'groups',rec['decisions'],'choices')


def pilot_run(meta):
    from .schedule import budget
    root=ROOT/'pilot'
    site=read(ROOT/'site.json')
    from . import history

    from . import templates,PRIOR
    start_verify=time.perf_counter()
    history.load(ROOT,preflight=True)
    from ..u_init import engine as reference
    reference._configure_cpu()
    expected={d.key(t):templates.reconstruct(ROOT.parent/PRIOR,t) for t in d.prior_tasks()}
    write(root/'templates.json',expected,True)
    reference_s=time.perf_counter()-start_verify
    prepare(root,True)
    tasks=d.prefixes(True)+d.pilots()
    rows=[]
    start=time.perf_counter()
    for t in tasks:
        fit_one(root,t,meta)
        dest=folder(root,t)
        r=read(dest/'done.json')
        cfg=t['config']
        audit=read(dest/'audit.json')
        if (r['numeric_failure'] or r['draws']!=(0 if t['group']=='prefix' else 500)
            or r['steps']!=t['endpoint'] or r['updates']!=t['updates']
            or r['a_invalid'] or r['b_invalid'] or r['tf32'] or r['cudnn_tf32'] or not r['deterministic']
            or (not audit['verified_reload'])):
            raise ValueError('Reference or endpoint validation failed: '+d.key(t))
        row={k:r[k] for k in ('gpu','train_s','diag_s','wall_s','score_s','peak_gpu_mb',
                              'peak_reserved_mb','train_block','fit_wall_s','steady_p90_s')}
        row.update({k:r[k] for k in ('device','cpu_model','cpu_threads','peak_rss_mb','cpu_capability','mkl_cbwr')})
        row.update(cfg,group=t['group'],steps=r['steps'],updates=r['updates'],probes=r['probe_count'],replay_s=0,replay_bytes=0,
                   fit_bytes=sum(p.stat().st_size for p in dest.iterdir()))
        rows.append(row)
    freeze(root,meta,True)
    for t,row in zip(tasks,rows,strict=True):

        if t['group']!='prefix':
            replay_one(root,t,meta)
            dest=replay_dir(root,t)
            rec=read(dest/'done.json')
            if rec['points']!=sorted(set(d.diff(t['config'],True)) & set(read(folder(root,t)/'done.json')['probe_steps'])):
                raise ValueError('Wrong interaction probes')
            row.update(replay_s=rec['replay_s'],replay_bytes=sum(p.stat().st_size for p in dest.iterdir()),
                       peak_gpu_mb=max(row['peak_gpu_mb'],rec['peak_gpu_mb']))
            row['peak_rss_mb']=max(row['peak_rss_mb'],rec['peak_rss_mb'])
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        hashes=render(root,meta,Path(tmp),True)
        if not {'report.md','overview.csv','runs.csv','interactions.csv.gz'}<=set(hashes):
            raise ValueError('Missing preflight results')
        with tempfile.TemporaryDirectory(dir=root) as check:
            if hashes!=render(root,meta,Path(check),True):
                raise ValueError('Preflight replay discrepancy')
    rec=dict(ok=True,job=os.environ['SLURM_JOB_ID'],revision=meta['revision'],rows=rows,
             total_mb=site['worker_mem_gb']*1024,
             wall_s=time.perf_counter()-start,at=now(),pilot_hashes=hashes,reference_s=reference_s,templates_sha=sha(root/'templates.json'))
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
