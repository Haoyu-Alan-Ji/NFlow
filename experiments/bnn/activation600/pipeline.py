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
from .protocol import (RUN, ROOT, FILES, read, write, ident, now, sha, encode, verify, folder,
                       data_dir, valid, replay_dir, replay_valid)

MOD='experiments.bnn.activation600.pipeline'


def smooth(seed,cal):
    """Exact original CPU Torch samples. Never construct correlated, wide or w=2 datasets."""
    from ..design import generate
    from ..multistart550.datasets import seed_map
    from ..multistart550.protocol import SCENARIOS
    spec=cal['scenarios'][d.SMOOTH]
    seeds=seed_map(seed)
    base=generate(seed,'sine')
    a=generate(seeds['a'],'sine')
    tr,te=(base[k].astype(np.int64,copy=False) for k in ('train_idx','test_idx'))
    if (any(spec[k]!=v for k,v in SCENARIOS[d.SMOOTH].items()) or spec['center']!=0.
            or not np.isclose(spec['variance'],3.526250997596287,rtol=1e-14,atol=0)
            or abs(spec['scale']-base['signal_scale'])>1.e-14 or a['signal_scale']!=base['signal_scale']
            or not np.array_equal(np.r_[tr,te],np.random.default_rng(seeds['split']).permutation(5000))):
        raise ValueError('Smooth generator, calibration or split changed')
    raw=dict(x=base['X'][tr],y=base['y'][tr],xa=a['X'][:1000],ya=a['y'][:1000],
             xb=base['X'][te],b=base['signal'][te],train_idx=tr,test_idx=te)
    expected=dict(x=(4000,200),y=(4000,),xa=(1000,200),ya=(1000,),xb=(1000,200),b=(1000,))
    if any(raw[k].dtype!=np.float32 or raw[k].shape!=v or not np.isfinite(raw[k]).all()
           for k,v in expected.items()):
        raise ValueError('Invalid Smooth dataset')
    return raw


def prepare(root,pilot=False):
    from ..multistart550.datasets import seed_map
    cohort='pilot' if pilot else 'confirm'
    seeds=(d.PILOT,) if pilot else d.CONFIRM
    cal=read((root.parent if pilot else root)/'calibration.json')
    records={}
    for s in seeds:
        raw=smooth(s,cal)
        dest=data_dir(root,dict(scenario=d.SMOOTH,data_seed=s))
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
                    streams={k:seed_map(s)[k] for k in ('base','split','a')},
                    scenario=d.SMOOTH,data_seed=s,cohort=cohort)
        write(dest/'data.json',record,True)
        records[dest.name]=record
    if any(len({x[k] for x in records.values()})!=len(seeds) for k in ('data_hash','split_hash')):
        raise ValueError('Duplicated data or split')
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
    if str(arrays['activation_id'].item())!=t['activation']:
        raise ValueError('Activation tag missing or inconsistent')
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
    expected=set(d.PILOT_DIFF if pilot else d.DIFF).intersection(reached)
    if result['numeric_failure']:
        expected.discard(t['endpoint'])
        xi.pop('xi_'+str(t['endpoint']),None)
    if set(xi)!={f'xi_{k}' for k in expected} or any(len(xi[f'xi_{k}'])!=(500 if k==t['endpoint'] else 64)
                                                     for k in expected):
        raise ValueError('Wrong joint draws for later factorial intervention')
    save(path/'xi.npz',**xi)
    save(path/'a.npz',pred=arrays.pop('pred_a',np.array([])),
         **{k:arrays[k] for k in ('gates','gate_margin') if k in arrays})
    save(path/'arrays.npz',**arrays)
    write(path/'audit.json',audit)
    tmp=path/'probes.tmp'
    tmp.write_bytes(gzip.compress(encode(checks),compresslevel=3,mtime=0))
    tmp.replace(path/'probes.json.gz')


def pairing(root,tasks,rev,check=False):
    """Recompute every input to the selectors from saved A predictions and events."""
    from ..depth_tuning.models import streams
    pilot=tasks[0]['cohort']=='pilot'
    threads=read(ROOT/'site.json')['worker_cpus']
    prefixes,templates,seen={},{},set()
    pairs=[]
    for t in tasks:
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
        k=(rs,cfg['base_id'])
        template=(a['template_sha256'],a['buffers_sha256'],a['effective_init_sha256'])
        if templates.setdefault(k,template)!=template:
            raise ValueError('Template or permutation mismatch')
        if pilot and f['steps']>=d.PILOT_DIFF[0]:
            if not f['prefix_sha'] or prefixes.setdefault(t['name'],f['prefix_sha'])!=f['prefix_sha']:
                raise ValueError('Before restoration, GX/GH diverged '+d.key(t))
        if not f['numeric_failure']:
            # Independent V > tau verification, without exposing support or B to selection.
            ng=200+sum(cfg['hidden'])
            with np.load(dst/'xi.npz',allow_pickle=False) as z, np.load(dst/'a.npz',allow_pickle=False) as av:
                xi=z['xi_'+str(t['endpoint'])]
                v=xi[:,-ng-2:-2]
                tau=xi[:,[-2]*200+[-1]*(ng-200)]
                if (not np.array_equal(v-tau,av['gate_margin']) or
                        not np.array_equal(v>tau,av['gates'])):
                    raise ValueError('Saved A-selection events disagree with joint draws')
        pairs.append(selection.validation(root,t))
    if len(seen)!=(1 if pilot else 5) or len(templates)!=(2 if pilot else 100):
        raise ValueError('Incomplete shared-data or template coverage')
    return selection.lock(root,pairs,rev,pilot,check)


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
    if (lock['revision']!=rev or lock['decisions']!=(52 if pilot else 260)
        or sha(root/'decisions/choices.json.gz')!=lock['choices_sha256']
        or t['scenario']!=d.SMOOTH or not valid(root,t,rev)):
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
        inputs.update({k:z[k] for k in ('activation_id','probe_b','final_b') if k in z})
    corners=engine.interactions(t['config'],inputs,x,xp,pilot=pilot)
    if {f'xi_{s}' for s in corners}!=set(draws):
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
        env='CUDA_VISIBLE_DEVICES="" MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 '
        with (out/'report.md').open('a',encoding='utf8',newline='\n') as f:
            f.write(f"\n## 来源与复算\n\n批次 {RUN}，基于 main@{meta['head']}，运行源码摘要 {meta['revision']}。"
                    "预检独立使用 9450，正式启动 9300 至 9349。"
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
        if (summary['runs'],summary['groups'],summary['decisions'])!=(600,60,260):
            raise ValueError('Invalid final counts')
        rec=dict(run_id=RUN,revision=meta['revision'],files=hashes,recomputed=True,finished=now(),
                 selection_sha=sha(root/'decisions/choices.json.gz'),frozen_sha=sha(root/'decisions/frozen.json'),
                 fits=summary['runs'],groups=summary['groups'],decisions=summary['decisions'])
        write(root/'complete.json',rec,True)
        print('Recomputed',rec['fits'],'endpoints',rec['groups'],'groups',rec['decisions'],'choices')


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
            or (t['name']=='R-A' and not audit['final_reference'])
            or (not audit['verified_reload'])):
            raise ValueError('Reference or endpoint validation failed: '+d.key(t))
        row={k:r[k] for k in ('gpu','train_s','diag_s','wall_s','score_s','peak_gpu_mb',
                              'peak_reserved_mb','train_block','fit_wall_s','steady_p90_s')}
        row.update({k:r[k] for k in ('device','cpu_model','cpu_threads','peak_rss_mb','cpu_capability','mkl_cbwr')})
        row.update(cfg,probes=r['probe_count'],replay_s=0,replay_bytes=0,
                   fit_bytes=sum(p.stat().st_size for p in dest.iterdir()))
        rows.append(row)
    freeze(root,meta,True)
    for t,row in zip(tasks,rows,strict=True):
        if t['scenario']==d.SMOOTH:
            replay_one(root,t,meta)
            dest=replay_dir(root,t)
            rec=read(dest/'done.json')
            if rec['points']!=list(d.PILOT_DIFF):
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
