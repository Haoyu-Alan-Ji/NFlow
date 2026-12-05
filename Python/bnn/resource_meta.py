from __future__ import annotations
import json, os, platform, socket, subprocess, sys, time
from pathlib import Path
try:
    import torch
except Exception:
    torch=None


def _cmd(cmd):
    try: return subprocess.check_output(cmd,stderr=subprocess.DEVNULL,text=True,timeout=10).strip()
    except Exception: return None


def start_record(method,condition,seed,setting):
    gpus = _cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    return {
        'method':method,'condition':condition,'seed':int(seed),'setting':setting,
        'host':socket.gethostname(),'platform':platform.platform(),'python':sys.version.split()[0],
        'torch':None if torch is None else getattr(torch,'__version__',None),
        'cuda_available':False if torch is None else bool(torch.cuda.is_available()),
        'cuda_runtime':None if torch is None else getattr(torch.version,'cuda',None),
        'gpu_inventory':gpus,
        'slurm_job_id':os.getenv('SLURM_JOB_ID'),'slurm_array_job_id':os.getenv('SLURM_ARRAY_JOB_ID'),
        'slurm_array_task_id':os.getenv('SLURM_ARRAY_TASK_ID'),'slurm_partition':os.getenv('SLURM_JOB_PARTITION'),
        'slurm_cpus':os.getenv('SLURM_CPUS_PER_TASK') or os.getenv('SLURM_NTASKS'),
        'slurm_mem_per_node':os.getenv('SLURM_MEM_PER_NODE'),'slurm_mem_per_cpu':os.getenv('SLURM_MEM_PER_CPU'),
        'git_commit':_cmd(['git','rev-parse','HEAD']),
        'started_unix':time.time(),
    }


def finish_record(rec):
    rec=dict(rec); rec['ended_unix']=time.time(); rec['wall_sec']=float(rec['ended_unix']-rec['started_unix'])
    if torch is not None and torch.cuda.is_available():
        try: rec['python_max_cuda_memory_bytes']=int(torch.cuda.max_memory_allocated())
        except Exception: rec['python_max_cuda_memory_bytes']=None
    return rec


def write_json_atomic(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=True),encoding='utf-8'); os.replace(tmp,path)
