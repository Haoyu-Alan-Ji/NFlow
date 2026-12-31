set +e
date -u
hostname -f
id -un
squeue -h -u "$USER" -o '%i|%a|%T|%R|%Z' | head -30
sinfo -h -p msismall -o '%P|%G|%t|%D|%m|%l' | sort
scontrol show partition msismall | grep -E 'MaxTime|MaxNodes|QoS|TRES=|State=|DefMem|MaxMem'
sinfo -h -p msismall -o '%P|%C|%F|%l'
sinfo -p msismall -N -h -o '%f' | sort | uniq -c | head -15
squeue -h -p msismall -o '%T|%r' | sort | uniq -c | sort -rn | head -15
scontrol show config | grep -Ei 'MaxArraySize|MaxJobCount|DependencyParameters'

sacctmgr -nP show user "$USER" format=User,DefaultAccount
sacctmgr -nP show assoc where user="$USER" format=Account,Partition,DefaultQOS,QOS,MaxJobs,MaxSubmit,MaxTRES,GrpTRES
sacctmgr -nP show qos normal,common_agate format=Name,MaxTRESPA,MaxTRESPU,MaxJobsPU,MaxSubmitPU,MaxWall
account=$(sacctmgr -nP show user "$(id -un)" format=DefaultAccount | head -1)
storage=("$HOME" /scratch.global)
if [[ "$account" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then
  squeue -A "$account" -h -r -o '%T|%b' | sort | uniq -c | head -20
  storage+=("/projects/standard/$account/shared")
  ls -ld "/projects/standard/$account/shared"
  if test -w "/projects/standard/$account/shared"; then echo "Project storage writable"; fi
fi
userquota
groupquota
df -h "${storage[@]}"
df -i "${storage[@]}"
command -v squeue sbatch sacct scontrol
python3 -V
ls -ld "$HOME/NFlow/msi_bnn" "$old" "$old/activate.sh"
if test -d "$run"; then echo "Batch directory already exists"; fi
echo "Check previous snapshot and matching deployments"
find "$HOME/NFlow/msi_bnn" -maxdepth 1 -type d -iname '*gh500*' -print
python3 - "$old" <<'PY'
from pathlib import Path
import json, sys
p=Path(sys.argv[1])
for name in ('source','manifest','complete','environment'):
    info=json.loads((p/(name+'.json')).read_text())
    print(name,{k:info[k] for k in ('head','revision','steps','mc','draws','global_norm','adam',
        'sparse_likelihood_warmup','delta','flows','width','selection','fits','recomputed','torch','cuda','datasets') if k in info})
print('tests',sorted(t.name for t in (p/'src/test/bnn').glob('test_*.py')))
PY
set -e
source "$old/activate.sh"
python -B -c 'import sys,torch,numpy; print(sys.executable,sys.version,torch.__version__,torch.version.cuda,numpy.__version__)'
python -B -c 'import scipy,matplotlib; print("scipy",scipy.__version__,"matplotlib",matplotlib.__version__)'
echo registered-batches
find "$HOME/NFlow/msi_bnn" -maxdepth 2 -name jobs.json -print
python -B - "$HOME/NFlow/msi_bnn" <<'PY'
from pathlib import Path
import json,sys
for path in Path(sys.argv[1]).glob('*/manifest.json'):
    seeds=set()
    def visit(d, key=''):
        if isinstance(d,dict):
            for k,v in d.items():
                if k.isdigit() and (int(k)==9460):
                    seeds.add(int(k))
                visit(v,k)
        elif isinstance(d,list):
            for v in d: visit(v,key)
        elif isinstance(d,int) and ('seed' in key or key in ('base','pilot','confirm')) and (d==9460):
            seeds.add(d)
    doc=json.loads(path.read_text())
    visit(doc)
    if 'smooth_p200_r0_w1' in str(doc.get('dgp','')) and doc.get('fits')==500 or doc.get('new_fits')==500:
        print('Possible duplicate GH batch',path.parent.name)

    print('registered seeds in proposed range',path.parent.name,sorted(seeds))
PY
python -B - "$old" <<'PY'
from pathlib import Path
import json,sys,hashlib
old=Path(sys.argv[1])
def obj(name):
    return json.loads((old/name).read_text())
meta=obj('complete.json')
assert meta['recomputed'] and (meta['fits'],meta['groups'],meta['decisions'])==(600,60,260)
for name in ('choices.csv','runs.csv','summary.json'):
    assert hashlib.sha256((old/'compact'/name).read_bytes()).hexdigest()==meta['files'][name]
print('prior frozen',meta['frozen_sha'],meta['selection_sha'])
selected=[t for t in obj('manifest.json')['tasks'] if t['activation'] in ('G','S') and t['recipe'] in ('B','C') and t['gate']=='GH']
print('prior tasks',len(selected))
assert len(selected)==100
for name in ('data','fits','replay','decisions','compact'):
    print('previous',name,(old/name).is_dir())
for f in ('source.json','calibration.json','datasets/confirm.json','decisions/frozen.json','decisions/choices.json.gz'):
    print('old digest',f,hashlib.sha256((old/f).read_bytes()).hexdigest())
PY
echo inspection-finished
