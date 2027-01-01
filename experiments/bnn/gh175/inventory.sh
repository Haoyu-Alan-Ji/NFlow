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
find "$HOME/NFlow/msi_bnn" -maxdepth 1 -type d -iname '*gh175*' -print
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

python -B - "$old" "$run" <<'PY'
from pathlib import Path
import hashlib,json,sys
single,run=map(Path,sys.argv[1:])
print('GH175 existing',run.exists(),(run/'jobs.json').exists())
if run.exists():
    print('existing-batch', (run/'source.json').is_file())
    if (run/'jobs.json').exists():
        print([(j['id'],j['stage']) for j in json.loads((run/'jobs.json').read_text())['jobs']])
    sys.exit(0)
assert not (single.parents[1]/'gh175-status').is_symlink()
for path in single.parent.glob('*/manifest.json'):
    doc=json.loads(path.read_text())
    if (doc.get('fits')==175 or doc.get('new_fits')==175) and not path.parent.name.startswith('failed-pilot-'):
        raise RuntimeError('Check possible GH175 duplicate '+str(path))
for tag,root,counts,n in [('gh425',single,(425,100),75),
                          ('gh103',single.parent/'gh103_20261231_b22576e_a',(103,19),25),
                          ('gh500',single.parent/'gh500_20261231_3e30a41_a',(600,120),25)]:
    def obj(name):
        return json.loads((root/name).read_bytes())
    rec=obj('complete.json')
    assert rec['recomputed'] and (rec['fits'],rec['decisions'])==counts
    assert rec['revision']==obj('source.json')['revision']
    print(tag,'revision',rec['revision'])
    for f in ('source.json','calibration.json','datasets/confirm.json','decisions/frozen.json','decisions/choices.json.gz'):
        print(tag,'digest',f,hashlib.sha256((root/f).read_bytes()).hexdigest())
    for name in ('choices.csv','runs.csv','summary.json'):
        assert hashlib.sha256((root/'compact'/name).read_bytes()).hexdigest()==rec['files'][name]
    m=obj('manifest.json')
    names={'gh425':('A5','B2','B3'),'gh500':('S-L1',),'gh103':('2B',)}[tag]
    selected=[t for t in m['tasks'] if t['name'] in names]
    assert len(selected)==n
    states=[]
    for t in selected:
        key='{config_id}-s{data_seed}-r{r}-e{endpoint}'.format(**t)
        dst=root/'fits'/key
        receipt=obj('fits/'+key+'/done.json')
        assert receipt['revision']==rec['revision'] and receipt['task']==t
        assert all((dst/f).is_file() for f in receipt['files'])
        assert (dst/'xi.npz').is_file() and (dst/'a.npz').is_file()
        assert (root/'replay'/key/'corners.npz').is_file()
        if tag=='gh425':
            assert all(str(step) in receipt['prefix_hashes'] for step in (225,300,375))
            states.extend(str(f.relative_to(root)) for f in dst.rglob('*') if f.suffix in ('.pt','.pth','.ckpt'))
    if tag=='gh425':
        print('GH425 saved training states',len(states),states[:10])
    print(tag,'verified',len(selected),'fits')
PY
echo inspection-finished
