#!/bin/bash
set +e
date -u
hostname -f
pwd -P
id -un
squeue -h -u "$USER" -o '%i|%a|%T|%R|%Z' | head -40
sinfo -h -p msigpu,msismall -o '%P|%G|%t|%D|%m|%l' | sort
scontrol show config | grep -Ei 'MaxArraySize|MaxJobCount|DependencyParameters'
scontrol show partition msigpu | grep -E 'MaxTime|MaxNodes|QoS|TRES='
sacctmgr -nP show user "$USER" format=User,DefaultAccount
sacctmgr -nP show assoc where user="$USER" format=Account,Partition,DefaultQOS,QOS,MaxJobs,MaxSubmit,MaxTRES,GrpTRES
sacctmgr -nP show qos normal,common_agate format=Name,MaxTRESPA,MaxJobsPU,MaxSubmitPU,MaxWall
acct=$(sacctmgr -nP show user "$(id -un)" format=DefaultAccount | head -1)
[[ "$acct" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "No valid default Slurm account" >&2; exit 2; }
squeue -A "$acct" -h -r -o '%T|%b' | sort | uniq -c | head -20
userquota
groupquota
df -h "$HOME" /scratch.global "/projects/standard/$acct/shared"
echo "scratch roots"
for d in "$HOME"/scratch* "/scratch.global/$USER" "/scratch.global/$acct" "/scratch.global/$acct/$USER" "${SCRATCH:-/nonexistent}" "/tmp" "$HOME/NFlow/msi_bnn" "/projects/standard/$acct/shared";do
 if test -d "$d"; then
  echo "Inspecting $d"
  find "$d" -mindepth 1 -maxdepth 1 -user "$USER" \( -iname "*28f932d*" -o -iname "*nflow*" -o -iname "*bnn*" -o -iname "*compact*.gz*" \) -printf '%y %p\n'
 fi
done
echo "previous batch"
cd "$old" || exit 2
ls -ld . fits prefix
ls -A
find pilot -mindepth 1 -maxdepth 3 -type d -printf '%p\n' | head -30
python3 -V
python3 -B - <<'PY'
import json,hashlib
x=json.load(open('complete.json'))
j=json.load(open('jobs.json'))
print('finished',x['finished'],x['unique'],x['sha256'])
print(j['run_id'],len(j['jobs']))
print('source',json.load(open('source.json'))['revision'])
PY
sacct -XnP -j 10853825 -o JobID,State,ExitCode
ls -l activate.sh gpu-env/bin/python
cat activate.sh
source ./activate.sh || exit 3
python -B - <<'PY'
import sys,numpy,torch,matplotlib,pandas,scipy,sklearn
print(sys.executable,sys.version)
print(torch.__version__,torch.version.cuda,torch.__file__)
print(numpy.__version__,matplotlib.__version__,pandas.__version__,scipy.__version__,sklearn.__version__)
PY
echo 'Inspection finished'
