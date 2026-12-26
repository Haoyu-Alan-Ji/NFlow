set +e
date -u
hostname -f
id -un
squeue -h -u "$USER" -o '%i|%a|%T|%R|%Z' | head -30
sinfo -h -p msigpu,msismall -o '%P|%G|%t|%D|%m|%l' | sort
scontrol show config | grep -Ei 'MaxArraySize|MaxJobCount|DependencyParameters'
scontrol show partition msigpu | grep -E 'MaxTime|MaxNodes|QoS|TRES='
sacctmgr -nP show user "$USER" format=User,DefaultAccount
sacctmgr -nP show assoc where user="$USER" format=Account,Partition,DefaultQOS,QOS,MaxJobs,MaxSubmit,MaxTRES,GrpTRES
sacctmgr -nP show qos normal,common_agate format=Name,MaxTRESPA,MaxTRESPU,MaxJobsPU,MaxSubmitPU,MaxWall
account=$(sacctmgr -nP show user "$(id -un)" format=DefaultAccount | head -1)
storage=("$HOME" /scratch.global)
if [[ "$account" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then
  squeue -A "$account" -h -r -o '%T|%b' | sort | uniq -c | head -20
  storage+=("/projects/standard/$account/shared")
fi
userquota
groupquota
df -h "${storage[@]}"
df -i "${storage[@]}"
python3 -V
ls -ld "$HOME/NFlow/msi_bnn" "$old" "$old/activate.sh"
if test -d "$run"; then echo "Batch directory already exists"; fi
set -e
source "$old/activate.sh"
python -B -c 'import sys,torch,numpy; print(sys.executable,sys.version,torch.__version__,torch.version.cuda,numpy.__version__)'
echo inspection-finished
