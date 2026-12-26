#!/bin/bash
# Read-only site inventory. Never print environment secrets or unrelated users' job names.
set +e
date -u; hostname -f; id -un; id -Gn; pwd; printf 'HOME=%s\n' "$HOME"
command -v python3; python3 -V; command -v sbatch; sbatch -V; sbatch --help | grep -E -- 'kill-on-invalid-dep|--hold|--parsable'
scontrol show config | grep -Ei 'MaxArraySize|MaxJobCount|MaxSubmit|MaxTasks|MinJobAge|ClusterName|DependencyParameters|SchedulerParameters|AccountingStorageEnforce'
sinfo -h -p msigpu,msismall -o "%P|%G|%T|%D|%c|%m|%l|%a"
scontrol show partition msigpu
scontrol show partition msismall
sacctmgr -nP show associations where user="$USER" format=User,Account,Partition,DefaultQOS,QOS,MaxJobs,MaxSubmit,MaxTRES,GrpTRES,GrpJobs,GrpSubmit
sacctmgr -nP show user "$USER" format=User,DefaultAccount
sacctmgr -nP show qos format=Name,MaxJobsPU,MaxSubmitPU,MaxTRESPU,MaxTRESPerJob,GrpTRES,MaxWall | grep -iE 'normal|gpu|standard|general|regular|default|user|msi|common_agate' | head -40
squeue -h -u "$USER" -o '%i|%a|%q|%T|%P|%b|%M|%L|%R' | head -50
acct=$(sacctmgr -nP show user "$USER" format=DefaultAccount | head -1)
if [[ "$acct" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
 ls -ld "/projects/standard/$acct/shared"
 sacctmgr -nP show assoc where account="$acct" format=Account,User,Partition,GrpTRES,GrpJobs,GrpSubmit,MaxJobs,MaxSubmit,MaxTRES | awk -F'|' -v me="$USER" '$2==""||$2==me'
 squeue -h -r -A "$acct" -o '%T|%P|%b|%C|%m' | awk -F'|' '{s[$1" "$2" "$3]++; c+=$4}END{for(i in s) print "allocation",i,s[i];print "cores claimed",c}'
fi
sinfo -h -N -p msigpu -o '%G|%t|%C|%m|%f' | sort | uniq -c | head -50
scontrol show nodes -o | awk '/Partitions=.*msigpu/ {for(i=1;i<=NF;i++){if($i~/^(Gres=|AllocTRES=|State=)/){printf "%s ",$i}}print ""}' | sort | uniq -c | head -50
for q in userquota groupquota; do if command -v "$q"; then timeout 45 "$q"; fi; done
df -hP "$HOME"; df -iP "$HOME"
if test -f "$HOME/NFlow/camera_ready_100C/manifests/activate.sh"; then
 echo "Previous activation:"
 grep -E '^(module |source |conda |mamba |export (LD_LIBRARY_PATH|PYTHON|MPL|R_LIBS))' "$HOME/NFlow/camera_ready_100C/manifests/activate.sh" | head -20
fi
module list 2>&1
module -t avail 2>&1 | grep -Ei 'python3/|torch/|cuda/|conda/|mamba/' | head -45
module load python3/3.10.9_anaconda2023.03_libmamba
command -v conda; command -v mamba
conda env list | grep -E '(^base |^nf|NFlow|torch|gpu)' | head -30
if command -v conda; then
 source "$(conda info --base)/etc/profile.d/conda.sh"
 if conda activate nf311; then
   export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   command -v python; python -VV
   python -B -c 'import site,importlib.metadata as m;print(site.getsitepackages());print({k:m.version(k) for k in ["torch","numpy","pandas","scipy","scikit-learn","matplotlib"]});import torch;print(torch.__version__,torch.version.cuda,torch.__file__)'
   python -m pip cache info | head
 fi
fi
for site in https://download.pytorch.org/whl/cu121/torch/ https://pypi.org/simple/torch/; do curl -sSI --connect-timeout 6 --max-time 12 "$site" | head -1; done
true
sacctmgr -nP show qos common_agate format=Name,MaxTRESPA,MaxJobsPU,MaxSubmitPU
