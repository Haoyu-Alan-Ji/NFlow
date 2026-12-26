#!/bin/bash -l
set -eo pipefail
umask 077
run=$1
old=$2
id=${run##*/}
test "$run" = "$HOME/NFlow/msi_bnn/$id"
test "$id" = finetune_20261222_79dd0ab_a
test "$old" = "$HOME/NFlow/msi_bnn/bnn_20261222_28f932d_a"
cd "$run"
user=$(id -un)
[[ "$user" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ && "$user" == "$USER" && -O "$run" ]] || exit 1
if test -f site.json; then
 acct=$(python3 -B -c 'import json; print(json.load(open("site.json"))["account"])')
else
 acct=$(sacctmgr -nP show user "$user" format=DefaultAccount | head -1)
fi
[[ "$acct" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "Invalid Slurm account" >&2; exit 1; }
project="/projects/standard/$acct/shared/$user-NFlow-$id"
if ! test -e "$project"; then mkdir -m 700 "$project"; fi
test -O "$project" && test ! -L "$project" || exit 1
case "$(stat -c %a "$project")" in 700|2700) ;; *) echo "Expected a private project directory" >&2; exit 1 ;; esac
if ! test -e "$project/fits"; then mkdir -m 700 "$project/fits"; fi
test -O "$project/fits" && test ! -L "$project/fits" || exit 1
if ! test -L fits; then ln -s "$project/fits" fits; fi
test "$(readlink -f fits)" = "$project/fits"
if ! test -e activate.sh; then cp "$old/activate.sh" ./activate.sh; fi
cmp "$old/activate.sh" ./activate.sh
source ./activate.sh
cd src
export PYTHONPATH="$run/src" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MPLBACKEND=Agg MPLCONFIGDIR="$run/pilot/mplcache"
python -B - <<'NF_ENV' | tee ../environment.txt
import sys, torch, numpy, pandas, sklearn, scipy, matplotlib
from experiments.bnn.finetune import engine, pipeline, analysis, bundle, selection
from experiments.bnn.msi_bnn import common
print(sys.executable,sys.version)
for module in (torch,numpy,pandas,sklearn,scipy,matplotlib):
    print(module.__name__,module.__version__)
print("CUDA build",torch.version.cuda)
assert torch.__version__=="2.2.2+cu121" and torch.version.cuda=="12.1"
assert common.read("../protocol.json")==bundle.design()
print("Activation",common.sha("../activate.sh"))
NF_ENV
df -h "$run" "$project" /scratch.global
python -B -m unittest test.bnn.test_finetune_pipeline test.bnn.test_finetune_analysis
