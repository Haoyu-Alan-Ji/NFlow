#!/bin/bash
# Preserve nf311. Only an isolated virtual environment can receive new packages.
set -eo pipefail
umask 077
cd "$1"
r=$PWD
test ! -e jobs.json
user=$(id -un)
[[ "$user" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ && "$user" == "$USER" && -O "$r" && "$r" == "$HOME/NFlow/msi_bnn/"* ]] || exit 20
if test -f site.json; then
 acct=$(python3 -B -c 'import json; print(json.load(open("site.json"))["account"])')
else
 acct=$(sacctmgr -nP show user "$user" format=DefaultAccount | head -1)
fi
[[ "$acct" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "Invalid Slurm account" >&2; exit 20; }
project="/projects/standard/$acct/shared"
test -w "$project"
big="$project/$user-NFlow-$(basename "$r")"
if [ ! -e "$big" ]; then mkdir -m 700 "$big"; fi
test -O "$big" && test ! -L "$big" || exit 20
for item in fits prefix; do
 if [ ! -d "$big/$item" ]; then mkdir -m 700 "$big/$item"; fi
 if [ ! -e "$r/$item" ]; then ln -s "$big/$item" "$r/$item"; fi
 test "$(readlink -f "$r/$item")" = "$(readlink -f "$big/$item")"
 test -w "$r/$item"
done
echo "Persistent checkpoints: $big"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
module load python3/3.10.9_anaconda2023.03_libmamba
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nf311
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
base=$(command -v python)
echo "existing Python: $base"
python -VV
python -m site
python -B -c 'import torch,numpy; print(torch.__version__,torch.version.cuda,torch.__file__,numpy.__version__)' || true
if ! python -B -c 'import torch,numpy,pandas,sklearn,scipy,matplotlib; assert torch.version.cuda and tuple(map(int,torch.version.cuda.split(".")[:2])) >= (12,1) and tuple(map(int,torch.__version__.split(".")[:2])) >= (2,2)'; then
 if [ ! -x "$r/gpu-env/bin/python" ]; then
   "$base" -m venv --system-site-packages "$r/gpu-env"
 fi
 source "$r/gpu-env/bin/activate"
 [ "$(command -v python)" = "$r/gpu-env/bin/python" ]
 export TMPDIR="$r/pip-tmp"
 mkdir -p "$TMPDIR"
 python -B -m pip install --no-input --disable-pip-version-check --no-cache-dir --only-binary=:all: --retries 2 --timeout 90 --index-url https://pypi.org/simple 'numpy==1.26.4' 'torch==2.2.2'
fi
cat >activate.tmp <<'END'
module load python3/3.10.9_anaconda2023.03_libmamba
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nf311
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg
export PYTHONPATH=""
END
if [ "$(command -v python)" = "$r/gpu-env/bin/python" ]; then
 printf 'source %q\n' "$r/gpu-env/bin/activate" >>activate.tmp
fi
printf 'test "$(command -v python)" = %q\n' "$(command -v python)" >>activate.tmp
mv activate.tmp activate.sh
(
 source ./activate.sh
 date -u; hostname; uname -a
 module list 2>&1
 command -v python
 python -VV
 python -B - <<'PY'
import site,sys
print(sys.executable,site.getsitepackages())
import torch,numpy,scipy,pandas,sklearn,matplotlib
for m in [torch,numpy,scipy,pandas,sklearn,matplotlib]:
 print(m.__name__,m.__version__,m.__file__)
print('Built against CUDA',torch.version.cuda)
assert torch.version.cuda, 'CPU-only PyTorch build'
PY
 python -m pip list --format=freeze --disable-pip-version-check
) >environment.txt
head -24 environment.txt
cd src
python -B -m unittest test.bnn.test_msi_analysis test.bnn.test_msi_slurm test.bnn.test_msi_pipeline test.bnn.test_msi_site
echo "GPU Python build and CPU workflow tests passed. CUDA validation required on compute nodes."
